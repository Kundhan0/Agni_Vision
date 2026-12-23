"""Shared model/spatial resource manager and evidence storage retention."""

import os
from pathlib import Path
import threading
import torch
import yaml

from activity import (
    ActivityManager,
    Phase4ActivityClassifier,
    Phase4PoseEstimator,
    TemporalAnalyzer,
    ZoneAnalyzer,
)
from events import EventManager, SafetyEventGenerator
from spatial import (
    BlueprintManager,
    CameraCalibrationManager,
    CameraCoverageAnalyzer,
    CoordinateMapper,
    FloorManager,
    SpatialEventGenerator,
    SpatialTracker,
    SpatialZoneManager,
)
from tracking import BoTSORTTracker, ByteTrackTracker, TrackManager, TrajectoryManager


class ResourceManager:
    """Loads shared read-only models/configs once and spawns per-camera isolated state."""

    def __init__(self, base_dir: Path, config_path: Path | None = None) -> None:
        self.base_dir = base_dir
        cfg_file = config_path or (base_dir / "configs" / "phase6_config.yaml")
        self.cfg = yaml.safe_load(cfg_file.read_text()) or {}

        refs = self.cfg["configs_refs"]
        self.trk_cfg = yaml.safe_load((base_dir / refs["tracking_config"]).read_text()) or {}
        self.act_cfg = yaml.safe_load((base_dir / refs["activity_config"]).read_text()) or {}
        self.zones_cfg = yaml.safe_load((base_dir / refs["zones_config"]).read_text()) or {}

        mcfg = self.cfg["models"]
        primary_w = base_dir / mcfg["primary_detector_weights"]
        fallback_w = base_dir / mcfg["fallback_detector_weights"]
        self.detector_weights = str(primary_w if primary_w.exists() else fallback_w)
        requested_device = os.getenv("AGNI_DEVICE", "").strip() or mcfg.get("device", "auto")
        self.device = (
            "cuda:0" if torch.cuda.is_available() else "cpu"
        ) if requested_device == "auto" else requested_device

        # Shared stateless pose estimator (thread-safe read-only predict lock)
        self.pose_lock = threading.Lock()
        self.pose_estimator = Phase4PoseEstimator(
            weights_path=str(base_dir / mcfg["pose_weights"]),
            conf=self.act_cfg["pose"]["confidence_threshold"],
            device=self.device,
        )

        # Phase 5 Spatial Intelligence singletons
        self.blueprint_manager = BlueprintManager(base_dir=base_dir)
        self.floor_manager = FloorManager(self.blueprint_manager, base_dir=base_dir)
        self.floor_manager.load_from_yaml(refs["blueprint_config"])

        self.calibration_manager = CameraCalibrationManager(base_dir=base_dir)
        self.calibration_manager.load_from_yaml(refs["calibration_config"])

        self.spatial_zone_manager = SpatialZoneManager()
        self.spatial_zone_manager.load_from_yaml(refs["spatial_zones_config"], base_dir=base_dir)
        self.coverage_analyzer = CameraCoverageAnalyzer(self.calibration_manager)
        self.coordinate_mapper = CoordinateMapper(self.calibration_manager, self.blueprint_manager)
        self.spatial_tracker = SpatialTracker(self.coordinate_mapper)
        self.spatial_event_generator = SpatialEventGenerator(self.spatial_zone_manager, cooldown_sec=5.0)

        # Storage directories
        scfg = self.cfg["storage"]
        self.evidence_dir = base_dir / scfg["evidence_dir"]
        self.snapshots_dir = base_dir / scfg["snapshots_dir"]
        self.logs_dir = base_dir / scfg["logs_dir"]
        for d in (self.evidence_dir, self.snapshots_dir, self.logs_dir):
            d.mkdir(parents=True, exist_ok=True)
        self.max_evidence_files = int(scfg.get("max_evidence_files", 500))

        self.event_manager = EventManager(max_events=1000)

    def create_camera_tracker(self, algorithm: str, conf: float):
        cls = ByteTrackTracker if algorithm == "bytetrack" else BoTSORTTracker
        return cls(
            weights_path=self.detector_weights,
            conf=conf,
            iou=self.cfg["models"]["iou_threshold"],
            imgsz=self.cfg["models"]["imgsz"],
            device=self.device,
            tracker_params=self.trk_cfg["tracker"].get(algorithm, {}),
        )

    def create_camera_components(self) -> dict:
        """Creates isolated per-camera tracking, activity, and safety event components."""
        traj = TrajectoryManager(
            max_history=self.trk_cfg["trajectory"]["max_history"],
            stationary_speed_px_thresh=self.trk_cfg["trajectory"]["stationary_speed_px_thresh"],
            stationary_duration_sec=self.act_cfg["thresholds"]["stationary_duration_sec"],
        )
        track_mgr = TrackManager(
            trajectory_manager=traj,
            lost_grace_frames=self.trk_cfg["track_lifecycle"]["lost_grace_frames"],
            zones=self.zones_cfg.get("zones", []),
        )
        temporal = TemporalAnalyzer(
            window_frames=self.act_cfg["temporal"]["window_frames"],
            min_frames=self.act_cfg["temporal"]["min_frames_for_decision"],
            smoothing_window=self.act_cfg["temporal"]["smoothing_window"],
            min_keypoint_conf=self.act_cfg["pose"]["min_keypoint_conf"],
        )
        clf = Phase4ActivityClassifier(
            thresholds=self.act_cfg["thresholds"],
            conf_threshold=self.act_cfg["temporal"]["confidence_threshold"],
        )
        zone_analyzer = ZoneAnalyzer(
            zones=self.zones_cfg.get("zones", []),
            machinery_proximity_px=self.act_cfg["thresholds"]["machinery_proximity_px"],
        )
        activity_mgr = ActivityManager(
            pose_estimator=self.pose_estimator,
            temporal_analyzer=temporal,
            classifier=clf,
            zone_analyzer=zone_analyzer,
            machinery_classes=set(self.act_cfg["safety_events"]["machinery_classes"]),
            carryable_classes=set(self.act_cfg["safety_events"]["carryable_classes"]),
        )
        safety_gen = SafetyEventGenerator(
            cooldown_sec=self.act_cfg["safety_events"]["cooldown_sec"],
            evidence_dir=self.evidence_dir,
            retention_hours=self.act_cfg["safety_events"]["evidence_retention_hours"],
        )
        return {
            "track_mgr": track_mgr,
            "activity_mgr": activity_mgr,
            "safety_gen": safety_gen,
        }

    def enforce_evidence_storage_limit(self) -> None:
        files = sorted(self.evidence_dir.glob("*.jpg"), key=lambda p: p.stat().st_mtime)
        while len(files) > self.max_evidence_files:
            oldest = files.pop(0)
            oldest.unlink(missing_ok=True)
