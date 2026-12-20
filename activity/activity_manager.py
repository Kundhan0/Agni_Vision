"""Coordinates Pose Estimation, Phase 3 Tracking, Temporal Analysis, and Zone Analysis."""

import time
import numpy as np
from activity.activity_classifier import Phase4ActivityClassifier, _box_iou
from activity.pose_estimator import Phase4PoseEstimator
from activity.temporal_analyzer import TemporalAnalyzer
from activity.zone_analyzer import ZoneAnalyzer


class ActivityManager:
    """Per-camera activity recognition pipeline integrated with Phase 3 tracking."""

    def __init__(
        self,
        pose_estimator: Phase4PoseEstimator,
        temporal_analyzer: TemporalAnalyzer,
        classifier: Phase4ActivityClassifier,
        zone_analyzer: ZoneAnalyzer,
        machinery_classes: set[str] | None = None,
        carryable_classes: set[str] | None = None,
        carrying_iou_overlap: float = 0.15,
    ) -> None:
        self.pose_estimator = pose_estimator
        self.temporal_analyzer = temporal_analyzer
        self.classifier = classifier
        self.zone_analyzer = zone_analyzer
        self.machinery_classes = machinery_classes or {"machinery", "forklift", "industrial_vehicle"}
        self.carryable_classes = carryable_classes or {"industrial_vehicle", "machinery", "forklift"}
        self.carrying_iou_overlap = carrying_iou_overlap

    def process_frame(
        self,
        camera_id: str,
        frame: np.ndarray,
        track_state: dict,
        timestamp: float | None = None,
    ) -> dict:
        ts = timestamp if timestamp is not None else time.time()
        active_tracks = track_state.get("active_tracks", [])
        people_tracks = [t for t in active_tracks if t["class_name"] == "person"]
        machinery_tracks = [t for t in active_tracks if t["class_name"] in self.machinery_classes]
        ppe_tracks = [t for t in active_tracks if t["class_name"] in ("hardhat", "no_hardhat", "safety_vest", "no_safety_vest")]

        # Clean up temporal buffers for tracks that exited Phase 3
        for ex in track_state.get("exited", []):
            self.temporal_analyzer.clear_track(camera_id, ex["track_id"])

        poses = self.pose_estimator.estimate(frame) if people_tracks else []
        observations: list[dict] = []

        for person in people_tracks:
            tid = person["track_id"]
            bbox = person["bbox"]
            pose = self.pose_estimator.match_pose_to_bbox(bbox, poses)
            tstats = self.temporal_analyzer.update(
                camera_id=camera_id,
                track_id=tid,
                bbox=bbox,
                speed_px=person.get("speed_px", 0.0),
                timestamp=ts,
                pose=pose,
            )

            zone_info, near_machinery, mach_dist_px = self.zone_analyzer.analyze_person(
                camera_id=camera_id,
                person_center=person["center"],
                frame_shape=frame.shape,
                machinery_boxes=machinery_tracks,
            )

            handling_obj = any(
                _box_iou(bbox, obj["bbox"]) >= self.carrying_iou_overlap
                for obj in active_tracks
                if obj["track_id"] != tid and obj["class_name"] in self.carryable_classes
            )

            raw_label, conf = self.classifier.classify(
                temporal_stats=tstats,
                zone_info=zone_info,
                near_machinery=near_machinery,
                stationary_duration_sec=person.get("stationary_duration_sec", 0.0),
                handling_object=handling_obj,
            )
            smoothed_label = self.temporal_analyzer.smooth_label(camera_id, tid, raw_label)

            observations.append({
                "camera_id": camera_id,
                "track_id": tid,
                "object_label": person["object_label"],
                "timestamp": ts,
                "bbox": bbox,
                "center": person["center"],
                "keypoints": pose["keypoints"] if pose else None,
                "activity": smoothed_label,
                "raw_activity": raw_label,
                "confidence": conf,
                "duration_sec": person.get("tracking_duration_sec", 0.0),
                "stationary_duration_sec": person.get("stationary_duration_sec", 0.0),
                "zone_id": zone_info["zone_id"],
                "zone_type": zone_info.get("zone_type", "general"),
                "zone_restricted": zone_info.get("restricted", False),
                "zone_authorized": zone_info.get("authorized_access", True),
                "near_machinery": near_machinery,
                "machinery_distance_px": mach_dist_px,
                "temporal_stats": tstats,
            })

        zone_summary = self.zone_analyzer.count_zone_occupancy(camera_id, observations)
        return {
            "camera_id": camera_id,
            "timestamp": ts,
            "observations": observations,
            "ppe_tracks": ppe_tracks,
            "vehicle_tracks": machinery_tracks,
            "zone_summary": zone_summary,
        }
