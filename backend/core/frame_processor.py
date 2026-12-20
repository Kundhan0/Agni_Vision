import time
from datetime import datetime, timezone
import numpy as np
import torch
from backend.models.object_detector import ObjectDetector
from backend.models.ppe_detector import PPEDetector
from backend.models.pose_estimator import PoseEstimator
from backend.models.activity_classifier import ActivityClassifier
from backend.tracking.tracker import MultiObjectTracker
from backend.monitoring.ppe_monitor import PPEMonitor
from backend.monitoring.zone_monitor import ZoneMonitor
from backend.monitoring.occupancy_monitor import OccupancyMonitor
from backend.monitoring.proximity_monitor import ProximityMonitor
from backend.core.event_engine import FactoryIntelligenceEngine
from backend.utils.image_utils import draw_overlays, encode_image_b64
from backend.utils.video_utils import is_valid_frame


def _match_pose(person_box: dict, poses: list[dict]) -> dict | None:
    px = (person_box["x1"] + person_box["x2"]) / 2.0
    py = (person_box["y1"] + person_box["y2"]) / 2.0
    best = None
    best_dist = 1e9
    for ps in poses:
        b = ps["bbox"]
        cx = (b[0] + b[2]) / 2.0
        cy = (b[1] + b[3]) / 2.0
        d = abs(px - cx) + abs(py - cy)
        if d < best_dist and d < 120.0:
            best_dist = d
            best = ps
    return best


class FrameProcessor:
    def __init__(
        self,
        detector: ObjectDetector,
        ppe_detector: PPEDetector,
        pose_estimator: PoseEstimator,
        activity_classifier: ActivityClassifier,
        tracker: MultiObjectTracker,
        ppe_monitor: PPEMonitor,
        zone_monitor: ZoneMonitor,
        occupancy_monitor: OccupancyMonitor,
        proximity_monitor: ProximityMonitor,
        event_engine: FactoryIntelligenceEngine,
        stationary_alert_frames: int = 300,
    ):
        self.detector = detector
        self.ppe_detector = ppe_detector
        self.pose_estimator = pose_estimator
        self.activity_classifier = activity_classifier
        self.tracker = tracker
        self.ppe_monitor = ppe_monitor
        self.zone_monitor = zone_monitor
        self.occupancy_monitor = occupancy_monitor
        self.proximity_monitor = proximity_monitor
        self.event_engine = event_engine
        self.stationary_alert_frames = stationary_alert_frames

    def process(self, frame: np.ndarray, camera_id: str, zone_default: str, use_tracking: bool = True) -> dict | None:
        if not is_valid_frame(frame):
            return None

        t0 = time.perf_counter()
        h, w = frame.shape[:2]

        # 1. Object Detection + Multi-Object Tracking
        detections = (
            self.detector.track(frame, tracker_cfg=self.tracker.tracker_config)
            if use_tracking
            else self.detector.detect(frame)
        )

        # 2. PPE Detection
        ppe_dets = self.ppe_detector.detect(frame)
        all_dets = detections + ppe_dets

        # 3. Person Tracking State
        people, lifecycle = self.tracker.process_detections(camera_id, detections)

        # 4. Pose Estimation + Temporal Activity Recognition
        poses = self.pose_estimator.estimate(frame) if people else []
        activity_alerts = []
        for p in people:
            matched_pose = _match_pose(p["bbox"], poses)
            act_label, act_conf, review_req = self.activity_classifier.update(
                p["track_id"], p["bbox"], p["speed_px_per_frame"], matched_pose
            )
            p["movement"] = act_label
            p["activity_confidence"] = act_conf
            if act_label == "FALLING" and review_req:
                activity_alerts.append({
                    "tracking_id": p["label"],
                    "activity": "FALLING",
                    "confidence": act_conf,
                    "severity": "REVIEW_REQUIRED",
                    "event_type": "POTENTIAL_FALL",
                    "description": f"Potential fall posture detected for {p['label']} across temporal window (operator review required).",
                })
            elif p["frames_stationary"] >= self.stationary_alert_frames:
                activity_alerts.append({
                    "tracking_id": p["label"],
                    "activity": "STATIONARY_EXTENDED",
                    "confidence": 0.75,
                    "severity": "REVIEW_REQUIRED",
                    "event_type": "EXTENDED_INACTIVITY",
                    "description": f"{p['label']} stationary for {p['frames_stationary']} consecutive frames (operator review recommended).",
                })

        # 5. PPE Compliance + Restricted Zones + Proximity
        ppe_obs = self.ppe_monitor.evaluate(people, ppe_dets)
        occupancy, zone_alerts, enriched_zones = self.zone_monitor.evaluate(camera_id, people, w, h)
        self.occupancy_monitor.record(occupancy)
        prox_alerts = self.proximity_monitor.evaluate(people, detections)

        # 6. Render Annotated Frame & Generate Events
        annotated = draw_overlays(frame, all_dets, people, enriched_zones)
        events, nl_logs = self.event_engine.generate_events(
            camera_id=camera_id,
            zone_default=zone_default,
            annotated_frame=annotated,
            people=people,
            lifecycle=lifecycle,
            ppe_obs=ppe_obs,
            zone_alerts=zone_alerts,
            proximity_alerts=prox_alerts,
            activity_alerts=activity_alerts,
        )

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        fps = round(1000.0 / max(1.0, latency_ms), 1)
        gpu_mem = round(torch.cuda.memory_allocated() / (1024 * 1024), 1) if torch.cuda.is_available() else 0.0

        return {
            "camera_id": camera_id,
            "zone": zone_default,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "fps": fps,
            "latency_ms": latency_ms,
            "gpu_memory_mb": gpu_mem,
            "tracked_people_count": len(people),
            "detections": all_dets,
            "tracks": people,
            "zone_occupancy": occupancy,
            "zones": enriched_zones,
            "new_events": [e.model_dump() for e in events],
            "natural_language_log": nl_logs,
            "annotated_frame_b64": encode_image_b64(annotated),
        }
