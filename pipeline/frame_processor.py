"""Unified per-frame processor chaining Phases 1-5."""

import base64
from datetime import datetime, timezone
from pathlib import Path
import time
import cv2
import numpy as np

from activity import ActivityVisualizer
from camera.frame_reader import is_valid_frame
from pipeline.resource_manager import ResourceManager


class UnifiedFrameProcessor:
    """Processes a validated camera frame through Detection -> Tracking -> Pose/Activity -> Spatial -> Events."""

    def __init__(self, resources: ResourceManager) -> None:
        self.res = resources

    def process_frame(
        self,
        frame: np.ndarray,
        camera_id: str,
        tracker,
        components: dict,
        frame_counter: int,
        pose_interval: int = 2,
        spatial_interval: int = 1,
        use_tracking: bool = True,
    ) -> dict | None:
        if not is_valid_frame(frame):
            return None

        t0 = time.perf_counter()
        now = time.time()
        ts_iso = datetime.fromtimestamp(now, tz=timezone.utc).isoformat()

        # 1. Phase 1/2 Detection + Phase 3 Tracking (synchronized PyTorch access across threads)
        with self.res.pose_lock:
            if use_tracking:
                raw_tracks = tracker.update(frame)
            else:
                # Single-frame detection fallback (e.g., /api/v1/detection image probe)
                preds = tracker.model.predict(
                    source=frame, conf=tracker.conf, iou=tracker.iou, imgsz=tracker.imgsz, device=tracker.device, verbose=False
                )
                raw_tracks = []
                if preds and preds[0].boxes is not None:
                    b = preds[0].boxes
                    for i in range(len(b)):
                        cid = int(b.cls[i].item())
                        raw_tracks.append({
                            "track_id": i + 1,
                            "class_id": cid,
                            "class_name": tracker.names.get(cid, str(cid)),
                            "confidence": round(float(b.conf[i].item()), 4),
                            "bbox": [round(float(v), 2) for v in b.xyxy[i].cpu().tolist()],
                        })

        # Deduplicate overlapping predictions by keeping unique track IDs per frame
        track_state = components["track_mgr"].update(camera_id, raw_tracks, frame.shape, timestamp=now)

        # 2. Phase 4 Pose + Temporal Activity (configurable interval)
        run_pose = (frame_counter % max(1, pose_interval) == 0) or not use_tracking
        if run_pose:
            with self.res.pose_lock:
                act_state = components["activity_mgr"].process_frame(camera_id, frame, track_state, timestamp=now)
        else:
            # Lightweight kinematic/zone update without running pose network on skipped interval
            orig_pose = components["activity_mgr"].pose_estimator
            components["activity_mgr"].pose_estimator = _NoOpPoseEstimator()
            try:
                act_state = components["activity_mgr"].process_frame(camera_id, frame, track_state, timestamp=now)
            finally:
                components["activity_mgr"].pose_estimator = orig_pose

        # 3. Phase 5 Blueprint Coordinate Mapping & Spatial Zone Analysis
        if frame_counter % max(1, spatial_interval) == 0:
            sp_cam = self.res.spatial_tracker.update_from_tracks(camera_id, track_state)
            spatial_obs = sp_cam["observations"]
        else:
            spatial_obs = []

        # 4. Annotate frame with pose skeletons, tracking IDs, activities & zones
        annotated = ActivityVisualizer.draw(frame, act_state)
        cv2.putText(
            annotated,
            f"{camera_id} | {ts_iso[:19]}Z",
            (12, annotated.shape[0] - 12),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (240, 240, 240),
            1,
        )

        # 5. Event Generation (Safety + Spatial), sanitizing evidence paths
        safety_evs = components["safety_gen"].generate(act_state, annotated)
        spatial_evs = self.res.spatial_event_generator.generate(spatial_obs) if spatial_obs else []
        all_new_events = safety_evs + spatial_evs

        for ev in all_new_events:
            ev.setdefault("observation_only", True)
            if ev.get("evidence_ref"):
                fname = Path(ev["evidence_ref"]).name
                ev["evidence_url"] = f"/api/v1/evidence/{fname}"
                ev.pop("evidence_ref", None)
        if all_new_events:
            self.res.event_manager.add_events(all_new_events)
            self.res.enforce_evidence_storage_limit()

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        fps = round(1000.0 / max(1.0, latency_ms), 2)

        _, jpg = cv2.imencode(".jpg", annotated, [int(cv2.IMWRITE_JPEG_QUALITY), 78])
        snap_b64 = base64.b64encode(jpg.tobytes()).decode("ascii")
        # Atomic write for latest snapshot in storage/snapshots
        snap_path = self.res.snapshots_dir / f"{camera_id}.jpg"
        tmp_snap = self.res.snapshots_dir / f".{camera_id}.tmp.jpg"
        tmp_snap.write_bytes(jpg.tobytes())
        tmp_snap.replace(snap_path)

        return {
            "camera_id": camera_id,
            "timestamp": ts_iso,
            "frame_index": frame_counter,
            "latency_ms": latency_ms,
            "fps": fps,
            "detections": raw_tracks,
            "tracks": track_state["active_tracks"],
            "zone_people_counts": track_state["zone_people_counts"],
            "activities": [
                {
                    "camera_id": o["camera_id"],
                    "track_id": o["track_id"],
                    "object_label": o["object_label"],
                    "activity": o["activity"],
                    "confidence": o["confidence"],
                    "duration_sec": o["duration_sec"],
                    "zone_id": o["zone_id"],
                    "observation_only": True,
                }
                for o in act_state["observations"]
            ],
            "spatial": spatial_obs,
            "new_events": all_new_events,
            "snapshot_b64": snap_b64,
        }


class _NoOpPoseEstimator:
    @staticmethod
    def estimate(_frame):
        return []

    @staticmethod
    def match_pose_to_bbox(_bbox, _poses):
        return None
