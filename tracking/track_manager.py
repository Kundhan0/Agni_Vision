"""Per-camera persistent track lifecycle, occlusion handling, and zone counting."""

import time
import cv2
import numpy as np
from tracking.trajectory_manager import TrajectoryManager


class TrackManager:
    """
    Manages temporary visual tracking IDs per camera stream.
    Does NOT assert real-world identity or perform cross-camera biometric matching.
    """

    def __init__(
        self,
        trajectory_manager: TrajectoryManager | None = None,
        lost_grace_frames: int = 30,
        zones: list[dict] | None = None,
    ) -> None:
        self.trajectory_manager = trajectory_manager or TrajectoryManager()
        self.lost_grace_frames = lost_grace_frames
        self.zones = zones or []
        self._camera_tracks: dict[str, dict[int, dict]] = {}
        self._frame_idx: dict[str, int] = {}

    @staticmethod
    def _format_label(class_name: str, track_id: int) -> str:
        prefix = class_name.upper().replace(" ", "_")
        return f"{prefix}_{track_id:03d}"

    @staticmethod
    def _point_in_polygon(nx: float, ny: float, polygon: list[list[float]]) -> bool:
        if len(polygon) < 3:
            return False
        poly = np.array(polygon, dtype=np.float32)
        return cv2.pointPolygonTest(poly, (float(nx), float(ny)), False) >= 0

    def update(
        self,
        camera_id: str,
        raw_tracks: list[dict],
        frame_shape: tuple[int, int],
        timestamp: float | None = None,
    ) -> dict:
        ts = timestamp if timestamp is not None else time.time()
        h, w = frame_shape[:2]
        fidx = self._frame_idx.get(camera_id, 0) + 1
        self._frame_idx[camera_id] = fidx
        cam_state = self._camera_tracks.setdefault(camera_id, {})

        # Deduplicate raw tracks per frame if same track_id appears twice (keep highest conf)
        deduped: dict[int, dict] = {}
        for rt in raw_tracks:
            tid = rt["track_id"]
            if tid not in deduped or rt["confidence"] > deduped[tid]["confidence"]:
                deduped[tid] = rt

        active_records: list[dict] = []
        entered: list[dict] = []
        reappeared: list[dict] = []
        lost_now: list[dict] = []
        exited: list[dict] = []

        seen_ids = set(deduped.keys())
        for tid, det in deduped.items():
            traj = self.trajectory_manager.update(camera_id, tid, det["bbox"], timestamp=ts)
            was_lost = False
            is_new = tid not in cam_state

            if is_new:
                cam_state[tid] = {
                    "track_id": tid,
                    "object_label": self._format_label(det["class_name"], tid),
                    "class_name": det["class_name"],
                    "status": "TRACKED",
                    "first_seen_frame": fidx,
                    "last_seen_frame": fidx,
                    "frames_tracked": 0,
                    "conf_history": [],
                }
            else:
                if cam_state[tid]["status"] == "LOST":
                    was_lost = True
                cam_state[tid]["status"] = "TRACKED"
                cam_state[tid]["last_seen_frame"] = fidx

            rec = cam_state[tid]
            rec["frames_tracked"] += 1
            rec["bbox"] = det["bbox"]
            rec["confidence"] = det["confidence"]
            rec["conf_history"].append(det["confidence"])
            if len(rec["conf_history"]) > 30:
                rec["conf_history"].pop(0)
            avg_conf = round(sum(rec["conf_history"]) / len(rec["conf_history"]), 4)

            item = {
                "camera_id": camera_id,
                "track_id": tid,
                "object_label": rec["object_label"],
                "class_name": det["class_name"],
                "confidence": det["confidence"],
                "avg_confidence": avg_conf,
                "bbox": det["bbox"],
                "status": "TRACKED",
                "frames_tracked": rec["frames_tracked"],
                **traj,
            }
            active_records.append(item)
            if is_new:
                entered.append(item)
            elif was_lost:
                reappeared.append(item)

        # Handle missed detections / temporary occlusion vs permanent exit
        for tid in list(cam_state.keys()):
            if tid in seen_ids:
                continue
            rec = cam_state[tid]
            missed = fidx - rec["last_seen_frame"]
            if missed == 1 and rec["status"] == "TRACKED":
                rec["status"] = "LOST"
                lost_now.append({
                    "camera_id": camera_id,
                    "track_id": tid,
                    "object_label": rec["object_label"],
                    "class_name": rec["class_name"],
                    "bbox": rec["bbox"],
                    "status": "LOST",
                })
            elif missed > self.lost_grace_frames:
                exited.append({
                    "camera_id": camera_id,
                    "track_id": tid,
                    "object_label": rec["object_label"],
                    "class_name": rec["class_name"],
                    "bbox": rec["bbox"],
                    "status": "EXITED",
                })
                del cam_state[tid]
                self.trajectory_manager.remove_track(camera_id, tid)

        # Zone occupancy counting
        zone_counts: dict[str, int] = {}
        cam_zones = [z for z in self.zones if z.get("camera_id") == camera_id]
        for z in cam_zones:
            zone_counts[z["zone_id"]] = 0
        for item in active_records:
            if item["class_name"] != "person":
                continue
            nx = item["center"][0] / max(1.0, float(w))
            ny = item["center"][1] / max(1.0, float(h))
            for z in cam_zones:
                if self._point_in_polygon(nx, ny, z.get("polygon", [])):
                    zone_counts[z["zone_id"]] += 1

        return {
            "camera_id": camera_id,
            "frame_index": fidx,
            "timestamp": ts,
            "active_tracks": active_records,
            "entered": entered,
            "reappeared": reappeared,
            "lost": lost_now,
            "exited": exited,
            "zone_people_counts": zone_counts,
            "lost_buffer_count": sum(1 for r in cam_state.values() if r["status"] == "LOST"),
        }
