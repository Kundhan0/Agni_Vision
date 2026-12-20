"""Real-time structured tracking event generator."""

from datetime import datetime, timezone
import time


class TrackingEventGenerator:
    """
    Emits structured tracking events:
    PERSON_ENTERED, PERSON_EXITED, VEHICLE_DETECTED, FORKLIFT_MOVEMENT,
    WORKER_STATIONARY, OBJECT_TRACK_LOST, OBJECT_REAPPEARED.
    Never classifies a worker as injured or in danger solely from stationary status.
    """

    VEHICLE_CLASSES = {"forklift", "industrial_vehicle", "machinery"}

    def __init__(self, cooldown_sec: float = 4.0) -> None:
        self.cooldown_sec = cooldown_sec
        self._last_emitted: dict[str, float] = {}

    def _allow(self, key: str, now_ts: float) -> bool:
        if now_ts - self._last_emitted.get(key, 0.0) >= self.cooldown_sec:
            self._last_emitted[key] = now_ts
            return True
        return False

    @staticmethod
    def _make_event(event_type: str, camera_id: str, item: dict, ts_iso: str, note: str) -> dict:
        return {
            "event_type": event_type,
            "timestamp": ts_iso,
            "camera_id": camera_id,
            "track_id": item.get("track_id"),
            "object_label": item.get("object_label"),
            "class_name": item.get("class_name"),
            "coordinates_bbox": item.get("bbox"),
            "center": item.get("center"),
            "confidence": item.get("confidence"),
            "note": note,
        }

    def generate(self, state: dict) -> list[dict]:
        cam_id = state["camera_id"]
        now_ts = state.get("timestamp") or time.time()
        ts_iso = datetime.fromtimestamp(now_ts, tz=timezone.utc).isoformat()
        events: list[dict] = []

        for item in state.get("entered", []):
            cname = item["class_name"]
            if cname == "person":
                events.append(self._make_event(
                    "PERSON_ENTERED", cam_id, item, ts_iso, f"{item['object_label']} entered view."
                ))
            elif cname in self.VEHICLE_CLASSES:
                events.append(self._make_event(
                    "VEHICLE_DETECTED", cam_id, item, ts_iso, f"{cname} ({item['object_label']}) detected."
                ))

        for item in state.get("exited", []):
            if item["class_name"] == "person":
                events.append(self._make_event(
                    "PERSON_EXITED", cam_id, item, ts_iso, f"{item['object_label']} exited view."
                ))

        for item in state.get("lost", []):
            events.append(self._make_event(
                "OBJECT_TRACK_LOST", cam_id, item, ts_iso, f"{item['object_label']} track temporarily lost."
            ))

        for item in state.get("reappeared", []):
            events.append(self._make_event(
                "OBJECT_REAPPEARED", cam_id, item, ts_iso, f"{item['object_label']} reacquired."
            ))

        for item in state.get("active_tracks", []):
            cname = item["class_name"]
            tid = item["track_id"]
            if cname == "forklift" and item.get("is_moving"):
                if self._allow(f"forklift_move:{cam_id}:{tid}", now_ts):
                    events.append(self._make_event(
                        "FORKLIFT_MOVEMENT", cam_id, item, ts_iso,
                        f"{item['object_label']} moving at {item.get('speed_px', 0.0)} px/frame.",
                    ))
            elif cname == "person" and item.get("is_stationary_extended"):
                if self._allow(f"worker_stat:{cam_id}:{tid}", now_ts):
                    events.append(self._make_event(
                        "WORKER_STATIONARY", cam_id, item, ts_iso,
                        f"{item['object_label']} stationary for {item.get('stationary_duration_sec', 0)}s (status observation only; not a danger/injury determination).",
                    ))

        return events
