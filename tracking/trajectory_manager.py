"""Trajectory and movement history manager for tracked workers and vehicles."""

from collections import deque
import math
import time


class TrajectoryManager:
    """Maintains center-point trajectories, speeds, durations, and stationary status."""

    def __init__(
        self,
        max_history: int = 60,
        stationary_speed_px_thresh: float = 2.5,
        stationary_duration_sec: float = 10.0,
    ) -> None:
        self.max_history = max_history
        self.stationary_speed_px_thresh = stationary_speed_px_thresh
        self.stationary_duration_sec = stationary_duration_sec
        self._histories: dict[str, dict[int, dict]] = {}

    def update(self, camera_id: str, track_id: int, bbox: list[float], timestamp: float | None = None) -> dict:
        ts = timestamp if timestamp is not None else time.time()
        cam_hist = self._histories.setdefault(camera_id, {})
        cx = round((bbox[0] + bbox[2]) / 2.0, 2)
        cy = round((bbox[1] + bbox[3]) / 2.0, 2)

        if track_id not in cam_hist:
            cam_hist[track_id] = {
                "points": deque(maxlen=self.max_history),
                "first_seen_ts": ts,
                "last_seen_ts": ts,
                "stationary_since_ts": ts,
                "speed_px": 0.0,
                "direction_deg": None,
                "is_moving": False,
                "is_stationary_extended": False,
            }

        st = cam_hist[track_id]
        prev_pts = st["points"]
        if prev_pts:
            px, py = prev_pts[-1]
            dx, dy = cx - px, cy - py
            speed = round(math.hypot(dx, dy), 2)
            direction = round(math.degrees(math.atan2(dy, dx)), 1) if speed > 0.5 else None
        else:
            speed = 0.0
            direction = None

        prev_pts.append((cx, cy))
        st["last_seen_ts"] = ts
        st["speed_px"] = speed
        st["direction_deg"] = direction
        st["is_moving"] = speed >= self.stationary_speed_px_thresh

        if st["is_moving"]:
            st["stationary_since_ts"] = ts
            st["is_stationary_extended"] = False
        else:
            stationary_dur = ts - st["stationary_since_ts"]
            st["is_stationary_extended"] = stationary_dur >= self.stationary_duration_sec

        return {
            "center": [cx, cy],
            "trajectory": list(prev_pts),
            "speed_px": speed,
            "direction_deg": direction,
            "is_moving": st["is_moving"],
            "is_stationary_extended": st["is_stationary_extended"],
            "tracking_duration_sec": round(ts - st["first_seen_ts"], 2),
            "stationary_duration_sec": round(ts - st["stationary_since_ts"], 2),
        }

    def remove_track(self, camera_id: str, track_id: int) -> None:
        if camera_id in self._histories:
            self._histories[camera_id].pop(track_id, None)
