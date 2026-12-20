from collections import deque
from .movement_analyzer import MovementAnalyzer


class PersonTrackerState:
    def __init__(self, trail_length: int = 30, lost_timeout_frames: int = 30):
        self.trail_length = trail_length
        self.lost_timeout_frames = lost_timeout_frames
        self.tracks: dict[int, dict] = {}
        self.lost_ids: dict[int, int] = {}
        self.frame_counter = 0

    def update(self, person_detections: list[dict]) -> tuple[list[dict], dict]:
        self.frame_counter += 1
        seen_ids = set()
        active_people = []
        entered_ids = []
        reacquired_ids = []

        for det in person_detections:
            tid = det.get("track_id")
            if tid is None:
                continue
            seen_ids.add(tid)
            b = det["bbox"]
            cx = (b["x1"] + b["x2"]) / 2.0
            cy = (b["y1"] + b["y2"]) / 2.0

            reacquired = False
            if tid in self.lost_ids:
                del self.lost_ids[tid]
                reacquired = True
                reacquired_ids.append(tid)

            if tid not in self.tracks:
                self.tracks[tid] = {
                    "track_id": tid,
                    "label": f"PERSON_{tid:03d}",
                    "trail": deque(maxlen=self.trail_length),
                    "frames_seen": 0,
                    "frames_stationary": 0,
                    "last_seen_frame": self.frame_counter,
                    "last_zone": None,
                }
                if not reacquired:
                    entered_ids.append(tid)

            st = self.tracks[tid]
            st["trail"].append((round(cx, 1), round(cy, 1)))
            st["frames_seen"] += 1
            st["last_seen_frame"] = self.frame_counter
            speed, direction = MovementAnalyzer.compute_motion(st["trail"])
            if speed < 3.5:
                st["frames_stationary"] += 1
            else:
                st["frames_stationary"] = 0

            active_people.append({
                "track_id": tid,
                "label": st["label"],
                "bbox": b,
                "center": (round(cx, 1), round(cy, 1)),
                "confidence": det["confidence"],
                "speed_px_per_frame": speed,
                "direction_deg": direction,
                "trail": list(st["trail"]),
                "frames_seen": st["frames_seen"],
                "frames_stationary": st["frames_stationary"],
                "reacquired": reacquired,
                "movement": "STANDING",
                "zone": st["last_zone"],
                "ppe_status": {},
                "activity_confidence": 0.0,
            })

        exited_ids = []
        for tid in list(self.tracks.keys()):
            if tid not in seen_ids:
                missed = self.frame_counter - self.tracks[tid]["last_seen_frame"]
                if missed == 1:
                    self.lost_ids[tid] = self.frame_counter
                elif missed > self.lost_timeout_frames:
                    exited_ids.append(tid)
                    del self.tracks[tid]
                    self.lost_ids.pop(tid, None)

        lifecycle = {
            "entered": entered_ids,
            "exited": exited_ids,
            "reacquired": reacquired_ids,
            "lost_count": len(self.lost_ids),
        }
        return active_people, lifecycle
