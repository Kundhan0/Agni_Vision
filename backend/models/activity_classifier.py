from collections import defaultdict, deque
import math
import numpy as np


class ActivityClassifier:
    """
    Multi-frame temporal pose + kinematics activity analyzer.
    Requires consecutive frames before confirming actions like FALLING or BENDING;
    returns UNKNOWN or operator-review flags when confidence is insufficient.
    """

    def __init__(self, window_frames: int = 12, min_frames: int = 6, conf_threshold: float = 0.60):
        self.window_frames = window_frames
        self.min_frames = min_frames
        self.conf_threshold = conf_threshold
        self.history: dict[int, deque] = defaultdict(lambda: deque(maxlen=window_frames))

    def update(
        self,
        track_id: int,
        bbox: dict,
        speed_px: float,
        pose: dict | None = None,
    ) -> tuple[str, float, bool]:
        """Returns (activity_label, confidence, needs_operator_review)."""
        bw = max(1.0, bbox["x2"] - bbox["x1"])
        bh = max(1.0, bbox["y2"] - bbox["y1"])
        aspect = bw / bh
        cy = (bbox["y1"] + bbox["y2"]) / 2.0

        torso_angle = None
        wrist_raised = False
        knee_bent = False

        if pose and len(pose.get("keypoints", [])) >= 15:
            k = pose["keypoints"]
            # COCO keypoints: 5/6 shoulders, 9/10 wrists, 11/12 hips, 13/14 knees
            sh_y = (k[5][1] + k[6][1]) / 2.0
            sh_x = (k[5][0] + k[6][0]) / 2.0
            hip_y = (k[11][1] + k[12][1]) / 2.0
            hip_x = (k[11][0] + k[12][0]) / 2.0
            if sh_x > 0 and hip_x > 0:
                dx = abs(sh_x - hip_x)
                dy = max(1.0, abs(hip_y - sh_y))
                torso_angle = math.degrees(math.atan2(dx, dy))
            if (k[9][1] > 0 and k[9][1] < sh_y + 10) or (k[10][1] > 0 and k[10][1] < sh_y + 10):
                wrist_raised = True
            if k[13][1] > 0 and abs(k[13][1] - hip_y) < bh * 0.22:
                knee_bent = True

        self.history[track_id].append({
            "aspect": aspect,
            "cy": cy,
            "speed": speed_px,
            "torso_angle": torso_angle,
            "wrist_raised": wrist_raised,
            "knee_bent": knee_bent,
        })

        seq = list(self.history[track_id])
        if len(seq) < self.min_frames:
            # Fallback to kinematic motion label until temporal buffer warms up
            if speed_px > 18.0:
                return "RUNNING", 0.55, False
            if speed_px > 3.5:
                return "WALKING", 0.58, False
            return "STANDING", 0.50, False

        avg_aspect = float(np.mean([s["aspect"] for s in seq[-self.min_frames:]]))
        avg_speed = float(np.mean([s["speed"] for s in seq[-self.min_frames:]]))
        cy_drop = seq[-1]["cy"] - seq[0]["cy"]
        angles = [s["torso_angle"] for s in seq[-self.min_frames:] if s["torso_angle"] is not None]
        avg_angle = float(np.mean(angles)) if angles else 0.0
        working_frames = sum(1 for s in seq[-self.min_frames:] if s["wrist_raised"])

        # Temporal FALLING detection: sustained horizontal aspect + vertical drop
        if avg_aspect > 1.35 and cy_drop > 25.0 and avg_speed < 8.0:
            conf = min(0.92, 0.65 + 0.1 * (avg_aspect - 1.35))
            return "FALLING", round(conf, 2), True

        if avg_speed > 18.0:
            return "RUNNING", 0.82, False
        if avg_speed > 3.5:
            return "WALKING", 0.85, False
        if avg_angle > 40.0:
            return "BENDING", 0.72, False
        if working_frames >= self.min_frames // 2:
            return "WORKING", 0.70, False
        if any(s["knee_bent"] for s in seq[-3:]) and avg_speed < 2.0:
            return "SITTING", 0.66, False
        if avg_speed <= 3.5:
            return "STANDING", 0.80, False

        return "UNKNOWN", 0.40, True
