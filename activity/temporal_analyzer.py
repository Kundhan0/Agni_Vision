"""Per-camera temporal pose & kinematic feature buffer with smoothing."""

from collections import defaultdict, deque
import math
import numpy as np


class TemporalAnalyzer:
    """
    Stores per-camera, per-track temporal observations (never shared across cameras)
    and computes smoothed kinematic and posture metrics across consecutive frames.
    """

    def __init__(
        self,
        window_frames: int = 15,
        min_frames: int = 6,
        smoothing_window: int = 5,
        min_keypoint_conf: float = 0.30,
    ) -> None:
        self.window_frames = window_frames
        self.min_frames = min_frames
        self.smoothing_window = smoothing_window
        self.min_keypoint_conf = min_keypoint_conf
        self._buffers: dict[str, dict[int, deque]] = defaultdict(lambda: defaultdict(lambda: deque(maxlen=window_frames)))
        self._label_history: dict[str, dict[int, deque]] = defaultdict(lambda: defaultdict(lambda: deque(maxlen=smoothing_window)))

    @staticmethod
    def _extract_pose_features(bbox: list[float], pose: dict | None, min_kpt_conf: float) -> dict:
        x1, y1, x2, y2 = bbox
        bw = max(1.0, x2 - x1)
        bh = max(1.0, y2 - y1)
        aspect = bw / bh
        cy = (y1 + y2) / 2.0

        torso_angle = None
        hip_knee_ratio = None
        wrist_active = False
        valid_kpts = 0

        if pose and len(pose.get("keypoints", [])) >= 15:
            k = pose["keypoints"]
            kc = pose.get("keypoint_conf", [1.0] * len(k))
            valid_kpts = sum(1 for c in kc if c >= min_kpt_conf)

            # Shoulders (5,6), Hips (11,12), Knees (13,14), Wrists (9,10)
            if kc[5] >= min_kpt_conf and kc[6] >= min_kpt_conf and kc[11] >= min_kpt_conf and kc[12] >= min_kpt_conf:
                sh_x = (k[5][0] + k[6][0]) / 2.0
                sh_y = (k[5][1] + k[6][1]) / 2.0
                hip_x = (k[11][0] + k[12][0]) / 2.0
                hip_y = (k[11][1] + k[12][1]) / 2.0
                dx = abs(sh_x - hip_x)
                dy = max(1.0, abs(hip_y - sh_y))
                torso_angle = math.degrees(math.atan2(dx, dy))

                if kc[13] >= min_kpt_conf or kc[14] >= min_kpt_conf:
                    knee_y = k[13][1] if kc[13] >= min_kpt_conf else k[14][1]
                    hip_knee_ratio = abs(knee_y - hip_y) / bh

                if (kc[9] >= min_kpt_conf and k[9][1] < sh_y + 20) or (kc[10] >= min_kpt_conf and k[10][1] < sh_y + 20):
                    wrist_active = True

        return {
            "aspect": aspect,
            "cy": cy,
            "bh": bh,
            "torso_angle": torso_angle,
            "hip_knee_ratio": hip_knee_ratio,
            "wrist_active": wrist_active,
            "valid_kpts": valid_kpts,
        }

    def update(
        self,
        camera_id: str,
        track_id: int,
        bbox: list[float],
        speed_px: float,
        timestamp: float,
        pose: dict | None = None,
    ) -> dict:
        feats = self._extract_pose_features(bbox, pose, self.min_keypoint_conf)
        feats["speed"] = float(speed_px)
        feats["timestamp"] = float(timestamp)

        buf = self._buffers[camera_id][track_id]
        buf.append(feats)
        seq = list(buf)

        recent = seq[-min(len(seq), self.min_frames):]
        avg_speed = float(np.mean([s["speed"] for s in recent]))
        avg_aspect = float(np.mean([s["aspect"] for s in recent]))
        cy_drop = recent[-1]["cy"] - recent[0]["cy"]
        angles = [s["torso_angle"] for s in recent if s["torso_angle"] is not None]
        avg_torso_angle = float(np.mean(angles)) if angles else None
        hk_ratios = [s["hip_knee_ratio"] for s in recent if s["hip_knee_ratio"] is not None]
        avg_hip_knee = float(np.mean(hk_ratios)) if hk_ratios else None
        wrist_ratio = sum(1 for s in recent if s["wrist_active"]) / max(1, len(recent))

        return {
            "frames_observed": len(seq),
            "window_ready": len(seq) >= self.min_frames,
            "avg_speed": round(avg_speed, 2),
            "avg_aspect": round(avg_aspect, 3),
            "cy_drop": round(cy_drop, 2),
            "avg_torso_angle": round(avg_torso_angle, 2) if avg_torso_angle is not None else None,
            "avg_hip_knee_ratio": round(avg_hip_knee, 3) if avg_hip_knee is not None else None,
            "wrist_active_ratio": round(wrist_ratio, 2),
            "valid_keypoints": feats["valid_kpts"],
        }

    def smooth_label(self, camera_id: str, track_id: int, label: str) -> str:
        hist = self._label_history[camera_id][track_id]
        hist.append(label)
        counts: dict[str, int] = {}
        for l in hist:
            counts[l] = counts.get(l, 0) + 1
        return max(counts, key=counts.get)

    def clear_track(self, camera_id: str, track_id: int) -> None:
        self._buffers.get(camera_id, {}).pop(track_id, None)
        self._label_history.get(camera_id, {}).pop(track_id, None)
