"""Temporal + spatial industrial human activity classifier."""


def _box_iou(b1: list[float], b2: list[float]) -> float:
    x1, y1 = max(b1[0], b2[0]), max(b1[1], b2[1])
    x2, y2 = min(b1[2], b2[2]), min(b1[3], b2[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    a1 = max(1e-6, (b1[2] - b1[0]) * (b1[3] - b1[1]))
    a2 = max(1e-6, (b2[2] - b2[0]) * (b2[3] - b2[1]))
    return inter / max(1e-6, a1 + a2 - inter)


class Phase4ActivityClassifier:
    """
    Classifies worker activities over a temporal window using pose keypoints,
    kinematics, zone context, and nearby machinery/objects.
    Returns 'uncertain' when temporal buffer or pose evidence is insufficient.
    """

    SUPPORTED_ACTIVITIES = (
        "walking",
        "standing",
        "sitting",
        "bending",
        "possible_fall",
        "working_near_machinery",
        "entering_restricted_zone",
        "stationary_extended",
        "carrying_or_handling",
        "uncertain",
    )

    def __init__(self, thresholds: dict, conf_threshold: float = 0.60) -> None:
        self.t = thresholds
        self.conf_threshold = conf_threshold

    def classify(
        self,
        temporal_stats: dict,
        zone_info: dict,
        near_machinery: bool,
        stationary_duration_sec: float,
        handling_object: bool = False,
    ) -> tuple[str, float]:
        """Returns (activity_label, confidence)."""
        if not temporal_stats.get("window_ready", False):
            # Do not commit to high-stakes posture classification from a single frame
            spd = temporal_stats.get("avg_speed", 0.0)
            if spd >= self.t.get("walking_speed_px", 2.5):
                return "walking", 0.52
            return "uncertain", 0.40

        avg_speed = temporal_stats["avg_speed"]
        avg_aspect = temporal_stats["avg_aspect"]
        cy_drop = temporal_stats["cy_drop"]
        torso_angle = temporal_stats["avg_torso_angle"]
        hip_knee = temporal_stats["avg_hip_knee_ratio"]
        wrist_ratio = temporal_stats["wrist_active_ratio"]
        valid_kpts = temporal_stats["valid_keypoints"]

        # 1. Sudden posture change / possible fall (temporal confirmation required)
        if (
            avg_aspect >= self.t.get("falling_aspect_ratio", 1.30)
            and cy_drop >= self.t.get("falling_vertical_drop_px", 25.0)
            and avg_speed < self.t.get("running_speed_px", 15.0)
        ):
            conf = min(0.92, 0.68 + 0.12 * (avg_aspect - self.t.get("falling_aspect_ratio", 1.30)))
            return "possible_fall", round(conf, 3)

        # 2. Entering a configured restricted zone
        if zone_info.get("restricted", False):
            return "entering_restricted_zone", 0.88

        # 3. Working near machinery
        if near_machinery or zone_info.get("zone_type") == "machinery":
            conf = 0.82 if near_machinery else 0.74
            return "working_near_machinery", conf

        # 4. Bending
        if torso_angle is not None and torso_angle >= self.t.get("bending_torso_angle_deg", 38.0):
            return "bending", 0.76

        # 5. Remaining stationary beyond configured duration
        if avg_speed < self.t.get("walking_speed_px", 2.5) and stationary_duration_sec >= self.t.get("stationary_duration_sec", 15.0):
            return "stationary_extended", 0.80

        # 6. Sitting
        if hip_knee is not None and hip_knee <= self.t.get("sitting_hip_knee_ratio", 0.15) and avg_speed < self.t.get("walking_speed_px", 2.5):
            return "sitting", 0.72

        # 7. Carrying or handling object
        if handling_object or (wrist_ratio >= 0.5 and avg_speed >= self.t.get("walking_speed_px", 2.5)):
            return "carrying_or_handling", 0.68

        # 8. Walking
        if avg_speed >= self.t.get("walking_speed_px", 2.5):
            return "walking", 0.85

        # 9. Standing (when posture confidence is supported; otherwise uncertain)
        if valid_kpts >= 5 or avg_speed < self.t.get("walking_speed_px", 2.5):
            conf = 0.80 if valid_kpts >= 5 else 0.55
            if conf < self.conf_threshold:
                return "uncertain", conf
            return "standing", conf

        return "uncertain", 0.35
