import math


class ProximityMonitor:
    """
    Computes pixel-space proximity between tracked workers and detected hazards
    (forklifts, industrial vehicles, machinery). Never claims physical meters
    unless camera calibration (calibrated_meters_per_pixel) is configured.
    """

    def __init__(
        self,
        danger_px: float = 110.0,
        warning_px: float = 180.0,
        hazard_classes: list[str] | None = None,
        meters_per_pixel: float | None = None,
    ):
        self.danger_px = danger_px
        self.warning_px = warning_px
        self.hazard_classes = set(hazard_classes or ["forklift", "industrial_vehicle", "machinery"])
        self.meters_per_pixel = meters_per_pixel

    def evaluate(self, people: list[dict], detections: list[dict]) -> list[dict]:
        hazards = [d for d in detections if d["class_name"] in self.hazard_classes]
        alerts = []
        for p in people:
            px, py = p["center"]
            for h in hazards:
                hb = h["bbox"]
                hx = (hb["x1"] + hb["x2"]) / 2.0
                hy = (hb["y1"] + hb["y2"]) / 2.0
                dist_px = math.hypot(px - hx, py - hy)
                unit_note = (
                    f"{dist_px * self.meters_per_pixel:.2f} m (calibrated)"
                    if self.meters_per_pixel
                    else f"{dist_px:.0f} px (uncalibrated pixel distance)"
                )
                if dist_px <= self.danger_px:
                    alerts.append({
                        "tracking_id": p["label"],
                        "detected_object": h["class_name"],
                        "confidence": min(p["confidence"], h["confidence"]),
                        "severity": "CRITICAL",
                        "event_type": "PROXIMITY_DANGER",
                        "description": f"{p['label']} within danger zone of {h['class_name']} ({unit_note}).",
                    })
                elif dist_px <= self.warning_px:
                    alerts.append({
                        "tracking_id": p["label"],
                        "detected_object": h["class_name"],
                        "confidence": min(p["confidence"], h["confidence"]),
                        "severity": "WARNING",
                        "event_type": "PROXIMITY_WARNING",
                        "description": f"{p['label']} approaching {h['class_name']} ({unit_note}).",
                    })
        return alerts
