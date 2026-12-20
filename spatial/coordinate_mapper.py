"""Maps camera image bounding boxes (ground-contact point) into blueprint coordinates."""

import time
from spatial.blueprint_manager import BlueprintManager
from spatial.camera_calibration import CameraCalibrationManager


class CoordinateMapper:
    """
    Converts camera detections/tracks into blueprint coordinates.
    Defaults to bottom-center of bounding box as ground-contact estimate,
    with configurable anchor ('bottom_center' | 'center').
    """

    def __init__(
        self,
        calibration_manager: CameraCalibrationManager,
        blueprint_manager: BlueprintManager,
        default_anchor: str = "bottom_center",
    ) -> None:
        self.calibration_manager = calibration_manager
        self.blueprint_manager = blueprint_manager
        self.default_anchor = default_anchor

    @staticmethod
    def extract_anchor_point(bbox: list[float], anchor: str = "bottom_center") -> tuple[float, float]:
        x1, y1, x2, y2 = bbox
        cx = (x1 + x2) / 2.0
        if anchor == "center":
            cy = (y1 + y2) / 2.0
        else:
            cy = y2
        return round(cx, 2), round(cy, 2)

    def map_observation(
        self,
        camera_id: str,
        track_id: int,
        class_name: str,
        bbox: list[float],
        timestamp: float | None = None,
        anchor: str | None = None,
    ) -> dict:
        ts = timestamp if timestamp is not None else time.time()
        u, v = self.extract_anchor_point(bbox, anchor or self.default_anchor)
        cal = self.calibration_manager.get(camera_id)

        if not cal or not cal.get("calibrated") or cal.get("transform") is None:
            return {
                "camera_id": camera_id,
                "track_id": track_id,
                "object_class": class_name,
                "image_coords": [u, v],
                "blueprint_x": None,
                "blueprint_y": None,
                "meters_x": None,
                "meters_y": None,
                "floor_id": cal["floor_id"] if cal else None,
                "timestamp": ts,
                "calibrated": False,
                "calibration_confidence": 0.0,
                "position_uncertainty_px": None,
                "mapping_status": "UNCALIBRATED",
            }

        floor_id = cal["floor_id"]
        bp = self.blueprint_manager.get(floor_id)
        bounds_wh = (bp["width_px"], bp["height_px"]) if bp else None

        try:
            bx, by, in_bounds = cal["transform"].map_point(u, v, bounds_wh=bounds_wh)
        except ValueError as exc:
            return {
                "camera_id": camera_id,
                "track_id": track_id,
                "object_class": class_name,
                "image_coords": [u, v],
                "blueprint_x": None,
                "blueprint_y": None,
                "meters_x": None,
                "meters_y": None,
                "floor_id": floor_id,
                "timestamp": ts,
                "calibrated": True,
                "calibration_confidence": 0.0,
                "position_uncertainty_px": None,
                "mapping_status": f"OUT_OF_RANGE: {exc}",
            }

        meters = self.blueprint_manager.px_to_meters(floor_id, bx, by) if bp else None
        reproj = cal.get("reprojection_error_px") or 0.0
        # Uncertainty grows if projected outside blueprint bounds or far from calibrated area
        uncertainty_px = round(max(4.0, reproj * 1.5 + (0.0 if in_bounds else 40.0)), 2)
        conf = cal["calibration_confidence"] if in_bounds else round(cal["calibration_confidence"] * 0.4, 3)

        return {
            "camera_id": camera_id,
            "track_id": track_id,
            "object_class": class_name,
            "image_coords": [u, v],
            "blueprint_x": bx,
            "blueprint_y": by,
            "meters_x": meters[0] if meters else None,
            "meters_y": meters[1] if meters else None,
            "floor_id": floor_id,
            "timestamp": ts,
            "calibrated": True,
            "in_bounds": in_bounds,
            "calibration_confidence": conf,
            "position_uncertainty_px": uncertainty_px,
            "mapping_status": "OK" if in_bounds else "OUT_OF_BLUEPRINT_BOUNDS",
        }
