"""Camera field-of-view coverage projection onto blueprint coordinates."""

import cv2
import numpy as np
from spatial.camera_calibration import CameraCalibrationManager


class CameraCoverageAnalyzer:
    """Projects calibrated camera ground coverage polygons onto the blueprint and queries visibility."""

    def __init__(self, calibration_manager: CameraCalibrationManager) -> None:
        self.calibration_manager = calibration_manager

    def get_camera_coverage_polygon(self, camera_id: str) -> list[list[float]]:
        cal = self.calibration_manager.get(camera_id)
        if not cal or not cal.get("calibrated") or cal.get("transform") is None:
            return []
        w, h = cal.get("image_size", [640, 480])
        # Project lower 70% of image plane (ground-level region) to avoid horizon singularities
        img_corners = [
            [0.0, h * 0.30],
            [float(w), h * 0.30],
            [float(w), float(h)],
            [0.0, float(h)],
        ]
        poly = []
        for u, v in img_corners:
            try:
                bx, by, _ = cal["transform"].map_point(u, v)
                poly.append([bx, by])
            except ValueError:
                return []
        return poly

    def cameras_observing_point(self, floor_id: str, bx: float, by: float) -> list[str]:
        cams = []
        for cam_id, cal in self.calibration_manager.calibrations.items():
            if cal.get("floor_id") != floor_id or not cal.get("calibrated"):
                continue
            poly = self.get_camera_coverage_polygon(cam_id)
            if len(poly) >= 3:
                arr = np.array(poly, dtype=np.float32)
                if cv2.pointPolygonTest(arr, (float(bx), float(by)), False) >= 0:
                    cams.append(cam_id)
        return cams

    def cameras_observing_zone(self, zone: dict) -> list[str]:
        poly = zone.get("polygon_px", [])
        if not poly:
            return []
        cx = sum(p[0] for p in poly) / len(poly)
        cy = sum(p[1] for p in poly) / len(poly)
        return self.cameras_observing_point(zone["floor_id"], cx, cy)
