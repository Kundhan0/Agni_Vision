"""Renders blueprint map with zones, camera coverage, trajectories, and tracked objects."""

import math
import cv2
import numpy as np
from spatial.blueprint_manager import BlueprintManager
from spatial.camera_calibration import CameraCalibrationManager
from spatial.camera_coverage import CameraCoverageAnalyzer
from spatial.zone_manager import SpatialZoneManager


class SpatialVisualizer:
    """Composes an annotated blueprint image showing spatial intelligence state."""

    @staticmethod
    def render_floor(
        floor_id: str,
        blueprint_manager: BlueprintManager,
        calibration_manager: CameraCalibrationManager,
        coverage_analyzer: CameraCoverageAnalyzer,
        zone_manager: SpatialZoneManager,
        observations: list[dict],
        events: list[dict] | None = None,
    ) -> np.ndarray:
        bp = blueprint_manager.get(floor_id)
        if not bp:
            raise KeyError(f"Blueprint not loaded for floor '{floor_id}'")

        canvas = bp["image"].copy()
        overlay = canvas.copy()

        # 1. Draw industrial zones
        for z in zone_manager.zones:
            if z.get("floor_id") != floor_id:
                continue
            pts = np.array(z.get("polygon_px", []), dtype=np.int32)
            if len(pts) < 3:
                continue
            color = (0, 60, 230) if z.get("restricted") else ((0, 165, 255) if z.get("pedestrian_only") else (40, 150, 80))
            cv2.fillPoly(overlay, [pts], color)
            cv2.polylines(canvas, [pts], isClosed=True, color=color, thickness=2)

        canvas = cv2.addWeighted(overlay, 0.14, canvas, 0.86, 0)

        # 2. Draw camera positions & calibrated coverage polygons
        for cam_id, cal in calibration_manager.calibrations.items():
            if cal.get("floor_id") != floor_id:
                continue
            cx, cy = [int(v) for v in cal["position_px"]]
            poly = coverage_analyzer.get_camera_coverage_polygon(cam_id)
            if len(poly) >= 3:
                pts = np.array(poly, dtype=np.int32)
                cv2.polylines(canvas, [pts], isClosed=True, color=(200, 140, 20), thickness=1)
            cv2.circle(canvas, (cx, cy), 9, (220, 120, 0), -1)
            rad = math.radians(cal.get("viewing_direction_deg", 0.0))
            tx, ty = int(cx + 28 * math.cos(rad)), int(cy + 28 * math.sin(rad))
            cv2.arrowedLine(canvas, (cx, cy), (tx, ty), (220, 120, 0), 2, tipLength=0.35)
            cv2.putText(canvas, cam_id, (cx + 12, cy - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180, 90, 0), 2)

        # 3. Draw blueprint trajectories and mapped objects
        for obs in observations:
            if obs.get("floor_id") != floor_id or obs.get("blueprint_x") is None:
                continue
            bx, by = int(obs["blueprint_x"]), int(obs["blueprint_y"])
            cls_name = obs["object_class"]
            color = (30, 170, 40) if cls_name == "person" else ((0, 130, 255) if "forklift" in cls_name else (180, 60, 180))

            traj = obs.get("blueprint_trajectory", [])
            for i in range(1, len(traj)):
                p1 = (int(traj[i - 1][0]), int(traj[i - 1][1]))
                p2 = (int(traj[i][0]), int(traj[i][1]))
                cv2.line(canvas, p1, p2, color, 2)

            cv2.circle(canvas, (bx, by), 7, color, -1)
            cv2.circle(canvas, (bx, by), 9, (255, 255, 255), 2)
            lbl = f"{obs['camera_id']}:{obs.get('object_label', obs['track_id'])}"
            cv2.putText(canvas, lbl, (bx + 10, by + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (20, 25, 35), 2)

        # 4. Draw recent spatial events banner
        if events:
            y = 780
            for ev in events[:3]:
                cv2.putText(canvas, f"[{ev['severity']}] {ev['description']}", (50, y), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 0, 210), 2)
                y -= 20

        return canvas
