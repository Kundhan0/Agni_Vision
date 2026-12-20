"""OpenCV visualization utilities for Phase 3 multi-object tracking."""

import cv2
import numpy as np


CLASS_COLORS = {
    "person": (60, 220, 120),
    "forklift": (0, 175, 255),
    "industrial_vehicle": (0, 140, 255),
    "machinery": (255, 160, 40),
    "hardhat": (200, 220, 60),
    "no_hardhat": (0, 60, 255),
    "safety_vest": (80, 230, 220),
    "no_safety_vest": (40, 90, 255),
}


class TrackVisualizer:
    """Draws bounding boxes, tracking IDs, trajectories, and zone counts."""

    @staticmethod
    def draw(frame: np.ndarray, track_state: dict, zones: list[dict] | None = None) -> np.ndarray:
        canvas = frame.copy()
        h, w = canvas.shape[:2]
        cam_id = track_state.get("camera_id", "CAM")
        zone_counts = track_state.get("zone_people_counts", {})

        for z in (zones or []):
            if z.get("camera_id") != cam_id:
                continue
            poly = z.get("polygon", [])
            if len(poly) >= 3:
                pts = np.array([[int(px * w), int(py * h)] for px, py in poly], dtype=np.int32)
                cv2.polylines(canvas, [pts], isClosed=True, color=(255, 200, 0), thickness=2)
                cnt = zone_counts.get(z["zone_id"], 0)
                cv2.putText(
                    canvas,
                    f"{z['zone_id']}: {cnt}",
                    (pts[0][0], max(20, pts[0][1] - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (255, 200, 0),
                    2,
                )

        for item in track_state.get("active_tracks", []):
            x1, y1, x2, y2 = [int(v) for v in item["bbox"]]
            cname = item["class_name"]
            color = CLASS_COLORS.get(cname, (180, 180, 255))
            cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)

            tag = f"{item['object_label']} ({item['confidence']:.2f})"
            if item.get("is_stationary_extended"):
                tag += " [STATIONARY]"
            cv2.putText(canvas, tag, (x1, max(16, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.48, color, 2)

            pts = item.get("trajectory", [])
            for i in range(1, len(pts)):
                p1 = (int(pts[i - 1][0]), int(pts[i - 1][1]))
                p2 = (int(pts[i][0]), int(pts[i][1]))
                cv2.line(canvas, p1, p2, color, 2)

        cv2.putText(
            canvas,
            f"CAM: {cam_id} | Active Tracks: {len(track_state.get('active_tracks', []))}",
            (12, 24),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (255, 255, 255),
            2,
        )
        return canvas
