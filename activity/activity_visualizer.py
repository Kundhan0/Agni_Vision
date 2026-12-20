"""OpenCV visualization for Phase 4 pose skeletons, activities, and safety zones."""

import cv2
import numpy as np

SKELETON_EDGES = [
    (5, 6), (5, 7), (7, 9), (6, 8), (8, 10),
    (5, 11), (6, 12), (11, 12), (11, 13), (13, 15), (12, 14), (14, 16),
]


class ActivityVisualizer:
    """Draws pose keypoints, temporary IDs, smoothed activity labels, and zone polygons."""

    @staticmethod
    def draw(frame: np.ndarray, activity_state: dict, active_events: list[dict] | None = None) -> np.ndarray:
        canvas = frame.copy()
        h, w = canvas.shape[:2]

        for z in activity_state.get("zone_summary", []):
            poly = z.get("polygon", [])
            if len(poly) >= 3:
                pts = np.array([[int(px * w), int(py * h)] for px, py in poly], dtype=np.int32)
                color = (0, 80, 255) if z.get("restricted") else (255, 200, 0)
                cv2.polylines(canvas, [pts], isClosed=True, color=color, thickness=2)
                cv2.putText(
                    canvas,
                    f"{z['zone_id']} ({z['occupancy']}/{z.get('max_occupancy', '-')})",
                    (pts[0][0], max(18, pts[0][1] - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.48,
                    color,
                    2,
                )

        for obs in activity_state.get("observations", []):
            x1, y1, x2, y2 = [int(v) for v in obs["bbox"]]
            act = obs["activity"]
            color = (0, 220, 120)
            if act in ("possible_fall", "entering_restricted_zone"):
                color = (0, 60, 255)
            elif act in ("working_near_machinery", "stationary_extended"):
                color = (0, 180, 255)
            elif act == "uncertain":
                color = (180, 180, 180)

            cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)
            label = f"{obs['object_label']} | {act} ({obs['confidence']:.2f})"
            cv2.putText(canvas, label, (x1, max(18, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.48, color, 2)

            kpts = obs.get("keypoints")
            if kpts:
                for kx, ky in kpts:
                    if kx > 0 and ky > 0:
                        cv2.circle(canvas, (int(kx), int(ky)), 3, (255, 230, 80), -1)
                for a, b in SKELETON_EDGES:
                    if a < len(kpts) and b < len(kpts):
                        xa, ya = kpts[a]
                        xb, yb = kpts[b]
                        if xa > 0 and ya > 0 and xb > 0 and yb > 0:
                            cv2.line(canvas, (int(xa), int(ya)), (int(xb), int(yb)), (255, 200, 40), 2)

        if active_events:
            y_off = 26
            for ev in active_events[:3]:
                cv2.putText(
                    canvas,
                    f"[{ev['severity']}] {ev['event_type']} ({ev.get('object_label', '')})",
                    (12, y_off),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (0, 80, 255),
                    2,
                )
                y_off += 22

        return canvas
