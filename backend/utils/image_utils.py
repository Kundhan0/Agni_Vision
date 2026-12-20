import base64
import cv2
import numpy as np


def decode_image_bytes(data: bytes) -> np.ndarray | None:
    arr = np.frombuffer(data, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    return img


def encode_image_b64(frame: np.ndarray, quality: int = 80) -> str:
    ok, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        return ""
    return base64.b64encode(buf.tobytes()).decode("ascii")


def draw_overlays(
    frame: np.ndarray,
    detections: list[dict],
    tracks: list[dict],
    zones: list[dict],
    events: list[dict] | None = None,
) -> np.ndarray:
    canvas = frame.copy()
    h, w = canvas.shape[:2]

    # Draw configured zones
    for z in zones:
        poly = z.get("polygon", [])
        if len(poly) >= 3:
            pts = np.array([[int(px * w), int(py * h)] for px, py in poly], dtype=np.int32)
            color = (0, 140, 255) if z.get("restricted") else (80, 200, 120)
            cv2.polylines(canvas, [pts], isClosed=True, color=color, thickness=2)
            cv2.putText(
                canvas,
                f"{z.get('zone_id', 'ZONE')} (occ:{z.get('occupancy', 0)}/{z.get('max_occupancy', '-')})",
                (pts[0][0], max(20, pts[0][1] - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                color,
                2,
            )

    # Draw detection boxes
    for d in detections:
        b = d["bbox"]
        x1, y1, x2, y2 = int(b["x1"]), int(b["y1"]), int(b["x2"]), int(b["y2"])
        cls_name = d["class_name"]
        conf = d["confidence"]
        color = (0, 220, 130)
        if "no_" in cls_name:
            color = (0, 70, 255)
        elif cls_name in ("forklift", "industrial_vehicle", "machinery"):
            color = (255, 175, 0)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)
        label = f"{cls_name} {conf:.2f}"
        if d.get("track_id") is not None:
            label = f"ID:{d['track_id']} {label}"
        cv2.putText(canvas, label, (x1, max(16, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

    # Draw tracking trails and activity labels
    for t in tracks:
        trail = t.get("trail", [])
        if len(trail) >= 2:
            for i in range(1, len(trail)):
                p1 = (int(trail[i - 1][0]), int(trail[i - 1][1]))
                p2 = (int(trail[i][0]), int(trail[i][1]))
                cv2.line(canvas, p1, p2, (255, 220, 0), 2)
        b = t["bbox"]
        cv2.putText(
            canvas,
            f"{t['label']} [{t['movement']}]",
            (int(b["x1"]), min(h - 8, int(b["y2"]) + 16)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (255, 235, 120),
            1,
        )

    return canvas
