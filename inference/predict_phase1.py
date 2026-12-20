#!/usr/bin/env python3
"""
predict_phase1.py
Standalone Phase 1 inference script supporting:
- Single image inference
- Batch image directory inference
- Local video inference
Draws bounding boxes, class labels, and confidence scores with configurable --conf.
Does NOT perform identity/face recognition or fire/smoke detection.
"""

import argparse
import json
from pathlib import Path
import cv2
import torch
from ultralytics import YOLO

BASE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_WEIGHTS = BASE_DIR / "weights" / "phase1_best.pt"
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv"}


def run_image(model: YOLO, img_path: Path, out_dir: Path, conf: float, device: str) -> dict:
    res = model.predict(str(img_path), conf=conf, device=device, verbose=False)[0]
    out_dir.mkdir(parents=True, exist_ok=True)
    out_img = out_dir / f"pred_{img_path.name}"
    cv2.imwrite(str(out_img), res.plot())
    dets = []
    if res.boxes is not None:
        for i in range(len(res.boxes)):
            cid = int(res.boxes.cls[i].item())
            dets.append({
                "class": res.names[cid],
                "confidence": round(float(res.boxes.conf[i].item()), 4),
                "bbox_xyxy": [round(float(v), 1) for v in res.boxes.xyxy[i].cpu().tolist()],
            })
    return {"file": str(img_path), "output": str(out_img), "detections": dets}


def run_video(model: YOLO, vid_path: Path, out_dir: Path, conf: float, device: str, max_frames: int | None = None) -> dict:
    cap = cv2.VideoCapture(str(vid_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {vid_path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    out_dir.mkdir(parents=True, exist_ok=True)
    out_vid = out_dir / f"pred_{vid_path.stem}.mp4"
    writer = cv2.VideoWriter(str(out_vid), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))

    frame_count = 0
    total_dets = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        res = model.predict(frame, conf=conf, device=device, verbose=False)[0]
        if res.boxes is not None:
            total_dets += len(res.boxes)
        writer.write(res.plot())
        frame_count += 1
        if max_frames and frame_count >= max_frames:
            break

    cap.release()
    writer.release()
    return {"video": str(vid_path), "output": str(out_vid), "frames_processed": frame_count, "total_detections": total_dets}


def main():
    parser = argparse.ArgumentParser(description="Agni Map Phase 1 Detector Inference")
    parser.add_argument("--source", required=True, help="Image path, directory of images, or video path")
    parser.add_argument("--weights", default=str(DEFAULT_WEIGHTS))
    parser.add_argument("--conf", type=float, default=0.35)
    parser.add_argument("--out-dir", default=str(BASE_DIR / "runs" / "phase1_inference"))
    parser.add_argument("--max-video-frames", type=int, default=None)
    args = parser.parse_args()

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    model = YOLO(args.weights)
    src = Path(args.source)
    out_dir = Path(args.out_dir)

    if src.is_dir():
        imgs = sorted(p for p in src.iterdir() if p.suffix.lower() in IMAGE_EXTS)
        results = [run_image(model, p, out_dir, args.conf, device) for p in imgs]
        print(json.dumps({"mode": "batch_images", "count": len(results), "results": results}, indent=2))
    elif src.suffix.lower() in VIDEO_EXTS:
        res = run_video(model, src, out_dir, args.conf, device, args.max_video_frames)
        print(json.dumps({"mode": "video", **res}, indent=2))
    elif src.suffix.lower() in IMAGE_EXTS:
        res = run_image(model, src, out_dir, args.conf, device)
        print(json.dumps({"mode": "single_image", **res}, indent=2))
    else:
        raise ValueError(f"Unsupported input source: {src}")


if __name__ == "__main__":
    main()
