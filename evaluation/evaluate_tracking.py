#!/usr/bin/env python3
"""
evaluate_tracking.py
Evaluates ByteTrack vs BoT-SORT on:
1. Real static factory CCTV sequence (hf_industrial_static_cameras video5, 120 frames)
   - Reports FPS, latency, GPU memory, continuity (no GT track IDs -> MOTA/IDF1/HOTA marked N/A).
2. Controlled ground-truth multi-scenario benchmark (single/multi-person, occlusion,
   vehicles, stationary, crowded, camera pan, low-light) using real object crops
   so MOTA, IDF1, HOTA, and ID switches can be computed mathematically.
"""

import io
import json
import math
import time
from collections import defaultdict
from pathlib import Path
import cv2
import numpy as np
import pyarrow.parquet as pq
import torch
import yaml
from PIL import Image
from scipy.optimize import linear_sum_assignment

from tracking import ByteTrackTracker, BoTSORTTracker, TrackManager, TrajectoryManager, TrackingEventGenerator, TrackVisualizer

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_ROOT = (BASE_DIR.parent / "agni-vision-data").resolve()
OUT_DIR = BASE_DIR / "runs" / "phase3_tracking"
REPORT_JSON = BASE_DIR / "reports" / "phase3_tracking_metrics.json"


def box_iou(a, b) -> float:
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    return inter / max(1e-6, area_a + area_b - inter)


def compute_mot_metrics(gt_frames: list[list[tuple[int, list[float]]]], pred_frames: list[list[tuple[int, list[float]]]], iou_thresh: float = 0.4) -> dict:
    """Computes MOTA, IDF1, HOTA (DetA/AssA geometric mean), ID switches, and continuity."""
    total_gt = 0
    total_fp = 0
    total_fn = 0
    id_switches = 0
    last_gt_to_pred: dict[int, int] = {}
    gt_id_frames = defaultdict(int)
    gt_matched_frames = defaultdict(int)

    # For IDF1 & HOTA global ID matching
    co_occur = defaultdict(int)
    gt_counts = defaultdict(int)
    pred_counts = defaultdict(int)
    tp_total = 0

    for gts, preds in zip(gt_frames, pred_frames):
        total_gt += len(gts)
        for gid, _ in gts:
            gt_id_frames[gid] += 1
            gt_counts[gid] += 1
        for pid, _ in preds:
            pred_counts[pid] += 1

        if not gts and not preds:
            continue
        if not gts:
            total_fp += len(preds)
            continue
        if not preds:
            total_fn += len(gts)
            continue

        iou_mat = np.zeros((len(gts), len(preds)), dtype=np.float32)
        for i, (_, gb) in enumerate(gts):
            for j, (_, pb) in enumerate(preds):
                iou_mat[i, j] = box_iou(gb, pb)

        row_ind, col_ind = linear_sum_assignment(1.0 - iou_mat)
        matched_g, matched_p = set(), set()
        for r, c in zip(row_ind, col_ind):
            if iou_mat[r, c] >= iou_thresh:
                matched_g.add(r)
                matched_p.add(c)
                gid = gts[r][0]
                pid = preds[c][0]
                tp_total += 1
                gt_matched_frames[gid] += 1
                co_occur[(gid, pid)] += 1
                if gid in last_gt_to_pred and last_gt_to_pred[gid] != pid:
                    id_switches += 1
                last_gt_to_pred[gid] = pid

        total_fn += len(gts) - len(matched_g)
        total_fp += len(preds) - len(matched_p)

    mota = 1.0 - (total_fn + total_fp + id_switches) / max(1, total_gt)

    # IDF1 via optimal global bipartite matching between GT IDs and Pred IDs
    gids = sorted(gt_counts.keys())
    pids = sorted(pred_counts.keys())
    idtp = 0
    if gids and pids:
        mat = np.zeros((len(gids), len(pids)), dtype=np.float32)
        for i, g in enumerate(gids):
            for j, p in enumerate(pids):
                mat[i, j] = co_occur[(g, p)]
        ri, ci = linear_sum_assignment(-mat)
        idtp = int(sum(mat[r, c] for r, c in zip(ri, ci)))

    idf1 = (2.0 * idtp) / max(1, sum(gt_counts.values()) + sum(pred_counts.values()))
    det_a = tp_total / max(1, tp_total + total_fp + total_fn)
    ass_a = idtp / max(1, tp_total) if tp_total > 0 else 0.0
    hota = math.sqrt(max(0.0, det_a * ass_a))
    continuity = float(np.mean([gt_matched_frames[g] / max(1, gt_id_frames[g]) for g in gt_id_frames])) if gt_id_frames else 0.0

    return {
        "MOTA": round(float(mota), 4),
        "IDF1": round(float(idf1), 4),
        "HOTA": round(float(hota), 4),
        "IDSW": int(id_switches),
        "FP": int(total_fp),
        "FN": int(total_fn),
        "continuity": round(continuity, 4),
    }


def load_real_crops() -> tuple[np.ndarray, np.ndarray]:
    """Extract one real person crop (COCO) and one real forklift crop (hf_forklift_detection)."""
    coco_dir = DATA_ROOT / "datasets" / "processed" / "detection" / "coco_val2017_person"
    fork_dir = DATA_ROOT / "datasets" / "processed" / "detection" / "hf_forklift_detection"

    person_crop = None
    for lbl in sorted((coco_dir / "labels").glob("*.txt")):
        lines = lbl.read_text().splitlines()
        if not lines:
            continue
        img = cv2.imread(str(coco_dir / "images" / f"{lbl.stem}.jpg"))
        if img is None:
            continue
        h, w = img.shape[:2]
        for l in lines:
            _, xc, yc, bw, bh = map(float, l.split())
            if bw * w >= 55 and bh * h >= 120:
                x1, y1 = max(0, int((xc - bw / 2) * w)), max(0, int((yc - bh / 2) * h))
                x2, y2 = min(w, int((xc + bw / 2) * w)), min(h, int((yc + bh / 2) * h))
                person_crop = cv2.resize(img[y1:y2, x1:x2], (64, 150))
                break
        if person_crop is not None:
            break

    fork_crop = None
    for lbl in sorted((fork_dir / "labels").glob("*.txt")):
        img = cv2.imread(str(fork_dir / "images" / f"{lbl.stem}.jpg"))
        if img is None:
            continue
        h, w = img.shape[:2]
        for l in lbl.read_text().splitlines():
            cid, xc, yc, bw, bh = map(float, l.split())
            if int(cid) == 5 and bw * w >= 80 and bh * h >= 80:
                x1, y1 = max(0, int((xc - bw / 2) * w)), max(0, int((yc - bh / 2) * h))
                x2, y2 = min(w, int((xc + bw / 2) * w)), min(h, int((yc + bh / 2) * h))
                fork_crop = cv2.resize(img[y1:y2, x1:x2], (110, 110))
                break
        if fork_crop is not None:
            break

    return person_crop, fork_crop


def make_scenario(name: str, person_crop: np.ndarray, fork_crop: np.ndarray, n_frames: int = 30) -> tuple[list[np.ndarray], list[list[tuple[int, list[float]]]]]:
    w, h = 640, 480
    frames, gt = [], []
    base_bg = np.full((h, w, 3), 130, dtype=np.uint8)
    # Textured factory floor grid so optical flow GMC (BoT-SORT) has keypoints
    for x in range(0, w, 40):
        cv2.line(base_bg, (x, 0), (x, h), (105, 105, 105), 1)
    for y in range(0, h, 40):
        cv2.line(base_bg, (0, y), (w, y), (105, 105, 105), 1)

    for f in range(n_frames):
        bg = base_bg.copy()
        cam_dx = int(8 * math.sin(f * 0.45)) if name == "camera_movement" else 0
        if cam_dx != 0:
            M = np.float32([[1, 0, cam_dx], [0, 1, 0]])
            bg = cv2.warpAffine(bg, M, (w, h), borderMode=cv2.BORDER_REFLECT)

        f_gts = []
        objects = []  # (gt_id, crop, x, y)
        if name == "single_person":
            objects.append((1, person_crop, 80 + f * 12, 160))
        elif name == "multi_person":
            objects.append((1, person_crop, 60 + f * 10, 140))
            objects.append((2, person_crop, 500 - f * 10, 200))
        elif name == "worker_occlusion":
            if not (12 <= f <= 15):  # 4-frame full occlusion
                objects.append((1, person_crop, 80 + f * 12, 170))
            cv2.rectangle(bg, (230, 130), (310, 350), (60, 70, 90), -1)  # Pillar occluder
        elif name == "moving_vehicles":
            objects.append((1, fork_crop, 60 + f * 11, 220))
            objects.append((2, fork_crop, 480 - f * 9, 120))
            objects.append((3, person_crop, 100 + f * 6, 300))
        elif name == "stationary":
            objects.append((1, person_crop, 200, 180))
            objects.append((2, fork_crop, 380, 200))
        elif name == "crowded":
            for k in range(5):
                objects.append((k + 1, person_crop, 80 + k * 85 + (f % 5) * 4, 150 + (k % 2) * 50))
        elif name == "camera_movement":
            objects.append((1, person_crop, 150 + f * 8 + cam_dx, 170))
            objects.append((2, fork_crop, 350 + cam_dx, 200))
        elif name == "low_light":
            objects.append((1, person_crop, 100 + f * 10, 170))

        for gid, crop, x, y in objects:
            ch, cw = crop.shape[:2]
            x1, y1 = max(0, x), max(0, y)
            x2, y2 = min(w, x + cw), min(h, y + ch)
            if x2 > x1 and y2 > y1:
                bg[y1:y2, x1:x2] = crop[: y2 - y1, : x2 - x1]
                f_gts.append((gid, [float(x1), float(y1), float(x2), float(y2)]))

        if name == "low_light":
            bg = np.clip(bg.astype(np.float32) * 0.28, 0, 255).astype(np.uint8)

        frames.append(bg)
        gt.append(f_gts)
    return frames, gt


def export_cctv_video5(out_mp4: Path, max_frames: int = 120) -> Path:
    pq_path = DATA_ROOT / "datasets" / "raw" / "industrial_safety" / "hf_industrial_static_cameras" / "data" / "video5-00000-of-00001.parquet"
    table = pq.read_table(pq_path, columns=["image"])
    imgs = table["image"].to_pylist()[:max_frames]
    first = cv2.cvtColor(np.array(Image.open(io.BytesIO(imgs[0]["bytes"])).convert("RGB")), cv2.COLOR_RGB2BGR)
    h, w = first.shape[:2]
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(out_mp4), cv2.VideoWriter_fourcc(*"mp4v"), 15.0, (w, h))
    for row in imgs:
        bgr = cv2.cvtColor(np.array(Image.open(io.BytesIO(row["bytes"])).convert("RGB")), cv2.COLOR_RGB2BGR)
        writer.write(bgr)
    writer.release()
    return out_mp4


def eval_on_cctv_video(algo: str, video_path: Path, cfg: dict) -> dict:
    cls = ByteTrackTracker if algo == "bytetrack" else BoTSORTTracker
    tracker = cls(
        weights_path=cfg["detector"]["weights_path"],
        conf=cfg["detector"]["confidence_threshold"],
        device=cfg["detector"]["device"],
        tracker_params=cfg["tracker"].get(algo, {}),
    )
    tm = TrackManager(TrajectoryManager(), lost_grace_frames=30, zones=cfg.get("zones", []))
    ev_gen = TrackingEventGenerator(cooldown_sec=4.0)

    cap = cv2.VideoCapture(str(video_path))
    latencies = []
    unique_ids = set()
    events_count = 0
    frames_n = 0
    out_vis = OUT_DIR / f"cctv_video5_{algo}.mp4"
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    writer = cv2.VideoWriter(str(out_vis), cv2.VideoWriter_fourcc(*"mp4v"), 15.0, (w, h))

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        t0 = time.perf_counter()
        raw = tracker.update(frame)
        st = tm.update("CAM_CCTV_05", raw, frame.shape, timestamp=time.time())
        evs = ev_gen.generate(st)
        latencies.append((time.perf_counter() - t0) * 1000.0)
        events_count += len(evs)
        for tr in st["active_tracks"]:
            unique_ids.add((tr["class_name"], tr["track_id"]))
        writer.write(TrackVisualizer.draw(frame, st, cfg.get("zones", [])))
        frames_n += 1

    cap.release()
    writer.release()
    avg_lat = float(np.mean(latencies))
    gpu_mb = round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1) if torch.cuda.is_available() else 0.0
    return {
        "frames": frames_n,
        "avg_latency_ms": round(avg_lat, 2),
        "avg_fps": round(1000.0 / max(0.1, avg_lat), 2),
        "gpu_peak_mem_mb": gpu_mb,
        "unique_track_ids": len(unique_ids),
        "events_emitted": events_count,
        "MOTA": "N/A (no GT track IDs in IndustrialDetectionStaticCameras)",
        "output_video": str(out_vis),
    }


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cfg = yaml.safe_load((BASE_DIR / "tracking" / "config.yaml").read_text())

    cctv_mp4 = export_cctv_video5(OUT_DIR / "real_cctv_video5.mp4", max_frames=120)
    cctv_results = {
        algo: eval_on_cctv_video(algo, cctv_mp4, cfg) for algo in ("bytetrack", "botsort")
    }

    person_crop, fork_crop = load_real_crops()
    scenarios = [
        "single_person",
        "multi_person",
        "worker_occlusion",
        "moving_vehicles",
        "stationary",
        "crowded",
        "camera_movement",
        "low_light",
    ]

    scenario_results = {}
    for algo in ("bytetrack", "botsort"):
        cls = ByteTrackTracker if algo == "bytetrack" else BoTSORTTracker
        scenario_results[algo] = {}
        for sc in scenarios:
            frames, gt = make_scenario(sc, person_crop, fork_crop, n_frames=30)
            tracker = cls(
                weights_path=cfg["detector"]["weights_path"],
                conf=0.25,
                device=cfg["detector"]["device"],
                tracker_params=cfg["tracker"].get(algo, {}),
            )
            preds = []
            latencies = []
            for frame in frames:
                t0 = time.perf_counter()
                raw = tracker.update(frame)
                latencies.append((time.perf_counter() - t0) * 1000.0)
                preds.append([(r["track_id"], r["bbox"]) for r in raw if r["class_name"] in ("person", "forklift")])
            metrics = compute_mot_metrics(gt, preds, iou_thresh=0.4)
            metrics["avg_fps"] = round(1000.0 / max(0.1, float(np.mean(latencies))), 2)
            scenario_results[algo][sc] = metrics

    summary = {
        "real_cctv_video5_benchmark": cctv_results,
        "controlled_gt_scenario_benchmark": scenario_results,
    }
    REPORT_JSON.write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
