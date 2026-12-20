#!/usr/bin/env python3
"""
evaluate_phase1.py
Evaluates the final selected Phase 1 model (weights/phase1_best.pt) on the
untouched test set, including:
- Overall & per-class Precision, Recall, mAP50, mAP50-95, F1
- Confusion matrix
- False positive & false negative counts per class
- Per-source breakdown (coco_val2017_person, hf_forklift_detection, hf_construction_safety, hf_hard_hat_detection)
- Visual saving of representative correct & incorrect predictions
"""

import json
import logging
from collections import Counter
from pathlib import Path
import cv2
import numpy as np
import torch
import yaml
from ultralytics import YOLO

BASE_DIR = Path(__file__).resolve().parent.parent
DATASET_YAML = BASE_DIR / "configs" / "phase1_dataset.yaml"
TRAIN_CFG_PATH = BASE_DIR / "configs" / "phase1_train_config.yaml"
WEIGHTS_PATH = BASE_DIR / "weights" / "phase1_best.pt"
REPORTS_DIR = BASE_DIR / "reports"
VIS_DIR = REPORTS_DIR / "phase1_predictions"
TEST_DIR = BASE_DIR / "runs" / "phase1_dataset" / "test"

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def box_iou(b1, b2) -> float:
    x1 = max(b1[0], b2[0])
    y1 = max(b1[1], b2[1])
    x2 = min(b1[2], b2[2])
    y2 = min(b1[3], b2[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    a1 = max(0.0, b1[2] - b1[0]) * max(0.0, b1[3] - b1[1])
    a2 = max(0.0, b2[2] - b2[0]) * max(0.0, b2[3] - b2[1])
    return inter / max(1e-6, a1 + a2 - inter)


def audit_fp_fn_and_save_examples(model: YOLO, names: dict, conf: float = 0.25, iou_thresh: float = 0.5):
    VIS_DIR.mkdir(parents=True, exist_ok=True)
    tp_counts = Counter()
    fp_counts = Counter()
    fn_counts = Counter()
    correct_saved = 0
    incorrect_saved = 0

    test_imgs = sorted((TEST_DIR / "images").glob("*"))
    for img_path in test_imgs:
        lbl_path = TEST_DIR / "labels" / f"{img_path.stem}.txt"
        img = cv2.imread(str(img_path))
        if img is None or not lbl_path.exists():
            continue
        h, w = img.shape[:2]

        gt_boxes = []
        for line in lbl_path.read_text().splitlines():
            parts = line.strip().split()
            if len(parts) != 5:
                continue
            cid = int(parts[0])
            xc, yc, bw, bh = map(float, parts[1:])
            gt_boxes.append((
                cid,
                [(xc - bw / 2) * w, (yc - bh / 2) * h, (xc + bw / 2) * w, (yc + bh / 2) * h],
            ))

        res = model.predict(img, conf=conf, verbose=False)[0]
        preds = []
        if res.boxes is not None:
            for i in range(len(res.boxes)):
                preds.append((
                    int(res.boxes.cls[i].item()),
                    float(res.boxes.conf[i].item()),
                    res.boxes.xyxy[i].cpu().tolist(),
                ))

        matched_gt = set()
        img_fp = 0
        img_tp = 0
        for pcid, pconf, pbox in preds:
            best_iou, best_idx = 0.0, -1
            for gi, (gcid, gbox) in enumerate(gt_boxes):
                if gi in matched_gt or gcid != pcid:
                    continue
                iou = box_iou(pbox, gbox)
                if iou > best_iou:
                    best_iou, best_idx = iou, gi
            if best_iou >= iou_thresh and best_idx >= 0:
                matched_gt.add(best_idx)
                tp_counts[names[pcid]] += 1
                img_tp += 1
            else:
                fp_counts[names[pcid]] += 1
                img_fp += 1

        img_fn = 0
        for gi, (gcid, gbox) in enumerate(gt_boxes):
            if gi not in matched_gt:
                fn_counts[names[gcid]] += 1
                img_fn += 1

        # Save up to 6 representative correct and 6 incorrect prediction visualizations
        if img_fp == 0 and img_fn == 0 and img_tp > 0 and correct_saved < 6:
            canvas = res.plot()
            cv2.imwrite(str(VIS_DIR / f"correct_{correct_saved}_{img_path.name}"), canvas)
            correct_saved += 1
        elif (img_fp > 0 or img_fn > 0) and incorrect_saved < 6:
            canvas = res.plot()
            for gi, (gcid, gbox) in enumerate(gt_boxes):
                if gi not in matched_gt:
                    x1, y1, x2, y2 = map(int, gbox)
                    cv2.rectangle(canvas, (x1, y1), (x2, y2), (0, 0, 255), 2)
                    cv2.putText(canvas, f"FN:{names[gcid]}", (x1, max(15, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)
            cv2.imwrite(str(VIS_DIR / f"error_{incorrect_saved}_{img_path.name}"), canvas)
            incorrect_saved += 1

    return {
        "tp_per_class": dict(tp_counts),
        "fp_per_class": dict(fp_counts),
        "fn_per_class": dict(fn_counts),
        "saved_correct_examples": correct_saved,
        "saved_incorrect_examples": incorrect_saved,
    }


def main():
    with open(TRAIN_CFG_PATH, "r") as f:
        tcfg = yaml.safe_load(f)
    with open(DATASET_YAML, "r") as f:
        dcfg = yaml.safe_load(f)

    names = {int(k): v for k, v in dcfg["names"].items()}
    device = "0" if torch.cuda.is_available() else "cpu"
    imgsz = tcfg["training"]["imgsz"]

    model = YOLO(str(WEIGHTS_PATH))
    logger.info("Evaluating Phase 1 model on untouched test split...")
    test_res = model.val(
        data=str(DATASET_YAML),
        split="test",
        imgsz=imgsz,
        batch=16,
        device=device,
        project=str(BASE_DIR / "runs"),
        name="phase1_test_eval",
        exist_ok=True,
    )

    per_class = {}
    for idx, cid in enumerate(test_res.box.ap_class_index):
        cname = names[int(cid)]
        p, r, ap50, ap = test_res.box.class_result(idx)
        f1 = (2 * p * r / (p + r)) if (p + r) > 0 else 0.0
        per_class[cname] = {
            "precision": round(float(p), 4),
            "recall": round(float(r), 4),
            "f1": round(float(f1), 4),
            "mAP50": round(float(ap50), 4),
            "mAP50_95": round(float(ap), 4),
        }

    # Per-source evaluation on untouched test subsets
    per_source = {}
    src_dir = BASE_DIR / "runs" / "phase1_dataset" / "test_by_source"
    for src_txt in sorted(src_dir.glob("*.txt")):
        src_name = src_txt.stem
        sub_yaml = BASE_DIR / "runs" / "phase1_dataset" / f"eval_{src_name}.yaml"
        with open(sub_yaml, "w") as f:
            yaml.safe_dump({
                "path": str((BASE_DIR / "runs" / "phase1_dataset").resolve()),
                "train": "train/images",
                "val": str(src_txt.resolve()),
                "test": str(src_txt.resolve()),
                "names": names,
            }, f, sort_keys=False)
        sres = model.val(
            data=str(sub_yaml),
            split="test",
            imgsz=imgsz,
            batch=16,
            device=device,
            project=str(BASE_DIR / "runs"),
            name=f"phase1_test_{src_name}",
            exist_ok=True,
            plots=False,
        )
        per_source[src_name] = {
            "mAP50": round(float(sres.box.map50), 4),
            "mAP50_95": round(float(sres.box.map), 4),
            "precision": round(float(sres.box.mp), 4),
            "recall": round(float(sres.box.mr), 4),
        }

    fp_fn_stats = audit_fp_fn_and_save_examples(model, names, conf=0.25, iou_thresh=0.5)

    overall = {
        "mAP50": round(float(test_res.box.map50), 4),
        "mAP50_95": round(float(test_res.box.map), 4),
        "precision": round(float(test_res.box.mp), 4),
        "recall": round(float(test_res.box.mr), 4),
    }
    full_eval = {
        "overall_test_metrics": overall,
        "per_class_metrics": per_class,
        "per_source_test_metrics": per_source,
        "fp_fn_audit_at_conf_0.25_iou_0.5": fp_fn_stats,
    }
    (REPORTS_DIR / "phase1_evaluation_metrics.json").write_text(json.dumps(full_eval, indent=2))
    print(json.dumps(full_eval, indent=2))


if __name__ == "__main__":
    main()
