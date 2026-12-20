#!/usr/bin/env python3
"""
evaluate_phase2.py
Evaluates weights/phase2_best.pt on the untouched Phase 2 test split,
computes per-class & per-source metrics (including static factory CCTV video5),
compares overlapping classes against Phase 1 baseline, and saves visual examples.
"""

import json
import logging
from collections import Counter
from pathlib import Path
import cv2
import torch
import yaml
from ultralytics import YOLO

BASE_DIR = Path(__file__).resolve().parent.parent
DATASET_YAML = BASE_DIR / "configs" / "phase2_dataset.yaml"
MAPPING_CFG = BASE_DIR / "configs" / "phase2_class_mapping.yaml"
WEIGHTS_PATH = BASE_DIR / "weights" / "phase2_best.pt"
PHASE1_EVAL_JSON = BASE_DIR / "reports" / "phase1_evaluation_metrics.json"
REPORTS_DIR = BASE_DIR / "reports"
VIS_DIR = REPORTS_DIR / "phase2_predictions"
TEST_DIR = BASE_DIR / "runs" / "phase2_dataset" / "test"

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def box_iou(b1, b2) -> float:
    x1, y1 = max(b1[0], b2[0]), max(b1[1], b2[1])
    x2, y2 = min(b1[2], b2[2]), min(b1[3], b2[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    a1 = max(0.0, b1[2] - b1[0]) * max(0.0, b1[3] - b1[1])
    a2 = max(0.0, b2[2] - b2[0]) * max(0.0, b2[3] - b2[1])
    return inter / max(1e-6, a1 + a2 - inter)


def audit_fp_fn_source_aware(model: YOLO, names: dict, source_map: dict, conf: float = 0.25, iou_thresh: float = 0.5):
    """
    Evaluates FP/FN against GT boxes ONLY for classes annotated by each image's source,
    and saves representative correct and incorrect prediction visuals.
    """
    VIS_DIR.mkdir(parents=True, exist_ok=True)
    tp_counts = Counter()
    fp_counts = Counter()
    fn_counts = Counter()
    correct_saved, incorrect_saved = 0, 0

    for img_path in sorted((TEST_DIR / "images").glob("*")):
        src = img_path.stem.split("__")[0]
        allowed_cids = set(source_map.get(src, list(names.keys())))
        lbl_path = TEST_DIR / "labels" / f"{img_path.stem}.txt"
        img = cv2.imread(str(img_path))
        if img is None or not lbl_path.exists():
            continue
        h, w = img.shape[:2]

        gt_boxes = []
        for line in lbl_path.read_text().splitlines():
            p = line.strip().split()
            if len(p) != 5:
                continue
            cid = int(p[0])
            xc, yc, bw, bh = map(float, p[1:])
            gt_boxes.append((cid, [(xc - bw / 2) * w, (yc - bh / 2) * h, (xc + bw / 2) * w, (yc + bh / 2) * h]))

        res = model.predict(img, conf=conf, verbose=False)[0]
        preds = []
        if res.boxes is not None:
            for i in range(len(res.boxes)):
                pcid = int(res.boxes.cls[i].item())
                if pcid not in allowed_cids:
                    continue
                preds.append((pcid, float(res.boxes.conf[i].item()), res.boxes.xyxy[i].cpu().tolist()))

        matched_gt = set()
        img_tp, img_fp = 0, 0
        for pcid, _, pbox in preds:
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
        for gi, (gcid, _) in enumerate(gt_boxes):
            if gi not in matched_gt:
                fn_counts[names[gcid]] += 1
                img_fn += 1

        if img_fp == 0 and img_fn == 0 and img_tp > 0 and correct_saved < 6:
            cv2.imwrite(str(VIS_DIR / f"correct_{correct_saved}_{img_path.name}"), res.plot())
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
    dcfg = yaml.safe_load(DATASET_YAML.read_text())
    mcfg = yaml.safe_load(MAPPING_CFG.read_text())
    names = {int(k): v for k, v in dcfg["names"].items()}
    source_map = mcfg["source_annotated_classes"]
    device = "0" if torch.cuda.is_available() else "cpu"

    model = YOLO(str(WEIGHTS_PATH))
    logger.info("Evaluating Phase 2 model on untouched test split...")
    test_res = model.val(
        data=str(DATASET_YAML),
        split="test",
        imgsz=640,
        batch=16,
        device=device,
        project=str(BASE_DIR / "runs"),
        name="phase2_test_eval",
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

    per_source = {}
    src_dir = BASE_DIR / "runs" / "phase2_dataset" / "test_by_source"
    for src_txt in sorted(src_dir.glob("*.txt")):
        src_name = src_txt.stem
        allowed = source_map.get(src_name)
        sub_yaml = BASE_DIR / "runs" / "phase2_dataset" / f"eval_{src_name}.yaml"
        with open(sub_yaml, "w") as f:
            yaml.safe_dump({
                "path": str((BASE_DIR / "runs" / "phase2_dataset").resolve()),
                "train": "train/images",
                "val": str(src_txt.resolve()),
                "test": str(src_txt.resolve()),
                "names": names,
            }, f, sort_keys=False)
        sres = model.val(
            data=str(sub_yaml),
            split="test",
            imgsz=640,
            batch=16,
            device=device,
            classes=allowed,
            project=str(BASE_DIR / "runs"),
            name=f"phase2_test_{src_name}",
            exist_ok=True,
            plots=False,
        )
        per_source[src_name] = {
            "annotated_classes": [names[c] for c in (allowed or [])],
            "mAP50": round(float(sres.box.map50), 4),
            "mAP50_95": round(float(sres.box.map), 4),
            "precision": round(float(sres.box.mp), 4),
            "recall": round(float(sres.box.mr), 4),
        }

    fp_fn_stats = audit_fp_fn_source_aware(model, names, source_map, conf=0.25, iou_thresh=0.5)

    p1_comp = {}
    if PHASE1_EVAL_JSON.exists():
        p1 = json.loads(PHASE1_EVAL_JSON.read_text())["per_class_metrics"]
        for cls in ("person", "forklift", "hardhat", "no_hardhat"):
            if cls in p1 and cls in per_class:
                p1_comp[cls] = {
                    "phase1_mAP50": p1[cls]["mAP50"],
                    "phase2_mAP50": per_class[cls]["mAP50"],
                    "delta_mAP50": round(per_class[cls]["mAP50"] - p1[cls]["mAP50"], 4),
                    "phase1_recall": p1[cls]["recall"],
                    "phase2_recall": per_class[cls]["recall"],
                    "delta_recall": round(per_class[cls]["recall"] - p1[cls]["recall"], 4),
                }

    out = {
        "overall_test_metrics": {
            "mAP50": round(float(test_res.box.map50), 4),
            "mAP50_95": round(float(test_res.box.map), 4),
            "precision": round(float(test_res.box.mp), 4),
            "recall": round(float(test_res.box.mr), 4),
        },
        "per_class_metrics": per_class,
        "per_source_test_metrics": per_source,
        "phase2_vs_phase1_comparison": p1_comp,
        "source_aware_fp_fn_audit": fp_fn_stats,
    }
    (REPORTS_DIR / "phase2_evaluation_metrics.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
