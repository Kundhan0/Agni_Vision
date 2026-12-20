#!/usr/bin/env python3
"""
train_detection.py
Trains the Agni Map Industrial Object Detection model (YOLO11) using the
prepared, deduplicated splits in ../agni-vision-data/datasets/processed/detection/.
"""

import argparse
import json
import logging
import shutil
from pathlib import Path
import torch
import yaml
from ultralytics import YOLO

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_ROOT = (BASE_DIR.parent / "agni-vision-data").resolve()
WEIGHTS_OUT = BASE_DIR / "model_weights" / "detection"
REPORTS_DIR = BASE_DIR / "reports"
LOG_PATH = BASE_DIR / "logs" / "train_detection.log"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.FileHandler(LOG_PATH), logging.StreamHandler()],
)
logger = logging.getLogger(__name__)


def verify_no_leakage(task_dir: Path) -> dict:
    splits = {}
    for s in ("train", "val", "test"):
        p = task_dir / f"{s}.txt"
        if not p.exists():
            raise FileNotFoundError(f"Missing split file: {p}")
        splits[s] = {line.strip() for line in p.read_text().splitlines() if line.strip()}

    leaks = {
        "train_val": len(splits["train"] & splits["val"]),
        "train_test": len(splits["train"] & splits["test"]),
        "val_test": len(splits["val"] & splits["test"]),
    }
    if any(leaks.values()):
        raise RuntimeError(f"Split leakage detected: {leaks}")
    return {k: len(v) for k, v in splits.items()}


def build_yolo_yaml(task_dir: Path, out_yaml: Path):
    with open(BASE_DIR / "config" / "detection_config.yaml", "r") as f:
        det_cfg = yaml.safe_load(f)
    names = {int(k): v for k, v in det_cfg["detection"]["classes"].items()}

    # Write absolute paths in temporary split manifests so Ultralytics resolves images cleanly
    for s in ("train", "val", "test"):
        src = task_dir / f"{s}.txt"
        abs_dst = out_yaml.parent / f"detection_{s}_abs.txt"
        lines = [str((DATA_ROOT / l.strip()).resolve()) for l in src.read_text().splitlines() if l.strip()]
        abs_dst.write_text("\n".join(lines) + "\n")

    cfg = {
        "path": str(DATA_ROOT),
        "train": str(out_yaml.parent / "detection_train_abs.txt"),
        "val": str(out_yaml.parent / "detection_val_abs.txt"),
        "test": str(out_yaml.parent / "detection_test_abs.txt"),
        "names": names,
    }
    with open(out_yaml, "w") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="yolo11n.pt", help="Base YOLO weights")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--device", default="0" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    task_dir = DATA_ROOT / "datasets" / "processed" / "detection"
    counts = verify_no_leakage(task_dir)
    logger.info("Detection split counts (0 leakage): %s", counts)

    WEIGHTS_OUT.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    run_dir = BASE_DIR / "runs" / "detection"
    run_dir.mkdir(parents=True, exist_ok=True)

    data_yaml = run_dir / "detection_data.yaml"
    build_yolo_yaml(task_dir, data_yaml)

    model = YOLO(args.model)
    logger.info("Starting detection training on device=%s epochs=%d batch=%d", args.device, args.epochs, args.batch)
    results = model.train(
        data=str(data_yaml),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        workers=args.workers,
        patience=args.patience,
        device=args.device,
        project=str(BASE_DIR / "runs"),
        name="detection_train",
        exist_ok=True,
        verbose=True,
    )

    best_pt = BASE_DIR / "runs" / "detection_train" / "weights" / "best.pt"
    if best_pt.exists():
        shutil.copy2(best_pt, WEIGHTS_OUT / "best.pt")
        logger.info("Saved best detection weights to %s", WEIGHTS_OUT / "best.pt")

    # Evaluate on untouched test set
    best_model = YOLO(str(WEIGHTS_OUT / "best.pt"))
    test_metrics = best_model.val(
        data=str(data_yaml),
        split="test",
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        project=str(BASE_DIR / "runs"),
        name="detection_test_eval",
        exist_ok=True,
    )

    summary = {
        "model_base": args.model,
        "status": "fine-tuned",
        "epochs": args.epochs,
        "split_counts": counts,
        "test_metrics": {
            "mAP50": float(test_metrics.box.map50),
            "mAP50_95": float(test_metrics.box.map),
            "precision": float(test_metrics.box.mp),
            "recall": float(test_metrics.box.mr),
        },
    }
    with open(REPORTS_DIR / "detection_metrics.json", "w") as f:
        json.dump(summary, f, indent=2)
    logger.info("Detection evaluation complete: %s", summary["test_metrics"])


if __name__ == "__main__":
    main()
