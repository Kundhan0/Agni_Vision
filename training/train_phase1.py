#!/usr/bin/env python3
"""
train_phase1.py
Reproducible Phase 1 GPU training script for the unified 4-class
Agni Map Industrial Object & PPE Detector (person, forklift, hardhat, no_hardhat).
Uses validation split exclusively for model selection/early stopping; never touches test split.
"""

import argparse
import json
import logging
import platform
import shutil
import sys
from pathlib import Path
import torch
import ultralytics
import yaml
from ultralytics import YOLO

BASE_DIR = Path(__file__).resolve().parent.parent
TRAIN_CFG_PATH = BASE_DIR / "configs" / "phase1_train_config.yaml"
DATASET_YAML = BASE_DIR / "configs" / "phase1_dataset.yaml"
WEIGHTS_DIR = BASE_DIR / "weights"
REPORTS_DIR = BASE_DIR / "reports"
LOG_PATH = BASE_DIR / "logs" / "train_phase1.log"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.FileHandler(LOG_PATH), logging.StreamHandler()],
)
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch", type=int, default=None)
    parser.add_argument("--imgsz", type=int, default=None)
    args = parser.parse_args()

    with open(TRAIN_CFG_PATH, "r") as f:
        cfg = yaml.safe_load(f)

    tcfg = cfg["training"]
    mcfg = cfg["model"]
    epochs = args.epochs or tcfg["epochs"]
    batch = args.batch or tcfg["batch"]
    imgsz = args.imgsz or tcfg["imgsz"]
    device = "0" if torch.cuda.is_available() else "cpu"

    if not DATASET_YAML.exists():
        raise FileNotFoundError(f"Run training/prepare_phase1_dataset.py first: missing {DATASET_YAML}")

    WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    env_meta = {
        "python_version": sys.version.split()[0],
        "platform": platform.platform(),
        "pytorch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "cuda_available": torch.cuda.is_available(),
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "ultralytics_version": ultralytics.__version__,
        "model_architecture": mcfg["architecture"],
        "pretrained_weights": mcfg["pretrained_weights"],
        "imgsz": imgsz,
        "batch": batch,
        "epochs": epochs,
        "patience": tcfg["patience"],
        "optimizer": tcfg["optimizer"],
        "lr0": tcfg["lr0"],
        "lrf": tcfg["lrf"],
        "seed": tcfg["seed"],
        "workers": tcfg["workers"],
        "amp": tcfg["amp"],
        "deterministic": tcfg["deterministic"],
    }
    logger.info("Environment & Training Config: %s", json.dumps(env_meta, indent=2))

    model = YOLO(mcfg["pretrained_weights"])
    model.train(
        data=str(DATASET_YAML),
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        patience=tcfg["patience"],
        optimizer=tcfg["optimizer"],
        lr0=tcfg["lr0"],
        lrf=tcfg["lrf"],
        seed=tcfg["seed"],
        workers=tcfg["workers"],
        amp=tcfg["amp"],
        deterministic=tcfg["deterministic"],
        device=device,
        project=str(BASE_DIR / "runs"),
        name="phase1_train",
        exist_ok=True,
        verbose=True,
    )

    best_pt = BASE_DIR / "runs" / "phase1_train" / "weights" / "best.pt"
    last_pt = BASE_DIR / "runs" / "phase1_train" / "weights" / "last.pt"
    if best_pt.exists():
        shutil.copy2(best_pt, WEIGHTS_DIR / "phase1_best.pt")
    if last_pt.exists():
        shutil.copy2(last_pt, WEIGHTS_DIR / "phase1_last.pt")

    # Record validation metrics of best checkpoint
    best_model = YOLO(str(WEIGHTS_DIR / "phase1_best.pt"))
    val_metrics = best_model.val(
        data=str(DATASET_YAML),
        split="val",
        imgsz=imgsz,
        batch=batch,
        device=device,
        project=str(BASE_DIR / "runs"),
        name="phase1_val_eval",
        exist_ok=True,
    )

    meta_out = {
        "environment_and_config": env_meta,
        "weights_path": str(WEIGHTS_DIR / "phase1_best.pt"),
        "validation_metrics": {
            "mAP50": float(val_metrics.box.map50),
            "mAP50_95": float(val_metrics.box.map),
            "precision": float(val_metrics.box.mp),
            "recall": float(val_metrics.box.mr),
        },
    }
    (REPORTS_DIR / "phase1_train_metadata.json").write_text(json.dumps(meta_out, indent=2))
    logger.info("Phase 1 training complete. Validation metrics: %s", meta_out["validation_metrics"])


if __name__ == "__main__":
    main()
