#!/usr/bin/env python3
"""
train_phase2.py
Reproducible Phase 2 GPU training script for the expanded 10-class Agni Map
Industrial & PPE Detector.

Key Engineering Feature — Source-Masked Classification Loss:
Because different public datasets annotate different subsets of the 10 classes
(e.g., hf_hard_hat_detection annotates hardhat/no_hardhat but NOT person, while
coco_val2017_person annotates person but NOT hardhat), naive BCE loss treats
unannotated objects as background. We subclass v8DetectionLoss and DetectionTrainer
to mask BCE classification loss per image to ONLY the classes annotated by that
image's source dataset (with mosaic=0.0 so every image has a single source).
"""

import argparse
import json
import logging
import platform
import shutil
import sys
from pathlib import Path
from typing import Any
import torch
import ultralytics
import yaml
from ultralytics.models.yolo.detect import DetectionTrainer
from ultralytics.utils.loss import E2ELoss, v8DetectionLoss
from ultralytics.utils.tal import make_anchors

BASE_DIR = Path(__file__).resolve().parent.parent
TRAIN_CFG_PATH = BASE_DIR / "configs" / "phase2_train_config.yaml"
MAPPING_CFG_PATH = BASE_DIR / "configs" / "phase2_class_mapping.yaml"
DATASET_YAML = BASE_DIR / "configs" / "phase2_dataset.yaml"
WEIGHTS_DIR = BASE_DIR / "weights"
REPORTS_DIR = BASE_DIR / "reports"
LOG_PATH = BASE_DIR / "logs" / "train_phase2.log"
LOG_PATH.parent.mkdir(parents=True, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.FileHandler(LOG_PATH), logging.StreamHandler()],
)
logger = logging.getLogger(__name__)


def build_source_mask_tensor(im_files: tuple[str, ...] | list[str], source_map: dict[str, list[int]], nc: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    mask = torch.ones((len(im_files), 1, nc), device=device, dtype=dtype)
    for idx, im_f in enumerate(im_files):
        src = Path(im_f).stem.split("__")[0]
        allowed = source_map.get(src)
        if allowed is not None:
            mask[idx, 0, :] = 0.0
            mask[idx, 0, allowed] = 1.0
    return mask


class SourceMaskedDetectionLoss(v8DetectionLoss):
    def __init__(self, model, source_map: dict[str, list[int]]):
        super().__init__(model)
        self.source_map = source_map

    def get_assigned_targets_and_loss(
        self, preds: dict[str, torch.Tensor], batch: dict[str, Any], **assign_kwargs
    ) -> tuple:
        loss = torch.zeros(3, device=self.device)
        pred_distri, pred_scores = (
            preds["boxes"].permute(0, 2, 1).contiguous(),
            preds["scores"].permute(0, 2, 1).contiguous(),
        )
        anchor_points, stride_tensor = make_anchors(preds["feats"], self.stride, 0.5)

        dtype = pred_scores.dtype
        batch_size = pred_scores.shape[0]
        imgsz = torch.tensor(preds["feats"][0].shape[2:], device=self.device, dtype=dtype) * self.stride[0]

        targets = torch.cat((batch["batch_idx"].view(-1, 1), batch["cls"].view(-1, 1), batch["bboxes"]), 1)
        targets = self.preprocess(targets.to(self.device), batch_size, scale_tensor=imgsz[[1, 0, 1, 0]])
        gt_labels, gt_bboxes = targets.split((1, 4), 2)
        mask_gt = gt_bboxes.sum(2, keepdim=True).gt_(0.0)

        pred_bboxes = self.bbox_decode(anchor_points, pred_distri)

        _, target_bboxes, target_scores, fg_mask, target_gt_idx = self.assigner(
            pred_scores.detach().sigmoid(),
            (pred_bboxes.detach() * stride_tensor).type(gt_bboxes.dtype),
            anchor_points * stride_tensor,
            gt_labels,
            gt_bboxes,
            mask_gt,
            **assign_kwargs,
        )

        target_scores_sum = target_scores.sum().clamp_(min=1)

        bce_loss = self.bce(pred_scores, target_scores.to(dtype))
        if self.class_weights is not None:
            bce_loss *= self.class_weights

        # Apply source-aware class mask so unannotated classes are not penalized as background
        if "im_file" in batch:
            cls_mask = build_source_mask_tensor(batch["im_file"], self.source_map, self.nc, self.device, dtype)
            bce_loss = bce_loss * cls_mask

        loss[1] = bce_loss.sum() / target_scores_sum

        loss[0], loss[2] = self.bbox_loss(
            pred_distri,
            pred_bboxes,
            anchor_points,
            target_bboxes / stride_tensor,
            target_scores,
            target_scores_sum,
            fg_mask,
            imgsz,
            stride_tensor,
        )

        loss[0].mul_(self.hyp.box)
        loss[1].mul_(self.hyp.cls)
        loss[2].mul_(self.hyp.dfl)
        return (
            (fg_mask, target_gt_idx, target_bboxes, anchor_points, stride_tensor),
            loss,
            dict(zip(self.loss_names, loss.detach())),
        )


class SourceMaskedDetectionTrainer(DetectionTrainer):
    source_map: dict[str, list[int]] = {}

    def _setup_train(self):
        super()._setup_train()
        self.model.criterion = SourceMaskedDetectionLoss(self.model, self.source_map)
        logger.info("Attached SourceMaskedDetectionLoss with %d source masks", len(self.source_map))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch", type=int, default=None)
    parser.add_argument("--imgsz", type=int, default=None)
    args = parser.parse_args()

    cfg = yaml.safe_load(TRAIN_CFG_PATH.read_text())
    mcfg = yaml.safe_load(MAPPING_CFG_PATH.read_text())
    source_map = mcfg["source_annotated_classes"]

    tcfg = cfg["training"]
    epochs = args.epochs or tcfg["epochs"]
    batch = args.batch or tcfg["batch"]
    imgsz = args.imgsz or tcfg["imgsz"]
    device = "0" if torch.cuda.is_available() else "cpu"

    if not DATASET_YAML.exists():
        raise FileNotFoundError(f"Missing {DATASET_YAML}; run prepare_phase2_dataset.py first.")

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
        "model_architecture": cfg["model"]["architecture"],
        "pretrained_weights": cfg["model"]["pretrained_weights"],
        "imgsz": imgsz,
        "batch": batch,
        "epochs": epochs,
        "patience": tcfg["patience"],
        "optimizer": tcfg["optimizer"],
        "lr0": tcfg["lr0"],
        "lrf": tcfg["lrf"],
        "seed": tcfg["seed"],
        "mosaic": tcfg["mosaic"],
        "mixup": tcfg["mixup"],
        "source_masked_loss": True,
    }
    logger.info("Phase 2 Config: %s", json.dumps(env_meta, indent=2))

    overrides = {
        "model": cfg["model"]["pretrained_weights"],
        "data": str(DATASET_YAML),
        "epochs": epochs,
        "imgsz": imgsz,
        "batch": batch,
        "patience": tcfg["patience"],
        "optimizer": tcfg["optimizer"],
        "lr0": tcfg["lr0"],
        "lrf": tcfg["lrf"],
        "seed": tcfg["seed"],
        "workers": tcfg["workers"],
        "amp": tcfg["amp"],
        "deterministic": tcfg["deterministic"],
        "mosaic": tcfg["mosaic"],
        "mixup": tcfg["mixup"],
        "device": device,
        "project": str(BASE_DIR / "runs"),
        "name": "phase2_train",
        "exist_ok": True,
    }
    SourceMaskedDetectionTrainer.source_map = source_map
    trainer = SourceMaskedDetectionTrainer(overrides=overrides)
    trainer.train()

    best_pt = BASE_DIR / "runs" / "phase2_train" / "weights" / "best.pt"
    last_pt = BASE_DIR / "runs" / "phase2_train" / "weights" / "last.pt"
    if best_pt.exists():
        shutil.copy2(best_pt, WEIGHTS_DIR / "phase2_best.pt")
    if last_pt.exists():
        shutil.copy2(last_pt, WEIGHTS_DIR / "phase2_last.pt")

    from ultralytics import YOLO
    best_model = YOLO(str(WEIGHTS_DIR / "phase2_best.pt"))
    val_metrics = best_model.val(
        data=str(DATASET_YAML),
        split="val",
        imgsz=imgsz,
        batch=batch,
        device=device,
        project=str(BASE_DIR / "runs"),
        name="phase2_val_eval",
        exist_ok=True,
    )

    meta_out = {
        "environment_and_config": env_meta,
        "weights_path": str(WEIGHTS_DIR / "phase2_best.pt"),
        "validation_metrics": {
            "mAP50": float(val_metrics.box.map50),
            "mAP50_95": float(val_metrics.box.map),
            "precision": float(val_metrics.box.mp),
            "recall": float(val_metrics.box.mr),
        },
    }
    (REPORTS_DIR / "phase2_train_metadata.json").write_text(json.dumps(meta_out, indent=2))
    logger.info("Phase 2 training complete. Validation metrics: %s", meta_out["validation_metrics"])


if __name__ == "__main__":
    main()
