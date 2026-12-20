# Agni Map Vision AI — Phase 2 Training Report

- **Phase 1 Baseline Preserved:** `weights/phase1_best.pt` untouched.
- **Phase 2 Weights:** `weights/phase2_best.pt` (`weights/phase2_last.pt`)
- **Hardware & Software:** NVIDIA GeForce RTX 5070 Ti Laptop GPU (`11,809 MiB` VRAM), Python `3.14.4`, PyTorch `2.16.0+cu132`, CUDA `13.2`, Ultralytics `8.4.249`
- **Architecture & Hyperparameters:** `yolo11s.pt` (10 classes, 9,416,670 fused params), `imgsz=640`, `batch=16`, `epochs=18`, `patience=6`, `optimizer=auto` (AdamW `lr0=0.000714`), `seed=42`, `amp=True`, `deterministic=True`, `mosaic=0.0`, `mixup=0.0`
- **Source-Masked BCE Loss (`SourceMaskedDetectionLoss`):** Applied per-image class masks from `configs/phase2_class_mapping.yaml` so unannotated classes in partial-label datasets are not penalized as background.
- **Validation Metrics (`val`, 2,303 images, unmasked):** `mAP50=0.5688`, `mAP50-95=0.3894`, `Precision=0.5658`, `Recall=0.5841`.
