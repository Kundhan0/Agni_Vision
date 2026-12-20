# Agni Map Vision AI — Phase 1 Training Report

## 1. Environment & Reproducible Configuration
- **GPU:** NVIDIA GeForce RTX 5070 Ti Laptop GPU (`11,809 MiB` VRAM)
- **Software:** Python `3.14.4`, PyTorch `2.16.0+cu132`, CUDA `13.2`, Ultralytics `8.4.249`
- **Model Architecture & Pretrained Weights:** `yolo11s` (`yolo11s.pt`, 9,414,348 parameters, 21.4 GFLOPs)
- **Config Files:**
  - `configs/phase1_class_mapping.yaml`
  - `configs/phase1_train_config.yaml`
  - `configs/phase1_dataset.yaml`
- **Training Hyperparameters:** `imgsz=640`, `batch=16`, `epochs=20`, `patience=6`, `optimizer=auto`, `lr0=0.01`, `lrf=0.01`, `seed=42`, `amp=True`, `deterministic=True`

## 2. Dataset Audit & Deduplication Summary (`training/prepare_phase1_dataset.py`)
Original datasets in `/home/kundhan/Documents/data_VisionAi/agni-vision-data` were preserved untouched.
- **Target Classes (4):** `0: person`, `1: forklift`, `2: hardhat`, `3: no_hardhat`
- **Cross-Dataset Deduplication:** **387** perceptual-hash (`pHash`) duplicates were detected and removed across the merged `detection` + `ppe` corpus before splitting.
- **Unsupported Annotations Dropped:** `18` `safety_gloves` boxes and `1` `industrial_vehicle` box excluded.
- **Corrupt / Empty Samples:** `0` corrupt images, `0` empty labels after filtering.
- **Clean Dataset Totals:** **8,839** images (**6,186** train / **1,324** val / **1,329** test) with **0** cross-split pHash leakage.
- **Kept Bounding Boxes:** `person` (11,488), `forklift` (458), `hardhat` (13,174), `no_hardhat` (3,455).

## 3. Validation Metrics (Best Checkpoint: `weights/phase1_best.pt`)
- **Validation mAP@50:** `0.8617`
- **Validation mAP@50-95:** `0.5519`
- **Validation Precision:** `0.8320`
- **Validation Recall:** `0.8146`

## 4. Reproducible Commands
```bash
.venv/bin/python training/prepare_phase1_dataset.py
.venv/bin/python training/train_phase1.py
.venv/bin/python evaluation/evaluate_phase1.py
.venv/bin/python inference/predict_phase1.py --source <image_or_dir_or_video> --conf 0.35
```
