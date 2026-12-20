# Agni Map Industrial Vision AI — Training Report

**Hardware Used:** NVIDIA GeForce RTX 5070 Ti Laptop GPU (12 GB VRAM)  
**Framework:** Ultralytics 8.4.249 / PyTorch 2.16.0+cu132  
**External Dataset Root:** `../agni-vision-data/datasets/processed/` (0 train/val/test leakage verified)

## 1. Object Detection (`model_weights/detection/best.pt`)
- **Status:** Fine-tuned from `yolo11n.pt`
- **Epochs / Batch / Imgsz:** 15 epochs, batch 16, `imgsz=640`, early stopping `patience=5`
- **Splits:** 2,268 train / 486 val / 487 test
- **Test Metrics (Untouched Test Split):**
  - mAP@50: `0.5140`
  - mAP@50-95: `0.3266`
  - Precision: `0.4985`
  - Recall: `0.5029`

## 2. PPE Compliance Detection (`model_weights/ppe/best.pt`)
- **Status:** Fine-tuned from `yolo11n.pt`
- **Epochs / Batch / Imgsz:** 15 epochs, batch 16, `imgsz=640`, early stopping `patience=5`
- **Splits:** 3,918 train / 839 val / 841 test
- **Test Metrics (Untouched Test Split):**
  - mAP@50: `0.9005` (`hardhat`: `0.920`, `no_hardhat`: `0.881`)
  - mAP@50-95: `0.5321`
  - Precision: `0.8892`
  - Recall: `0.8528`

## 3. Human Activity Recognition (`TemporalActivityLSTM`)
- **Status:** Experimental / Not Trained (Data Gap)
- **Reason:** The prepared `action_recognition` dataset in `agni-vision-data` contains static lifestyle images rather than temporal industrial video sequences. Runtime uses multi-frame pose-kinematics (`ActivityClassifier`) with temporal smoothing and operator-review flags.
