# Agni Map Vision AI — Phase 1 Evaluation Report (Untouched Test Set)

**Model:** `weights/phase1_best.pt` (`yolo11s`, fine-tuned)  
**Test Split:** 1,329 deduplicated images (isolated from train/val with 0 leakage)

## 1. Overall Test Set Metrics
- **mAP@50:** `0.8173`
- **mAP@50-95:** `0.5144`
- **Precision:** `0.8259`
- **Recall:** `0.7493`
- **Confusion Matrix & Curves:** `runs/phase1_test_eval/` (`confusion_matrix.svg`, `confusion_matrix_normalized.svg`, `BoxPR_curve.svg`, `BoxF1_curve.svg`)

## 2. Per-Class Test Performance

| Class | Precision | Recall | F1 | mAP@50 | mAP@50-95 | TP (`conf=0.25`) | FP (`conf=0.25`) | FN (`conf=0.25`) |
|---|---|---|---|---|---|---|---|---|
| `person` | 0.7685 | 0.5184 | 0.6191 | 0.6281 | 0.3875 | 955 | 340 | 756 |
| `forklift` | 0.7804 | 0.8000 | 0.7901 | 0.8610 | 0.5959 | 62 | 9 | 13 |
| `hardhat` | 0.8996 | 0.8675 | 0.8833 | 0.9134 | 0.5229 | 1,787 | 244 | 236 |
| `no_hardhat` | 0.8553 | 0.8113 | 0.8327 | 0.8668 | 0.5513 | 461 | 98 | 100 |

## 3. Per-Source Generalization Breakdown (Test Split)

| Dataset Source | Test Images | Precision | Recall | mAP@50 | mAP@50-95 | Notes |
|---|---|---|---|---|---|---|
| `hf_hard_hat_detection` | 832 | 0.8813 | 0.8413 | 0.8920 | 0.5394 | High PPE accuracy; source lacks `person` boxes. |
| `hf_forklift_detection` | 63 | 0.8356 | 0.7041 | 0.8076 | 0.5280 | Strong forklift detection. |
| `coco_val2017_person` | 405 | 0.7333 | 0.5518 | 0.6315 | 0.3890 | Suppressed `person` recall due to missing `person` labels in PPE source. |
| `hf_construction_safety` | 29 | 0.9032 | 0.3983 | 0.4836 | 0.2526 | Small test sample (29 imgs); low recall in dense worksite scenes. |

## 4. Visual Predictions
Representative correct (`correct_0..5_*`) and error (`error_0..5_*`, showing false negatives in red) predictions are saved in `reports/phase1_predictions/`.
