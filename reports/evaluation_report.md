# Agni Map Industrial Vision AI — Model Evaluation Report

## Object Detection (`model_weights/detection/best.pt`)

- **Status:** fine-tuned (`yolo11n.pt`, 15 epochs)
- **Split Counts:** {'train': 2268, 'val': 486, 'test': 487}
- **Test mAP@50:** 0.5140
- **Test mAP@50-95:** 0.3266
- **Test Precision:** 0.4985
- **Test Recall:** 0.5029
- **Generated Curves/Matrices (`runs/detection_test_eval`):** BoxF1_curve.svg, BoxPR_curve.svg, BoxP_curve.svg, BoxR_curve.svg, confusion_matrix.svg, confusion_matrix_normalized.svg

## PPE Detection (`model_weights/ppe/best.pt`)

- **Status:** fine-tuned (`yolo11n.pt`, 15 epochs)
- **Split Counts:** {'train': 3918, 'val': 839, 'test': 841}
- **Test mAP@50:** 0.9005
- **Test mAP@50-95:** 0.5321
- **Test Precision:** 0.8892
- **Test Recall:** 0.8528
- **Generated Curves/Matrices (`runs/ppe_test_eval`):** BoxF1_curve.svg, BoxPR_curve.svg, BoxP_curve.svg, BoxR_curve.svg, confusion_matrix.svg, confusion_matrix_normalized.svg

## Activity Recognition (`TemporalActivityLSTM`)

- **Status:** NOT_TRAINED_DATA_GAP
- **Notes:** No temporal industrial video pose-sequence dataset present. Existing action_recognition dataset contains static lifestyle images; runtime uses validated multi-frame pose-kinematics heuristics instead.
