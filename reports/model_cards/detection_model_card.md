# Model Card — Agni Map Industrial Object Detector

- **Model Type:** YOLO11n (Fine-tuned)
- **Weights:** `model_weights/detection/best.pt`
- **Dataset:** `agni-vision-data/datasets/processed/detection/` (2,268 train / 486 val / 487 test)
- **Test Performance:** mAP@50 = `0.5140`, mAP@50-95 = `0.3266`, Precision = `0.4985`, Recall = `0.5029`
- **Evaluation Curves:** `runs/detection_test_eval/` (confusion matrix, PR/F1 curves)
- **Limitations:** Strong on `person` and `forklift`; `industrial_vehicle` (1 instance) and `safety_gloves` (18 instances) are severely underrepresented, and `machinery`/`electrical_panel`/`fire_extinguisher` require additional training data.
