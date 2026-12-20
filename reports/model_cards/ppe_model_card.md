# Model Card — Agni Map PPE Compliance Detector

- **Model Type:** YOLO11n (Fine-tuned)
- **Weights:** `model_weights/ppe/best.pt`
- **Dataset:** `agni-vision-data/datasets/processed/ppe/` (3,918 train / 839 val / 841 test)
- **Test Performance:** mAP@50 = `0.9005`, mAP@50-95 = `0.5321`, Precision = `0.8892`, Recall = `0.8528`
- **Per-Class Test mAP@50:** `hardhat` = `0.920`, `no_hardhat` = `0.881`
- **Evaluation Curves:** `runs/ppe_test_eval/` (confusion matrix, PR/F1 curves)
- **Limitations:** Covers head PPE (`hardhat` / `no_hardhat`). Safety vests, gloves, and boots require additional annotated datasets before enabling compliance alerts for those items.
