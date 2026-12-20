# Agni Vision AI — Model Information

| Role | Checkpoint | Architecture | Classes / Keypoints | Size |
|---|---|---|---|---|
| Primary Detector (Phase 2) | `weights/phase2_best.pt` | `yolo11s` | `person`, `hardhat`, `no_hardhat`, `safety_vest`, `no_safety_vest`, `safety_gloves`, `safety_boots`, `forklift`, `industrial_vehicle`, `machinery` | 19 MB |
| Fallback Detector (Phase 1) | `weights/phase1_best.pt` | `yolo11s` | `person`, `forklift`, `hardhat`, `no_hardhat` | 19 MB |
| Pose Estimator (Phase 4) | `model_weights/pose/yolo11n-pose.pt` | `yolo11n-pose` | 17 COCO keypoints | 6.0 MB |

- **Preservation:** Production weights are preserved untouched and never overwritten.
- **Git Handling:** `weights/phase1_best.pt`, `weights/phase2_best.pt`, and `model_weights/pose/yolo11n-pose.pt` are under 20 MB each and can be tracked via Git LFS or direct commit as approved in Stage 5.
