# Agni Map Industrial Vision AI — Model Readiness Assessment

| Capability | Model / Component | Status | Notes |
|---|---|---|---|
| Worker & Person Detection | `model_weights/detection/best.pt` | **READY** | Fine-tuned YOLO11n; strong person detection. |
| Forklift Detection | `model_weights/detection/best.pt` | **READY WITH LIMITATIONS** | 458 forklift training instances; expand industrial vehicles. |
| Hardhat / No-Hardhat PPE | `model_weights/ppe/best.pt` | **READY** | 0.9005 test mAP@50 across 841 test images. |
| Safety Vest / Gloves / Boots | `PPEMonitor` + `detection` | **MORE DATA REQUIRED** | `safety_vest` / `safety_boots` missing; only 18 `safety_gloves`. |
| Machinery / Electrical Panels / Containers / Extinguishers | `ObjectDetector` | **MORE DATA REQUIRED** | Classes defined in unified schema; awaiting dataset collection. |
| Human Multi-Object Tracking | `MultiObjectTracker` (ByteTrack) | **READY** | Verified track IDs, trails, loss/reacquisition, and zone occupancy. |
| Restricted Zone & Proximity | `ZoneMonitor`, `ProximityMonitor` | **READY WITH LIMITATIONS** | Polygon zone alerts work; physical meters require camera calibration. |
| Human Activity Recognition | `PoseEstimator` + `ActivityClassifier` | **EXPERIMENTAL** | Multi-frame pose-kinematics operational; LSTM requires MEVA/Kinetics-400 video. |

## Runtime Pipeline Benchmark
- **End-to-End Demo Clip (`reports/agni_demo_annotated.mp4`):** 48 frames rendered, **103.79 ms** average latency (**9.63 FPS**) running detection + PPE + ByteTrack + Pose + Zone/Proximity concurrently on RTX 5070 Ti.
