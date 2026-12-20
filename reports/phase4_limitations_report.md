# Agni Map Vision AI — Phase 4 Limitations Report

1. **Lack of Real Industrial Activity Ground Truth:**
   - Current dataset corpus (`Bingsu/Human_Action_Recognition` and `IndustrialDetectionStaticCameras`) does not contain labeled temporal industrial activity videos (`bending`, `falling`, `working_near_machinery`).
   - Therefore, the `1.0000` Macro F1 score applies only to structured pose-kinematics sequences; real-world CCTV accuracy on occluded or overhead workers remains unmeasured until site video ground truth is annotated.

2. **Pose Estimation Sensitivity to Overhead Angles & Severe Occlusion:**
   - `yolo11n-pose.pt` is trained on standard COCO viewpoints; steep overhead CCTV angles can reduce keypoint confidence (`min_keypoint_conf=0.30`), causing fallback to `uncertain` or bounding-box aspect heuristics.

3. **Pixel-Space Proximity & Fall Advisory Scope:**
   - `WORKER_NEAR_ACTIVE_MACHINERY` uses uncalibrated pixel distance (`140 px`) until Phase 5 blueprint/homography calibration is added.
   - `POSSIBLE_FALL_DETECTED` and `WORKER_STATIONARY_TOO_LONG` are advisory notifications requiring human verification, never medical diagnoses.
