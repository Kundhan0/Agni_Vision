# Model Card — Agni Map Human Activity Recognizer

- **Model Type:** Multi-frame Pose + Kinematics (`yolo11n-pose.pt` + `ActivityClassifier`); `TemporalActivityLSTM` defined as Experimental.
- **Status:** Experimental (Temporal Pose-Kinematics active; LSTM not trained due to missing video action dataset).
- **Supported Classes (Kinematics):** `WALKING`, `RUNNING`, `STANDING`, `SITTING`, `BENDING`, `WORKING`, `FALLING` (flagged `REVIEW_REQUIRED`), `UNKNOWN`.
- **Safety Guardrails:** Requires `min_frames=6` across temporal window before confirming posture changes; low-confidence or potential fall events are marked `REVIEW_REQUIRED` for human operator verification.
