# Agni Map Vision AI — Phase 4 Evaluation Report

## 1. Temporal Activity Classification (11 Labeled Pose-Sequence Clips)
> **Transparency Note:** Evaluated on structured synthetic temporal pose sequences because real industrial CCTV activity ground truth is unavailable in the current dataset corpus.

- **Macro F1:** `1.0000` (all 9 classes: `walking`, `standing`, `sitting`, `bending`, `possible_fall`, `working_near_machinery`, `entering_restricted_zone`, `stationary_extended`, `carrying_or_handling` achieved Precision `1.0`, Recall `1.0`, F1 `1.0`, including 2-frame pose-occlusion on `standing`).
- **Single-Frame Guardrail:** Clips with `< 6` frames return `uncertain` (`conf=0.40`) rather than committing to high-stakes posture classifications.

## 2. Real Factory CCTV Runtime Benchmark (`real_cctv_video5.mp4`, 60 frames)
- **Pipeline:** Phase 2 Detector + Phase 3 ByteTrack + Phase 4 Pose (`yolo11n-pose.pt`) + Temporal Activity + Zone Analysis on RTX 5070 Ti GPU.
- **Average Latency:** `29.73 ms/frame` (**`33.64 FPS`**)
- **Observed Activities:** `walking` (19), `entering_restricted_zone` (11), `uncertain` (2).
- **Annotated Output Video:** `runs/phase4_cctv_activity.mp4`

## 3. Safety Event Evaluation (`evaluation/evaluate_safety_events.py`)
- **Restricted-Zone Entry (10 frames):** Emitted `1` alert, suppressed `9` duplicate frames via `6.0s` cooldown; detection delay = `0` frames once temporal window is ready.
- **Normal Walking (10 frames):** `0` false-positive safety alerts.
- **Critical Multi-Event Scenario (`possible_fall` + machinery proximity + crowding):** Detected `POSSIBLE_FALL_DETECTED`, `WORKER_NEAR_ACTIVE_MACHINERY`, and `UNUSUAL_ACTIVITY_PATTERN` with `0` false negatives.
