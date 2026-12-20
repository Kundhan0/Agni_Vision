# Phase 4 — Factory Activity & Safety Event Recognition (`activity/`, `events/`)

## Architecture
- `configs/phase4_activity_config.yaml`: Configurable pose weights (`model_weights/pose/yolo11n-pose.pt`), temporal window (`15` frames, `min_frames_for_decision=6`), smoothing window (`5`), activity thresholds, and evidence retention/access controls.
- `configs/phase4_zones_config.yaml`: Per-camera polygon zones (`restricted`, `machinery`, `worker_only`, `vehicle_movement`).
- `activity/pose_estimator.py`: `Phase4PoseEstimator` extracting 17-keypoint COCO poses and matching them to tracked worker bounding boxes.
- `activity/temporal_analyzer.py`: `TemporalAnalyzer` maintaining per-camera, per-track sliding windows and majority-vote smoothing (cameras never share track state).
- `activity/activity_classifier.py`: `Phase4ActivityClassifier` classifying `walking`, `standing`, `sitting`, `bending`, `possible_fall`, `working_near_machinery`, `entering_restricted_zone`, `stationary_extended`, `carrying_or_handling`, or `uncertain`.
- `activity/zone_analyzer.py`: `ZoneAnalyzer` reusing `backend.monitoring.zone_monitor.ZoneMonitor.point_in_polygon` to evaluate zone membership, occupancy, and machinery proximity.
- `activity/activity_manager.py`: Integrates Phase 3 tracking outputs (`TrackManager`) with Pose + Temporal + Zone analysis.
- `events/safety_event_generator.py` & `events/event_manager.py`: Generates `WORKER_ENTERED_RESTRICTED_ZONE`, `WORKER_STATIONARY_TOO_LONG`, `POSSIBLE_FALL_DETECTED`, `WORKER_NEAR_ACTIVE_MACHINERY`, `UNUSUAL_ACTIVITY_PATTERN`, `ACTIVITY_CLASSIFICATION_UNCERTAIN`, and `PPE_COMPLIANCE_OBSERVATION` with start/end timestamps, cooldown deduplication, evidence references, retention purging, and role-checked JSON export.
- `activity/live_tester.py`: Standalone local FastAPI visual testing UI (port `8010`), independent of the main website frontend.

## Dependencies
Uses the existing environment (`ultralytics`, `torch`, `opencv-python-headless`, `fastapi`, `uvicorn`, `pyyaml`, `numpy`). No new external packages added.
