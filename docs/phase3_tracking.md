# Phase 3 — Human & Industrial Object Tracking Module (`tracking/`)

## Architecture
- `tracking/config.yaml`: Detector weights (`weights/phase2_best.pt` default, `weights/phase1_best.pt` fallback), ByteTrack/BoT-SORT thresholds, frame skipping, trajectory & stationary thresholds, event cooldowns, and configured zones.
- `tracking/bytetrack_tracker.py`: Camera-isolated `ByteTrackTracker` with GPU/CPU auto-selection.
- `tracking/botsort_tracker.py`: Camera-isolated `BoTSORTTracker` with `sparseOptFlow` Global Motion Compensation.
- `tracking/trajectory_manager.py`: Per-camera center-point histories, speed (`px/frame`), direction (`deg`), tracking duration, and stationary duration.
- `tracking/track_manager.py`: Temporary per-camera IDs (`PERSON_001`, `FORKLIFT_001`), occlusion grace buffer (`LOST` vs `EXITED`), reappearance detection, duplicate per-frame ID suppression, and polygon zone occupancy counting.
- `tracking/event_generator.py`: Structured events (`PERSON_ENTERED`, `PERSON_EXITED`, `VEHICLE_DETECTED`, `FORKLIFT_MOVEMENT`, `WORKER_STATIONARY`, `OBJECT_TRACK_LOST`, `OBJECT_REAPPEARED`) with timestamps, camera IDs, and cooldowns.
- `tracking/track_visualizer.py`: OpenCV bounding boxes, labels, confidence, trajectory trails, and zone counts.
- `tracking/run_tracking_video.py`: CLI video runner supporting `--algo`, `--frame-skip`, and output video export.

## Privacy & Identity Guardrails
- Tracking IDs are **temporary per-camera visual IDs** only.
- No facial recognition, biometric identification, or cross-camera identity assertion is performed.
- `WORKER_STATIONARY` is an operational observation only and does not classify a worker as injured or in danger.
