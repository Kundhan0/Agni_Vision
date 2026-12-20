# Phase 5 — Blueprint Coordinate Mapping & Spatial Intelligence (`spatial/`)

## Modules
- `spatial/blueprint_manager.py`: Loads PNG, JPG, and PDF (`pdftoppm`) floor plans and converts between blueprint pixels and meters.
- `spatial/floor_manager.py`: Multi-building and multi-floor registry (`configs/phase5_blueprint_config.yaml`).
- `spatial/homography_transform.py`: OpenCV `findHomography` solver, condition-number validation, reprojection error, and horizon singularity guardrails.
- `spatial/camera_calibration.py`: Per-camera physical placement, FOV/direction, manual corresponding-point calibration, and confidence estimation (`configs/phase5_camera_calibration.yaml`).
- `spatial/coordinate_mapper.py`: Maps bounding-box ground-contact anchor (`bottom_center` default, configurable `center`) to blueprint X/Y + meters + uncertainty.
- `spatial/zone_manager.py`: Blueprint polygon zones (`restricted_zone`, `machinery_zone`, `worker_movement_area`, `forklift_route`, `storage_area`, `electrical_room`, `emergency_exit`) and spatial queries (`configs/phase5_spatial_zones.yaml`).
- `spatial/camera_coverage.py`: Projects calibrated camera coverage polygons onto the blueprint and resolves cameras observing any point or zone.
- `spatial/spatial_tracker.py`: Integrates Phase 3/4 tracks across multiple cameras while preserving camera-specific IDs and explicitly reporting `UNCERTAIN_OVERLAP` without biometric matching.
- `spatial/spatial_event_generator.py`: Emits `SPATIAL_RESTRICTED_ZONE_ENTRY`, `VEHICLE_IN_PEDESTRIAN_ZONE`, `SPATIAL_ZONE_OVER_CAPACITY`, and `CAMERA_UNCALIBRATED`.
- `spatial/spatial_visualizer.py` & `spatial/live_blueprint_app.py`: Standalone blueprint visualization and coordinate inspector UI (port `8020`).

## Dependencies
Uses existing `opencv-python-headless`, `numpy`, `pyyaml`, `fastapi`, `uvicorn`, plus system `/usr/bin/pdftoppm` (`poppler-utils`) for optional PDF floor-plan rendering.
