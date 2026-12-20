# Agni Map Vision AI — Phase 5 Spatial Accuracy Report

> **Transparency Note:** Measured against synthetic sample blueprint reference points (`BLDG_A_F1`); real factory floor ground truth was not available.

## 1. Coordinate Mapping Accuracy & Latency (`evaluation/evaluate_coordinate_mapping.py`)
- **Average Mapping Latency:** `0.0188 ms/observation`
- **`CAM_001`:** Mean error `3.3108 px` (`0.1655 m`), Max error `7.56 px`, 1-px jitter shift `1.861 px`.
- **`CAM_002`:** Mean error `6.1692 px` (`0.3085 m`), Max error `13.39 px`, 1-px jitter shift `1.902 px`.

## 2. Spatial Zone & Multi-Camera Verification (`evaluation/evaluate_spatial_accuracy.py`)
- **Zone Classification Accuracy:** `1.0000` (`7/7` ground-truth zone probes matched expected industrial zones).
- **Camera Coverage Query:** `CAM_002` resolved as observing furnace point `(900, 200)`.
- **Multi-Camera Overlap:** Overlapping observations from `CAM_001` and `CAM_002` preserved separate camera-local IDs and emitted `1` `UNCERTAIN_OVERLAP` notice without biometric matching.

## 3. Standalone Blueprint UI Screenshot
- Rendered live output saved at `reports/phase5_blueprint_ui_screenshot.png` via `/api/blueprint/render?floor_id=BLDG_A_F1`.
