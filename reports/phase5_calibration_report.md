# Agni Map Vision AI — Phase 5 Calibration Evaluation Report

**Floor Plan:** `assets/sample_factory_blueprint.png` (**SYNTHETIC SAMPLE**, `1200x800 px`, `60m x 40m`, `0.05 m/px`).

| Camera ID | Floor ID | Calibrated | Reference Points | Mean Reprojection Error (px) | Mean Reprojection Error (m) | Calibration Confidence | Condition Number |
|---|---|---|---|---|---|---|---|
| `CAM_001` | `BLDG_A_F1` | `True` | 5 | `3.3129` | `0.1656` | `0.751` | `6,491.48` |
| `CAM_002` | `BLDG_A_F1` | `True` | 5 | `6.1696` | `0.3085` | `0.618` | `166,496.62` |

- Uncalibrated cameras (`< 4` pairs) or collinear/singular matrices are rejected safely with `calibrated=False` and `mapping_status="UNCALIBRATED"`.
