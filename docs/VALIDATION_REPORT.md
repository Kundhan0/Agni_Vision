# Agni Vision AI — Validation Report (`docs/VALIDATION_REPORT.md`)

**Date:** 2026-12-20

- **Legacy Decoupling:** `activity/zone_analyzer.py` now uses a local `_point_in_polygon` helper with zero dependency on legacy `backend/`.
- **Production Weights Preserved:** `weights/phase1_best.pt`, `weights/phase2_best.pt`, and `model_weights/pose/yolo11n-pose.pt` untouched.
- **Automated Tests (`pytest` Phases 1–6):** **18/18 passed** in `8.46s`.
- **Frontend Production Build (`npm run build`):** Verified cleanly after reorganization.
- **Docker:** `Dockerfile` created for standalone backend deployment (build not executed in this session).
- **Datasets:** Original datasets in `../agni-vision-data/` untouched and excluded from Git.
