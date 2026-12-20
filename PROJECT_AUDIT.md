# Agni Vision AI — Stage 1 Project Audit (`PROJECT_AUDIT.md`)

**Audit Date:** 2026-12-20  
**Workspace Root:** `/home/kundhan/Documents/data_VisionAi`  
**Main Application Repository:** `agni-vision-ai/`  
**Companion Data Pipeline Repository:** `agni-vision-data/`

---

## 1. Project Identity & Purpose

- **Project Name:** **Agni Vision AI** (standalone Industrial Vision AI module for the AGNI / AGNI Hazemap platform).
- **Project Type:** Complete standalone AI inference & spatial intelligence application containing:
  - A **FastAPI backend** with WebSocket live streaming (`/api/v1/*`, `/ws/vision`).
  - A **multi-stage computer vision pipeline** (detection, tracking, pose/activity recognition, blueprint coordinate mapping, event generation).
  - A **standalone React + TypeScript + Tailwind v4 testing dashboard** (`frontend/`).
  - **Training, evaluation, and dataset preparation scripts** (with raw/processed datasets kept separately in `agni-vision-data/`).
- **Scope Exclusions:** Does **not** perform fire/smoke detection (handled by Agni Purva / Agni Netra), face/biometric recognition, or automated machinery control. All safety alerts are advisory only.

---

## 2. Git & Repository Status

- **Neither `agni-vision-ai/` nor `agni-vision-data/` is currently a Git repository** (`git status` returns `not a git repository`).
- No existing branches, commits, or configured remotes.
- Existing `.gitignore` in `agni-vision-ai/` is minimal (256 bytes) and needs updating before Git initialization (e.g., to exclude `storage/logs/`, `runs/`, `model_weights/`, large `.pt` files unless LFS is used, etc.).

---

## 3. Directory & Disk Usage Summary

### `agni-vision-ai/`
| Path | Size | Category | Notes |
|---|---|---|---|
| `.venv/` | 6.6 GB | Temporary / Local Env | Python 3.14 virtualenv (exclude from Git) |
| `storage/` | 1.1 GB | Temporary / Runtime | `storage/logs` (1015 MB uploaded videos), `storage/evidence` (43 MB), `storage/snapshots` (256 KB) |
| `runs/` | 344 MB | Training / Eval Outputs | Phase 1–6 training runs, eval plots, demo clips |
| `frontend/` | 140 MB | Frontend (`node_modules` incl.) | React 19 + Vite 6 + TypeScript + Tailwind v4 |
| `weights/` | 74 MB | Production & Training Weights | `phase1_best.pt` (19 MB), `phase1_last.pt` (19 MB), `phase2_best.pt` (19 MB), `phase2_last.pt` (19 MB) |
| `yolo11s.pt`, `yolo11n.pt` | 24.4 MB | Base Pretrained Weights | Root-level base checkpoints |
| `model_weights/` | 17 MB | Legacy / Shared Weights | `pose/yolo11n-pose.pt` (6.0 MB, **active**), `detection/best.pt` (5.3 MB), `ppe/best.pt` (5.3 MB) |
| `reports/` | 5.0 MB | Documentation / Metrics | Phase 1–6 audit, evaluation, and limitation reports + screenshots |
| `logs/` | 820 KB | Temporary Logs | Runtime and training logs |
| `backend/` | 436 KB | Legacy Prototype Backend | Earlier pre-Phase-6 FastAPI app (superseded by `api/` + `pipeline/` + `camera/`; `backend/monitoring/zone_monitor.py` is still reused by `activity/zone_analyzer.py`) |
| `api/` | 148 KB | Active Backend API | FastAPI `/api/v1/*` routes, Pydantic schemas, `/ws/vision` WebSocket |
| `pipeline/` | 100 KB | Active Core Pipeline | `ResourceManager`, `UnifiedFrameProcessor`, `VisionPipeline`, `CameraWorker`, `PipelineManager` |
| `camera/` | 48 KB | Active Camera Layer | `CameraConnection`, `FrameReader` (with ffmpeg `.avi` normalization), `CameraRegistryManager` |
| `tracking/` | 104 KB | Active Phase 3 Module | `ByteTrackTracker`, `BoTSORTTracker`, `TrackManager`, `TrajectoryManager`, `TrackingEventGenerator`, `TrackVisualizer` |
| `activity/` | 132 KB | Active Phase 4 Module | `Phase4PoseEstimator`, `TemporalAnalyzer`, `Phase4ActivityClassifier`, `ZoneAnalyzer`, `ActivityManager`, `ActivityVisualizer`, `live_tester.py` |
| `events/` | 44 KB | Active Phase 4 Module | `SafetyEventGenerator`, `EventManager` |
| `spatial/` | 164 KB | Active Phase 5 Module | `BlueprintManager`, `FloorManager`, `HomographyTransform`, `CameraCalibrationManager`, `CoordinateMapper`, `SpatialZoneManager`, `CameraCoverageAnalyzer`, `SpatialTracker`, `SpatialEventGenerator`, `SpatialVisualizer`, `live_blueprint_app.py` |
| `assets/` | 128 KB | Runtime Assets | `sample_factory_blueprint.png` (synthetic sample) |
| `configs/` | 52 KB | Active Configs | `phase1_*`, `phase2_*`, `phase4_*`, `phase5_*`, `phase6_config.yaml` |
| `config/` | 28 KB | Legacy Configs | Earlier backend configs |
| `training/` | 96 KB | Development / Training | Phase 1 & 2 dataset prep and GPU training scripts |
| `evaluation/` | 72 KB | Development / Eval | Phase 1–6 evaluation and benchmark scripts |
| `inference/`, `models/` | 56 KB | Phase 1–2 Standalone Wrappers | `phase1_detector.py`, `phase2_detector.py`, `predict_phase1.py`, `predict_phase2.py` |
| `tests/` | 204 KB | Test Suite | 18 pytest cases across Phases 1–6 |
| `docs/` | 20 KB | Documentation | Phase 3–6 technical docs |
| `scripts/` | 8 KB | Utility Scripts | `generate_demo_video.py` |

### `agni-vision-data/` (Separate Companion Data Pipeline)
- `datasets/` (5.3 GB) — Raw and processed datasets (COCO val2017, forklift, hard-hat, construction safety, PPE 51ddhesh, static industrial cameras, action recognition). **Do not commit to backend Git repo.**
- `.venv/` (745 MB) — Separate data-pipeline virtualenv.
- `scripts/`, `config/`, `reports/`, `logs/` — Reproducible dataset collection, validation, deduplication, splitting, and licensing reports.

---

## 4. Active AI Models & Weights

| Model Role | File | Size | Status |
|---|---|---|---|
| Primary Object & PPE Detector (10 classes) | `weights/phase2_best.pt` | 19 MB | **Active (Phase 6 default)** |
| Fallback Object & PPE Detector (4 classes) | `weights/phase1_best.pt` | 19 MB | **Preserved baseline** |
| Pose Estimator (17 COCO keypoints) | `model_weights/pose/yolo11n-pose.pt` | 6.0 MB | **Active (Phase 6 shared)** |
| Legacy Detection / PPE Checkpoints | `model_weights/detection/best.pt`, `model_weights/ppe/best.pt` | 5.3 MB each | Legacy (pre-Phase 1) |
| Training Last Checkpoints | `weights/phase1_last.pt`, `weights/phase2_last.pt` | 19 MB each | Training artifacts (not needed for inference) |
| Base Pretrained Checkpoints | `yolo11s.pt`, `yolo11n.pt` | 19 MB / 5.4 MB | Base download artifacts |

- **Database Connections:** None (camera registry and events are currently stored in memory).

---

## 5. Active FastAPI Endpoints (`/api/v1/*` + `/ws/vision`)

- **System:** `GET /api/v1/health`, `GET /api/v1/system/info`, `GET /api/v1/models`, `GET /api/v1/metrics`
- **Cameras:** `POST /api/v1/cameras/connect`, `POST /api/v1/cameras/{camera_id}/disconnect`, `POST /api/v1/cameras/test`, `POST /api/v1/cameras/upload-video`, `GET /api/v1/cameras`, `GET /api/v1/cameras/{camera_id}/status`, `GET /api/v1/cameras/{camera_id}/snapshot`
- **Inference & Analysis:** `GET /api/v1/cameras/{camera_id}/detections`, `POST /api/v1/detections/image`, `GET /api/v1/cameras/{camera_id}/tracks`, `GET /api/v1/cameras/{camera_id}/activities`, `GET /api/v1/cameras/{camera_id}/spatial`
- **Spatial / Blueprint:** `GET /api/v1/blueprint`, `GET /api/v1/blueprint/render`, `GET /api/v1/blueprint/objects`, `POST /api/v1/blueprint/calibration`
- **Events & Evidence:** `GET /api/v1/events`, `GET /api/v1/events/{event_id}`, `POST /api/v1/events/{event_id}/acknowledge`, `GET /api/v1/evidence/{filename}`
- **WebSocket:** `WS /ws/vision`

---

## 6. Security, Paths & Configuration Findings

- **Secret Scan:** No hardcoded API keys, passwords, or private tokens found in source code.
- **Hardcoded Absolute Paths Found (non-runtime / docs & dataset YAMLs):**
  - `configs/phase1_dataset.yaml:1` → `/home/kundhan/Documents/data_VisionAi/agni-vision-ai/runs/phase1_dataset`
  - `configs/phase2_dataset.yaml:1` → `/home/kundhan/Documents/data_VisionAi/agni-vision-ai/runs/phase2_dataset`
  - `docs/phase6_api_and_dashboard.md` → example `cd` commands
- **Ports:** Default backend port is `8026` (`configs/phase6_config.yaml`), frontend dev port is `5176` (`frontend/vite.config.ts`). Frontend uses Vite proxy configured via `VITE_BACKEND_HTTP` and `VITE_BACKEND_WS`.
- **External Dependencies:** System `/usr/bin/ffmpeg` (for normalizing `.avi` uploads) and `/usr/bin/pdftoppm` (for PDF blueprint rendering).

---

## 7. Stage 1 Summary

No files were modified or deleted during Stage 1 (only `PROJECT_AUDIT.md` was created). Ready to proceed to **Stage 2 — Reorganization Plan** upon your approval.
