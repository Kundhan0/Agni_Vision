# Phase 6 — Vision AI API, Real-Time Pipeline & Testing Dashboard (`api/`, `pipeline/`, `camera/`, `frontend/`)

## 1. Architecture
- **`camera/`**: `CameraConnection` (credential-redacting `to_public_dict()`), `FrameReader` (OpenCV RTSP/file/webcam/synthetic + `is_valid_frame`), `CameraRegistryManager` (connectivity probes).
- **`pipeline/`**:
  - `ResourceManager`: Loads `weights/phase2_best.pt` (or `phase1_best.pt` fallback), `model_weights/pose/yolo11n-pose.pt`, and Phase 5 spatial managers once at startup; creates isolated per-camera trackers and temporal buffers.
  - `UnifiedFrameProcessor`: Runs Detection → ByteTrack/BoT-SORT → Pose (configurable `pose_interval`) → Temporal Activity → Blueprint Coordinate Mapping (`spatial_interval`) → Safety/Spatial Event Generation → Atomic snapshot & bounded evidence storage (`max_evidence_files=500`).
  - `CameraWorker` & `PipelineManager`: Non-blocking per-camera worker threads with auto-reconnection and live CPU/GPU/FPS metrics.
- **`api/`**: FastAPI `/api/v1/*` endpoints and `/ws/vision` WebSocket stream.
- **`frontend/`**: Standalone React 19 + TypeScript + Tailwind CSS v4 dashboard (`npm run build` verified).

## 2. Launch Commands

### Backend
```bash
cd /home/kundhan/Documents/data_VisionAi/agni-vision-ai
PYTHONPATH=. .venv/bin/uvicorn api.main:app --host 0.0.0.0 --port 8026
```

### Frontend
```bash
cd /home/kundhan/Documents/data_VisionAi/agni-vision-ai/frontend
npm run dev -- --host 0.0.0.0 --port 5176
```
Open `http://127.0.0.1:5176` in your browser.
