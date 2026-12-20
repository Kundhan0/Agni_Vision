# Agni Map Vision AI — Phase 6 Unified Architecture

```
Camera Input (RTSP / Video File / Webcam / Uploaded Frame)
    │
    ▼
camera/ (CameraConnection, FrameReader, CameraManager)
  - Validates frames, isolates failed cameras, auto-reconnects, strips credentials from API views
    │
    ▼
pipeline/ (PipelineManager -> CameraWorker -> FrameProcessor -> VisionPipeline)
  ├── ResourceManager: Shared stateless Phase4PoseEstimator + Spatial managers; per-camera ByteTrack/BoTSORT instance
  ├── Phase 1/2 Detection + Phase 3 Tracking (ByteTrack / BoT-SORT, configurable frame_skip)
  ├── Phase 4 Pose + Temporal Activity Analysis (configurable pose_interval)
  ├── Phase 5 Blueprint Coordinate Mapping + Spatial Zone Analysis
  └── Unified Event Generation (Tracking + Activity/Safety + Spatial events, evidence retention & storage cap)
    │
    ├──► FastAPI v1 REST API (/api/v1/*) — Pydantic schemas, sanitized responses (no internal paths/credentials)
    └──► WebSocket (/ws/vision) — Real-time detections, tracks, activities, spatial coords, events, metrics
           │
           ▼
    frontend/ (React 19 + TypeScript + Tailwind v4 Testing Dashboard)
```
