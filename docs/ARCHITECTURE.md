# Agni Vision AI — Architecture

```
Camera / Video / RTSP / Webcam Input
    │
    ▼
camera/     (CameraConnection, FrameReader with ffmpeg .avi normalization, CameraRegistryManager)
    │
    ▼
pipeline/   (ResourceManager → CameraWorker → UnifiedFrameProcessor)
  ├── tracking/  (Phase 3: ByteTrack / BoT-SORT, TrackManager, TrajectoryManager)
  ├── activity/  (Phase 4: YOLO11n-Pose, TemporalAnalyzer, Phase4ActivityClassifier, ZoneAnalyzer)
  ├── events/    (Phase 4: SafetyEventGenerator, EventManager)
  └── spatial/   (Phase 5: BlueprintManager, FloorManager, HomographyTransform, CoordinateMapper, SpatialZoneManager)
    │
    ├──► api/      (FastAPI /api/v1/* + WebSocket /ws/vision)
    └──► frontend/ (Standalone React 19 + TypeScript + Tailwind v4 Testing Dashboard)
```

- **Isolation:** Each camera worker holds its own tracker instance and temporal buffers.
- **Companion Data Repo:** Training datasets live separately in `../agni-vision-data/` and are not required for inference.
