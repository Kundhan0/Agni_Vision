# Agni Map Vision AI — Phase 6 API Verification Report

All `/api/v1/*` REST endpoints and `/ws/vision` WebSocket stream were verified via `tests/test_phase6_api.py` and live `uvicorn` HTTP calls:

| Endpoint | Method | Purpose | Verified Status |
|---|---|---|---|
| `/api/v1/health` | `GET` | Service health & connected camera count | `200 OK` |
| `/api/v1/system/info` | `GET` | Python, PyTorch, CUDA, GPU, Ultralytics versions | `200 OK` |
| `/api/v1/models` | `GET` | Loaded detector, pose, tracker, activity metadata | `200 OK` |
| `/api/v1/cameras/connect` | `POST` | Connect local video, webcam, RTSP, or synthetic stream | `200 OK` |
| `/api/v1/cameras/{id}/disconnect` | `POST` | Graceful worker stop & cleanup | `200 OK` |
| `/api/v1/cameras/test` | `POST` | Probe source reachability without registering | `200 OK` |
| `/api/v1/cameras/upload-video` | `POST` | Upload & stream a video file | `200 OK` |
| `/api/v1/cameras` & `/{id}/status` | `GET` | Sanitized camera status (`source_masked`, no credentials) | `200 OK` |
| `/api/v1/cameras/{id}/snapshot` | `GET` | Latest annotated JPEG snapshot | `200 OK` |
| `/api/v1/cameras/{id}/detections` | `GET` | Latest bounding boxes & classes | `200 OK` |
| `/api/v1/detections/image` | `POST` | Single-image upload inference | `200 OK` |
| `/api/v1/cameras/{id}/tracks` | `GET` | Camera-local tracks & zone counts | `200 OK` |
| `/api/v1/cameras/{id}/activities` | `GET` | Temporal activity observations (`observation_only: true`) | `200 OK` |
| `/api/v1/cameras/{id}/spatial` | `GET` | Blueprint coordinates (meters & px) | `200 OK` |
| `/api/v1/blueprint`, `/render`, `/objects`, `/calibration` | `GET`/`POST` | Floor metadata, PNG render, multi-cam objects, homography calibration | `200 OK` |
| `/api/v1/events`, `/{id}`, `/{id}/acknowledge`, `/evidence/{file}` | `GET`/`POST` | Safety/spatial events, role-checked ack, evidence snapshots | `200 OK` |
| `/api/v1/metrics` | `GET` | FPS, latency, GPU memory/util, CPU % | `200 OK` |
| `/ws/vision` | `WS` | Live streaming `vision_update` + `metrics` | Connected & verified |
