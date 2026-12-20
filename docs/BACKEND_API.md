# Agni Vision AI — Backend API Reference (`/api/v1/*`)

Default local port: `8026`. Interactive OpenAPI docs: `http://127.0.0.1:8026/docs`.

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/api/v1/health` | Service health & connected camera count |
| `GET` | `/api/v1/system/info` | Python, PyTorch, CUDA, GPU, Ultralytics versions |
| `GET` | `/api/v1/models` | Loaded model metadata |
| `GET` | `/api/v1/metrics` | FPS, latency, GPU memory/util, CPU % |
| `POST` | `/api/v1/cameras/connect` | Connect RTSP, webcam, file, or synthetic stream |
| `POST` | `/api/v1/cameras/{camera_id}/disconnect` | Disconnect camera & stop worker |
| `POST` | `/api/v1/cameras/test` | Probe camera source reachability |
| `POST` | `/api/v1/cameras/upload-video` | Upload & stream video (auto-normalizes `.avi` via `ffmpeg`) |
| `GET` | `/api/v1/cameras` | List cameras (credentials redacted) |
| `GET` | `/api/v1/cameras/{camera_id}/status` | Single camera status |
| `GET` | `/api/v1/cameras/{camera_id}/snapshot` | Latest annotated JPEG snapshot |
| `GET` | `/api/v1/cameras/{camera_id}/detections` | Latest detections |
| `POST` | `/api/v1/detections/image` | Single-image upload inference |
| `GET` | `/api/v1/cameras/{camera_id}/tracks` | Camera-local tracks & zone counts |
| `GET` | `/api/v1/cameras/{camera_id}/activities` | Temporal activity observations |
| `GET` | `/api/v1/cameras/{camera_id}/spatial` | Blueprint coordinates (px & meters) |
| `GET` | `/api/v1/blueprint` | Floor metadata, cameras, coverage, zones |
| `GET` | `/api/v1/blueprint/render` | Rendered PNG blueprint overlay |
| `GET` | `/api/v1/blueprint/objects` | Multi-camera aggregated blueprint objects |
| `POST` | `/api/v1/blueprint/calibration` | Update camera homography calibration |
| `GET` | `/api/v1/events` | List safety & spatial events |
| `GET` | `/api/v1/events/{event_id}` | Single event lookup |
| `POST` | `/api/v1/events/{event_id}/acknowledge` | Acknowledge event (role-checked) |
| `GET` | `/api/v1/evidence/{filename}` | Retrieve saved evidence snapshot |
| `WS` | `/ws/vision` | Real-time `vision_update` + `metrics` stream |
