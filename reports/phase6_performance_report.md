# Agni Map Vision AI — Phase 6 Performance Report

**Hardware:** NVIDIA GeForce RTX 5070 Ti Laptop GPU (`11,809 MiB` VRAM)  
**Test Input:** Real factory CCTV clip (`runs/phase3_tracking/real_cctv_video5.mp4`), `pose_interval=2`, `spatial_interval=1`, `imgsz=640`, ByteTrack.

| Scenario | Connected Cameras | Avg Inference Latency (ms) | Processing FPS / Cam | GPU Memory (MB) | CPU Usage (%) | WS Update Wait (ms) |
|---|---|---|---|---|---|---|
| **1 Camera (`CAM_001`)** | 1 | `7.38` | `135.50` | `47.0` | `5.0` | `17.95` |
| **2 Cameras Simultaneous (`CAM_001` + `CAM_002`)** | 2 | `5.15` | `194.01` | `94.8` | `5.0` | `7.67` |
| **Live Uvicorn (`CAM_001` HTTP verify)** | 1 | `5.72` | `174.83` | `47.0` (`6.0%` GPU util) | `5.0` | — |

- **Annotated Verification Video:** `storage/logs/phase6_annotated_verify.mp4`
- **All Phase 1–6 Tests (`pytest`):** `18/18` passed (`8.14s`).
