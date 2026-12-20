# Agni Map Vision AI — Phase 3 Tracking Performance Report

## 1. Tracker Selection: ByteTrack vs. BoT-SORT
- **Selected Default:** **ByteTrack** (`tracking/config.yaml` → `algorithm: bytetrack`) for static factory CCTV cameras (`0` ID switches across all 8 controlled scenarios, higher `IDF1=0.9661` / `HOTA=0.9667` on multi-person scenes, and fewer spurious track IDs on real CCTV `video5`).
- **Optional Alternative:** **BoT-SORT** (`algorithm: botsort`) retained for moving/vibrating/PTZ cameras due to `sparseOptFlow` Global Motion Compensation (`MOTA=0.4667` vs `0.3833` on `camera_movement`).

## 2. Real Factory CCTV Benchmark (`hf_industrial_static_cameras` `video5`, 120 frames)
> **Note:** `IndustrialDetectionStaticCameras` does not provide ground-truth track IDs, so MOTA/IDF1/HOTA are marked `N/A` rather than fabricated.

| Algorithm | Frames | Avg Latency (ms) | Avg FPS | Peak GPU Mem (MB) | Unique Track IDs | Events Emitted | MOTA / IDF1 / HOTA | Output Video |
|---|---|---|---|---|---|---|---|---|
| **ByteTrack** | 120 | 11.26 | 88.80 | 82.0 | 3 | 11 | N/A (no GT IDs) | `runs/phase3_tracking/cctv_video5_bytetrack.mp4` |
| **BoT-SORT** | 120 | 8.08 | 123.81 | 117.9 | 4 | 12 | N/A (no GT IDs) | `runs/phase3_tracking/cctv_video5_botsort.mp4` |

## 3. Controlled Ground-Truth Multi-Scenario Benchmark (30 frames/scenario)

| Scenario | ByteTrack MOTA | ByteTrack IDF1 | ByteTrack HOTA | ByteTrack IDSW | BoT-SORT MOTA | BoT-SORT IDF1 | BoT-SORT HOTA | BoT-SORT IDSW |
|---|---|---|---|---|---|---|---|---|
| `single_person` | 1.0000 | 1.0000 | 1.0000 | 0 | 1.0000 | 1.0000 | 1.0000 | 0 |
| `multi_person` | **0.9333** | **0.9661** | **0.9667** | **0** | 0.9167 | 0.8793 | 0.9220 | 1 |
| `worker_occlusion` | 1.0000 | 1.0000 | 1.0000 | 0 | 1.0000 | 1.0000 | 1.0000 | 0 |
| `moving_vehicles` | 0.3333 | 0.5000 | 0.5774 | 0 | 0.3333 | 0.5000 | 0.5774 | 0 |
| `stationary` | 1.0000 | 1.0000 | 1.0000 | 0 | 1.0000 | 1.0000 | 1.0000 | 0 |
| `crowded` | 1.0000 | 1.0000 | 1.0000 | 0 | 1.0000 | 1.0000 | 1.0000 | 0 |
| `camera_movement` | 0.3833 | 0.6263 | 0.6752 | 0 | **0.4667** | **0.6596** | **0.7015** | 0 |
| `low_light` | 1.0000 | 1.0000 | 1.0000 | 0 | 1.0000 | 1.0000 | 1.0000 | 0 |

### Diagnostic Observations
- In `moving_vehicles` (`FN=60`, `IDSW=0`), the `person` target was tracked across all 30 frames while the small pasted `110x110` forklift crops were missed by the detector (`FN=60`), confirming that tracking continuity is bounded by upstream detector recall on small/synthetic-background vehicles.
- In `camera_movement`, both trackers experienced missed detections (`FN=29`) under rapid panning, with BoT-SORT GMC recovering higher MOTA (`0.4667` vs `0.3833`).
