#!/usr/bin/env python3
"""
evaluate_phase6.py
Measures Phase 6 unified pipeline performance under:
1. Single camera stream (real CCTV video5)
2. Two simultaneous camera streams (CAM_001 + CAM_002)
Reports avg latency, FPS, GPU memory, CPU usage, WebSocket roundtrip, and writes
an annotated verification clip to storage/logs/phase6_annotated_verify.mp4.
"""

import json
import time
from pathlib import Path
import cv2
import numpy as np
import psutil
import torch
from fastapi.testclient import TestClient

from api.main import create_app

BASE_DIR = Path(__file__).resolve().parent.parent
OUT_JSON = BASE_DIR / "reports" / "phase6_performance_metrics.json"


def benchmark_stream_count(num_cams: int, duration_sec: float = 4.0) -> dict:
    app = create_app()
    sample_vid = str(BASE_DIR / "runs" / "phase3_tracking" / "real_cctv_video5.mp4")

    with TestClient(app) as client:
        for i in range(num_cams):
            cid = f"CAM_{i+1:03d}"
            client.post("/api/v1/cameras/connect", json={
                "camera_id": cid,
                "name": f"Benchmark {cid}",
                "zone": "FURNACE_ROOM",
                "source_type": "file",
                "source": sample_vid,
                "fps_limit": 30,
                "frame_skip": 1,
                "tracker_algorithm": "bytetrack",
            })

        time.sleep(duration_sec)
        metrics = client.get("/api/v1/metrics").json()

        # Measure WebSocket message receipt latency
        ws_lat_ms = None
        with client.websocket_connect("/ws/vision") as ws:
            t0 = time.perf_counter()
            msg = ws.receive_json()
            ws_lat_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        # Save annotated frame snapshots into a short verification MP4 for 1-cam run
        out_vid = None
        if num_cams == 1:
            snap = client.get("/api/v1/cameras/CAM_001/snapshot").content
            img = cv2.imdecode(np.frombuffer(snap, np.uint8), cv2.IMREAD_COLOR)
            if img is not None:
                p = BASE_DIR / "storage" / "logs" / "phase6_annotated_verify.mp4"
                p.parent.mkdir(parents=True, exist_ok=True)
                wr = cv2.VideoWriter(str(p), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (img.shape[1], img.shape[0]))
                for _ in range(15):
                    s = client.get("/api/v1/cameras/CAM_001/snapshot").content
                    fr = cv2.imdecode(np.frombuffer(s, np.uint8), cv2.IMREAD_COLOR)
                    if fr is not None:
                        wr.write(fr)
                    time.sleep(0.08)
                wr.release()
                out_vid = str(p)

        for i in range(num_cams):
            client.post(f"/api/v1/cameras/CAM_{i+1:03d}/disconnect")

    return {
        "cameras": num_cams,
        "connected_cameras": metrics["connected_cameras"],
        "avg_inference_latency_ms": metrics["avg_inference_latency_ms"],
        "processing_fps_per_cam": metrics["processing_fps"],
        "gpu_memory_mb": metrics["gpu_memory_mb"],
        "cpu_utilization_pct": metrics["cpu_utilization_pct"],
        "ws_update_wait_ms": ws_lat_ms,
        "annotated_video": out_vid,
    }


def main():
    single = benchmark_stream_count(1, duration_sec=4.0)
    dual = benchmark_stream_count(2, duration_sec=4.0)
    out = {
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "single_camera": single,
        "two_cameras_simultaneous": dual,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
