#!/usr/bin/env python3
"""
generate_demo_video.py
Builds a short test clip from real validation images in ../agni-vision-data,
runs the full Agni Map FrameProcessor (detection + PPE + ByteTrack + Pose + Zone/Proximity),
and writes reports/agni_demo_annotated.mp4 plus latency/GPU benchmarks.
"""

import json
from pathlib import Path
import cv2
import numpy as np
import yaml

from backend.core.event_engine import FactoryIntelligenceEngine
from backend.core.frame_processor import FrameProcessor
from backend.models.activity_classifier import ActivityClassifier
from backend.models.object_detector import ObjectDetector
from backend.models.pose_estimator import PoseEstimator
from backend.models.ppe_detector import PPEDetector
from backend.monitoring.occupancy_monitor import OccupancyMonitor
from backend.monitoring.ppe_monitor import PPEMonitor
from backend.monitoring.proximity_monitor import ProximityMonitor
from backend.monitoring.zone_monitor import ZoneMonitor
from backend.tracking.tracker import MultiObjectTracker
from backend.utils.image_utils import draw_overlays

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_ROOT = (BASE_DIR.parent / "agni-vision-data").resolve()


def main():
    det_cfg = yaml.safe_load((BASE_DIR / "config" / "detection_config.yaml").read_text())
    zon_cfg = yaml.safe_load((BASE_DIR / "config" / "zones_config.yaml").read_text())

    fp = FrameProcessor(
        detector=ObjectDetector(str(BASE_DIR / det_cfg["detection"]["weights_path"])),
        ppe_detector=PPEDetector(str(BASE_DIR / det_cfg["ppe"]["weights_path"])),
        pose_estimator=PoseEstimator(str(BASE_DIR / "model_weights" / "pose" / "yolo11n-pose.pt")),
        activity_classifier=ActivityClassifier(),
        tracker=MultiObjectTracker(),
        ppe_monitor=PPEMonitor(),
        zone_monitor=ZoneMonitor(zon_cfg.get("zones", [])),
        occupancy_monitor=OccupancyMonitor(),
        proximity_monitor=ProximityMonitor(),
        event_engine=FactoryIntelligenceEngine(BASE_DIR / "logs" / "evidence"),
    )

    # Gather real validation images (forklift + PPE + people)
    img_dirs = [
        DATA_ROOT / "datasets" / "processed" / "detection" / "hf_forklift_detection" / "images",
        DATA_ROOT / "datasets" / "processed" / "ppe" / "hf_hard_hat_detection" / "images",
    ]
    sample_imgs = []
    for d in img_dirs:
        if d.exists():
            sample_imgs.extend(sorted(d.glob("*.jpg"))[:6])

    out_video = BASE_DIR / "reports" / "agni_demo_annotated.mp4"
    out_video.parent.mkdir(parents=True, exist_ok=True)
    w, h = 640, 480
    writer = cv2.VideoWriter(str(out_video), cv2.VideoWriter_fourcc(*"mp4v"), 6.0, (w, h))

    latencies = []
    total_events = 0
    for img_path in sample_imgs:
        raw = cv2.imread(str(img_path))
        if raw is None:
            continue
        frame = cv2.resize(raw, (w, h))
        # Repeat each scene 4 frames so ByteTrack + temporal buffer stabilize
        for _ in range(4):
            res = fp.process(frame, camera_id="CAM01", zone_default="FURNACE_ROOM", use_tracking=True)
            if res is None:
                continue
            latencies.append(res["latency_ms"])
            total_events += len(res["new_events"])
            annotated = draw_overlays(frame, res["detections"], res["tracks"], res["zones"])
            writer.write(annotated)

    writer.release()
    bench = {
        "frames_rendered": len(latencies),
        "avg_latency_ms": round(float(np.mean(latencies)), 2) if latencies else 0.0,
        "avg_fps": round(1000.0 / float(np.mean(latencies)), 2) if latencies else 0.0,
        "events_generated": total_events,
        "video_path": str(out_video),
    }
    (BASE_DIR / "reports" / "demo_benchmark.json").write_text(json.dumps(bench, indent=2))
    print(json.dumps(bench, indent=2))


if __name__ == "__main__":
    main()
