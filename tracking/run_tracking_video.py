#!/usr/bin/env python3
"""
run_tracking_video.py
Video inference & multi-stream tracking CLI using ByteTrack or BoT-SORT,
supporting GPU/CPU fallback, configurable inference FPS, and frame skipping.
"""

import argparse
import json
import time
from pathlib import Path
import cv2
import yaml
from tracking import (
    BoTSORTTracker,
    ByteTrackTracker,
    TrackManager,
    TrackVisualizer,
    TrackingEventGenerator,
    TrajectoryManager,
)


def build_tracker(algo: str, cfg: dict):
    dcfg = cfg["detector"]
    tcfg = cfg["tracker"]
    cls = ByteTrackTracker if algo == "bytetrack" else BoTSORTTracker
    return cls(
        weights_path=dcfg["weights_path"],
        conf=dcfg["confidence_threshold"],
        iou=dcfg["iou_threshold"],
        imgsz=dcfg["imgsz"],
        device=dcfg["device"],
        tracker_params=tcfg.get(algo, {}),
    )


def process_video(
    video_path: str,
    camera_id: str,
    algo: str,
    cfg: dict,
    out_video: str | None = None,
    frame_skip: int = 1,
    max_frames: int | None = None,
) -> dict:
    tracker = build_tracker(algo, cfg)
    traj_mgr = TrajectoryManager(
        max_history=cfg["trajectory"]["max_history"],
        stationary_speed_px_thresh=cfg["trajectory"]["stationary_speed_px_thresh"],
        stationary_duration_sec=cfg["trajectory"]["stationary_duration_sec"],
    )
    track_mgr = TrackManager(
        trajectory_manager=traj_mgr,
        lost_grace_frames=cfg["track_lifecycle"]["lost_grace_frames"],
        zones=cfg.get("zones", []),
    )
    ev_gen = TrackingEventGenerator(cooldown_sec=cfg["events"]["cooldown_sec"])

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Unable to open video: {video_path}")
    fps_in = cap.get(cv2.CAP_PROP_FPS) or 25.0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    writer = None
    if out_video:
        Path(out_video).parent.mkdir(parents=True, exist_ok=True)
        writer = cv2.VideoWriter(out_video, cv2.VideoWriter_fourcc(*"mp4v"), max(1.0, fps_in / frame_skip), (w, h))

    frame_idx = 0
    processed = 0
    latencies = []
    all_events = []
    unique_ids = set()

    tracked_names = set(cfg["track_lifecycle"].get("tracked_classes", []))
    allowed_cids = [cid for cid, name in tracker.names.items() if name in tracked_names] or None

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame_idx += 1
        if (frame_idx - 1) % max(1, frame_skip) != 0:
            continue

        t0 = time.perf_counter()
        raw_tracks = tracker.update(frame, classes=allowed_cids)
        state = track_mgr.update(camera_id, raw_tracks, frame.shape, timestamp=time.time())
        events = ev_gen.generate(state)
        lat_ms = (time.perf_counter() - t0) * 1000.0

        latencies.append(lat_ms)
        all_events.extend(events)
        for t in state["active_tracks"]:
            unique_ids.add((t["class_name"], t["track_id"]))

        if writer is not None:
            vis = TrackVisualizer.draw(frame, state, cfg.get("zones", []))
            writer.write(vis)

        processed += 1
        if max_frames and processed >= max_frames:
            break

    cap.release()
    if writer is not None:
        writer.release()

    avg_lat = sum(latencies) / max(1, len(latencies))
    return {
        "camera_id": camera_id,
        "algorithm": algo,
        "device": tracker.device,
        "frames_processed": processed,
        "avg_latency_ms": round(avg_lat, 2),
        "avg_fps": round(1000.0 / max(0.1, avg_lat), 2),
        "unique_tracks": len(unique_ids),
        "events_count": len(all_events),
        "sample_events": all_events[:10],
        "output_video": out_video,
    }


def main():
    parser = argparse.ArgumentParser(description="Agni Map Phase 3 Tracking Video Inference")
    parser.add_argument("--source", required=True)
    parser.add_argument("--camera-id", default="CAM_001")
    parser.add_argument("--algo", default="bytetrack", choices=["bytetrack", "botsort"])
    parser.add_argument("--config", default="tracking/config.yaml")
    parser.add_argument("--out", default="runs/phase3_tracking/tracked_output.mp4")
    parser.add_argument("--frame-skip", type=int, default=1)
    parser.add_argument("--max-frames", type=int, default=None)
    args = parser.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text())
    res = process_video(
        video_path=args.source,
        camera_id=args.camera_id,
        algo=args.algo,
        cfg=cfg,
        out_video=args.out,
        frame_skip=args.frame_skip,
        max_frames=args.max_frames,
    )
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
