#!/usr/bin/env python3
"""
live_tester.py
Local Phase 4 visual testing interface (standalone FastAPI + embedded HTML/JS viewer).
Runs independently on port 8010 without modifying the main Agni Map website frontend.

Supports:
- Loading a local video file or webcam index
- Live pose, tracking ID, activity, confidence, and safety zone overlays
- Live safety-event feed and processing status
- Exporting structured event logs (JSON)
"""

import argparse
import base64
import threading
import time
from pathlib import Path
import cv2
import yaml
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, JSONResponse
import uvicorn

from activity import (
    ActivityManager,
    ActivityVisualizer,
    Phase4ActivityClassifier,
    Phase4PoseEstimator,
    TemporalAnalyzer,
    ZoneAnalyzer,
)
from events import EventManager, SafetyEventGenerator
from tracking import ByteTrackTracker, TrackManager, TrajectoryManager

BASE_DIR = Path(__file__).resolve().parent.parent


class Phase4LocalRunner:
    def __init__(self, source: str, camera_id: str = "CAM_001") -> None:
        self.source = source
        self.camera_id = camera_id
        tcfg = yaml.safe_load((BASE_DIR / "tracking" / "config.yaml").read_text())
        acfg = yaml.safe_load((BASE_DIR / "configs" / "phase4_activity_config.yaml").read_text())
        zcfg = yaml.safe_load((BASE_DIR / "configs" / "phase4_zones_config.yaml").read_text())

        self.tracker = ByteTrackTracker(
            weights_path=str(BASE_DIR / tcfg["detector"]["weights_path"]),
            conf=tcfg["detector"]["confidence_threshold"],
            device=tcfg["detector"]["device"],
            tracker_params=tcfg["tracker"]["bytetrack"],
        )
        self.track_mgr = TrackManager(
            TrajectoryManager(
                max_history=tcfg["trajectory"]["max_history"],
                stationary_speed_px_thresh=tcfg["trajectory"]["stationary_speed_px_thresh"],
                stationary_duration_sec=acfg["thresholds"]["stationary_duration_sec"],
            ),
            lost_grace_frames=tcfg["track_lifecycle"]["lost_grace_frames"],
            zones=zcfg["zones"],
        )
        self.act_mgr = ActivityManager(
            pose_estimator=Phase4PoseEstimator(
                weights_path=str(BASE_DIR / acfg["pose"]["weights_path"]),
                conf=acfg["pose"]["confidence_threshold"],
                device=acfg["pose"]["device"],
            ),
            temporal_analyzer=TemporalAnalyzer(
                window_frames=acfg["temporal"]["window_frames"],
                min_frames=acfg["temporal"]["min_frames_for_decision"],
                smoothing_window=acfg["temporal"]["smoothing_window"],
                min_keypoint_conf=acfg["pose"]["min_keypoint_conf"],
            ),
            classifier=Phase4ActivityClassifier(
                thresholds=acfg["thresholds"],
                conf_threshold=acfg["temporal"]["confidence_threshold"],
            ),
            zone_analyzer=ZoneAnalyzer(
                zones=zcfg["zones"],
                machinery_proximity_px=acfg["thresholds"]["machinery_proximity_px"],
            ),
            machinery_classes=set(acfg["safety_events"]["machinery_classes"]),
            carryable_classes=set(acfg["safety_events"]["carryable_classes"]),
        )
        self.ev_gen = SafetyEventGenerator(
            cooldown_sec=acfg["safety_events"]["cooldown_sec"],
            evidence_dir=BASE_DIR / acfg["safety_events"]["evidence_dir"],
            retention_hours=acfg["safety_events"]["evidence_retention_hours"],
        )
        self.ev_mgr = EventManager()
        self.latest_frame_b64 = ""
        self.latest_state: dict = {"status": "IDLE", "fps": 0.0, "observations": []}
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self):
        if self._thread and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def stop(self):
        self._stop.set()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=2.0)
        self.latest_state["status"] = "STOPPED"

    def _loop(self):
        src = int(self.source) if self.source.isdigit() else self.source
        cap = cv2.VideoCapture(src)
        if not cap.isOpened():
            self.latest_state["status"] = f"ERROR: cannot open {self.source}"
            return
        self.latest_state["status"] = "RUNNING"
        while not self._stop.is_set():
            ok, frame = cap.read()
            if not ok:
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                ok, frame = cap.read()
                if not ok:
                    break
            t0 = time.perf_counter()
            now = time.time()
            raw_tracks = self.tracker.update(frame)
            trk_state = self.track_mgr.update(self.camera_id, raw_tracks, frame.shape, timestamp=now)
            act_state = self.act_mgr.process_frame(self.camera_id, frame, trk_state, timestamp=now)
            vis = ActivityVisualizer.draw(frame, act_state)
            evs = self.ev_gen.generate(act_state, vis)
            self.ev_mgr.add_events(evs)
            if evs:
                vis = ActivityVisualizer.draw(frame, act_state, evs)
            lat_ms = (time.perf_counter() - t0) * 1000.0
            _, buf = cv2.imencode(".jpg", vis, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
            self.latest_frame_b64 = base64.b64encode(buf.tobytes()).decode("ascii")
            self.latest_state = {
                "status": "RUNNING",
                "camera_id": self.camera_id,
                "fps": round(1000.0 / max(1.0, lat_ms), 1),
                "latency_ms": round(lat_ms, 1),
                "observations": [
                    {
                        "label": o["object_label"],
                        "activity": o["activity"],
                        "confidence": o["confidence"],
                        "zone": o["zone_id"],
                    }
                    for o in act_state["observations"]
                ],
            }
            time.sleep(0.05)
        cap.release()


def create_tester_app(source: str, camera_id: str = "CAM_001") -> FastAPI:
    app = FastAPI(title="Agni Vision Phase 4 — Local Activity & Safety Tester")
    runner = Phase4LocalRunner(source=source, camera_id=camera_id)

    @app.get("/", response_class=HTMLResponse)
    def index():
        return """<!doctype html>
<html><head><title>Agni Phase 4 Local Tester</title>
<style>body{font-family:sans-serif;background:#0f172a;color:#e2e8f0;margin:20px;}
.grid{display:grid;grid-template-columns:2fr 1fr;gap:16px;}
.card{background:#1e293b;padding:14px;border-radius:8px;border:1px solid #334155;}
button{padding:8px 12px;margin-right:8px;cursor:pointer;}</style></head>
<body><h2>Agni Map Phase 4 — Local Activity & Safety Testing Interface</h2>
<div style="margin-bottom:12px;">
<button onclick="fetch('/start',{method:'POST'})">Start</button>
<button onclick="fetch('/stop',{method:'POST'})">Stop</button>
<button onclick="window.open('/export')">Export Event Logs</button>
<span id="status"></span></div>
<div class="grid">
<div class="card"><img id="feed" style="width:100%;background:#000;" /></div>
<div class="card"><h3>Live Activities & Safety Events</h3><pre id="obs" style="font-size:12px;white-space:pre-wrap;"></pre>
<hr/><h4>Event Feed</h4><div id="events" style="font-size:12px;max-height:300px;overflow:auto;"></div></div>
</div>
<script>
setInterval(async()=>{
  const r=await fetch('/state'); const d=await r.json();
  document.getElementById('status').innerText=d.state.status+' | FPS: '+(d.state.fps||0);
  if(d.frame_b64) document.getElementById('feed').src='data:image/jpeg;base64,'+d.frame_b64;
  document.getElementById('obs').innerText=JSON.stringify(d.state.observations,null,2);
  document.getElementById('events').innerHTML=d.events.map(e=>`<div><b>[${e.severity}]</b> ${e.event_type}: ${e.description}</div>`).join('');
},500);
</script></body></html>"""

    @app.post("/start")
    def start():
        runner.start()
        return {"status": "started"}

    @app.post("/stop")
    def stop():
        runner.stop()
        return {"status": "stopped"}

    @app.get("/state")
    def state():
        return {"state": runner.latest_state, "frame_b64": runner.latest_frame_b64, "events": runner.ev_mgr.list_events(30)}

    @app.get("/export")
    def export_logs():
        out = runner.ev_mgr.export_json(BASE_DIR / "logs" / "phase4_exported_events.json")
        return JSONResponse({"exported_to": str(out), "count": len(runner.ev_mgr.list_events(1000))})

    return app


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", default="runs/phase3_tracking/real_cctv_video5.mp4")
    parser.add_argument("--camera-id", default="CAM_001")
    parser.add_argument("--port", type=int, default=8010)
    args = parser.parse_args()
    uvicorn.run(create_tester_app(args.source, args.camera_id), host="127.0.0.1", port=args.port)
