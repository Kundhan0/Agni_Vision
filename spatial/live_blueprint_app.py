#!/usr/bin/env python3
"""
live_blueprint_app.py
Standalone Phase 5 Local Blueprint Visualization & Coordinate Inspector UI (port 8020).
Independent of the main Agni Map website frontend.
"""

import argparse
import base64
from pathlib import Path
import cv2
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import HTMLResponse
import uvicorn

from spatial import (
    BlueprintManager,
    CameraCalibrationManager,
    CameraCoverageAnalyzer,
    CoordinateMapper,
    FloorManager,
    SpatialEventGenerator,
    SpatialTracker,
    SpatialVisualizer,
    SpatialZoneManager,
)

BASE_DIR = Path(__file__).resolve().parent.parent


def create_blueprint_app() -> FastAPI:
    app = FastAPI(title="Agni Vision Phase 5 — Standalone Blueprint Spatial Interface")

    bp_mgr = BlueprintManager(base_dir=BASE_DIR)
    fl_mgr = FloorManager(bp_mgr, base_dir=BASE_DIR)
    fl_mgr.load_from_yaml("configs/phase5_blueprint_config.yaml")

    cal_mgr = CameraCalibrationManager(base_dir=BASE_DIR)
    cal_mgr.load_from_yaml("configs/phase5_camera_calibration.yaml")

    zone_mgr = SpatialZoneManager()
    zone_mgr.load_from_yaml("configs/phase5_spatial_zones.yaml", base_dir=BASE_DIR)

    cov_mgr = CameraCoverageAnalyzer(cal_mgr)
    mapper = CoordinateMapper(cal_mgr, bp_mgr)
    sp_tracker = SpatialTracker(mapper)
    sp_ev_gen = SpatialEventGenerator(zone_mgr, cooldown_sec=0.0)

    # Seed with sample multi-camera synthetic spatial observations for interactive inspection
    sample_tracks_cam1 = {
        "camera_id": "CAM_001",
        "timestamp": 1000.0,
        "active_tracks": [
            {"track_id": 1, "object_label": "PERSON_001", "class_name": "person", "confidence": 0.91, "bbox": [210.0, 210.0, 260.0, 360.0]},
            {"track_id": 2, "object_label": "FORKLIFT_002", "class_name": "forklift", "confidence": 0.88, "bbox": [310.0, 250.0, 420.0, 410.0]},
            {"track_id": 3, "object_label": "MACHINERY_003", "class_name": "machinery", "confidence": 0.84, "bbox": [110.0, 150.0, 190.0, 250.0]},
        ],
    }
    sample_tracks_cam2 = {
        "camera_id": "CAM_002",
        "timestamp": 1000.0,
        "active_tracks": [
            {"track_id": 1, "object_label": "PERSON_001", "class_name": "person", "confidence": 0.89, "bbox": [300.0, 170.0, 350.0, 310.0]},
        ],
    }
    res1 = sp_tracker.update_from_tracks("CAM_001", sample_tracks_cam1)
    res2 = sp_tracker.update_from_tracks("CAM_002", sample_tracks_cam2)
    agg = sp_tracker.aggregate_multi_camera({"CAM_001": res1["observations"], "CAM_002": res2["observations"]})
    sample_events = sp_ev_gen.generate(agg["observations"])

    app.state.sp_state = {
        "bp_mgr": bp_mgr,
        "fl_mgr": fl_mgr,
        "cal_mgr": cal_mgr,
        "zone_mgr": zone_mgr,
        "cov_mgr": cov_mgr,
        "mapper": mapper,
        "observations": agg["observations"],
        "overlaps": agg["uncertain_cross_camera_overlaps"],
        "events": sample_events,
    }

    @app.get("/", response_class=HTMLResponse)
    def index():
        return """<!doctype html>
<html><head><title>Agni Phase 5 — Blueprint Spatial UI</title>
<style>
body{font-family:Inter,sans-serif;background:#0b1120;color:#e2e8f0;margin:18px;}
.layout{display:grid;grid-template-columns:2.2fr 1fr;gap:16px;}
.card{background:#111c33;border:1px solid #263554;border-radius:10px;padding:14px;}
select,input,button{background:#0b1120;color:#e2e8f0;border:1px solid #334155;padding:6px 10px;border-radius:6px;}
button{background:#f59e0b;color:#0b1120;font-weight:600;cursor:pointer;}
pre{font-size:12px;white-space:pre-wrap;background:#090f1d;padding:10px;border-radius:6px;}
</style></head>
<body>
<h2>Agni Map Phase 5 — Standalone Blueprint Spatial Intelligence (Synthetic Sample Floor)</h2>
<div class="layout">
  <div class="card">
    <img id="bp" src="/api/blueprint/render?floor_id=BLDG_A_F1" style="width:100%;border-radius:6px;" />
  </div>
  <div class="card">
    <h3>Camera & Coordinate Inspector</h3>
    <div>
      <label>Camera:</label>
      <select id="camSel" onchange="loadCam()"><option value="CAM_001">CAM_001</option><option value="CAM_002">CAM_002</option></select>
    </div>
    <div style="margin-top:10px;">
      u: <input id="u" type="number" value="320" style="width:70px"/>
      v: <input id="v" type="number" value="290" style="width:70px"/>
      <button onclick="inspectPt()">Map (u,v)</button>
    </div>
    <pre id="inspectOut">Click 'Map (u,v)' to inspect calibration projection.</pre>
    <h4>Camera Details</h4>
    <pre id="camOut"></pre>
    <h4>Recent Spatial Events</h4>
    <pre id="evOut"></pre>
  </div>
</div>
<script>
async function loadCam(){
  const cid = document.getElementById('camSel').value;
  const r = await fetch('/api/spatial/state?camera_id='+cid);
  const d = await r.json();
  document.getElementById('camOut').innerText = JSON.stringify({camera:d.camera, observations:d.observations}, null, 2);
  document.getElementById('evOut').innerText = JSON.stringify(d.events, null, 2);
}
async function inspectPt(){
  const cid = document.getElementById('camSel').value;
  const u = document.getElementById('u').value;
  const v = document.getElementById('v').value;
  const r = await fetch(`/api/spatial/inspect?camera_id=${cid}&u=${u}&v=${v}`);
  document.getElementById('inspectOut').innerText = JSON.stringify(await r.json(), null, 2);
}
loadCam();
</script></body></html>"""

    @app.get("/api/blueprint/render")
    def render_bp(floor_id: str = "BLDG_A_F1"):
        st = app.state.sp_state
        img = SpatialVisualizer.render_floor(
            floor_id=floor_id,
            blueprint_manager=st["bp_mgr"],
            calibration_manager=st["cal_mgr"],
            coverage_analyzer=st["cov_mgr"],
            zone_manager=st["zone_mgr"],
            observations=st["observations"],
            events=st["events"],
        )
        ok, buf = cv2.imencode(".png", img)
        if not ok:
            raise HTTPException(status_code=500, detail="Failed to encode blueprint")
        from fastapi.responses import Response
        return Response(content=buf.tobytes(), media_type="image/png")

    @app.get("/api/spatial/state")
    def spatial_state(camera_id: str | None = None):
        st = app.state.sp_state
        obs = [o for o in st["observations"] if not camera_id or o["camera_id"] == camera_id]
        cam = st["cal_mgr"].get_public_info(camera_id) if camera_id else st["cal_mgr"].list_cameras()
        return {"camera": cam, "observations": obs, "overlaps": st["overlaps"], "events": st["events"]}

    @app.get("/api/spatial/inspect")
    def inspect_coord(camera_id: str = Query(...), u: float = Query(...), v: float = Query(...)):
        st = app.state.sp_state
        mapped = st["mapper"].map_observation(
            camera_id=camera_id,
            track_id=0,
            class_name="inspector_probe",
            bbox=[u - 10, v - 20, u + 10, v],
        )
        zones = []
        if mapped.get("blueprint_x") is not None and mapped.get("floor_id"):
            zones = [z["zone_id"] for z in st["zone_mgr"].get_zones_for_point(mapped["floor_id"], mapped["blueprint_x"], mapped["blueprint_y"])]
        return {"mapped": mapped, "zones_at_point": zones}

    return app


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8020)
    args = parser.parse_args()
    uvicorn.run(create_blueprint_app(), host="127.0.0.1", port=args.port)
