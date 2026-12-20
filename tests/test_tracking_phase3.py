from pathlib import Path
import numpy as np
import yaml
from tracking import (
    BoTSORTTracker,
    ByteTrackTracker,
    TrackManager,
    TrackVisualizer,
    TrackingEventGenerator,
    TrajectoryManager,
)


def test_track_manager_lifecycle_occlusion_and_events():
    traj = TrajectoryManager(max_history=20, stationary_speed_px_thresh=2.0, stationary_duration_sec=0.1)
    zones = [{"zone_id": "Z1", "camera_id": "CAM_001", "polygon": [[0.1, 0.1], [0.9, 0.1], [0.9, 0.9], [0.1, 0.9]]}]
    tm = TrackManager(trajectory_manager=traj, lost_grace_frames=2, zones=zones)
    ev = TrackingEventGenerator(cooldown_sec=0.0)

    # Frame 1: person + moving forklift enter
    raw1 = [
        {"track_id": 1, "class_id": 0, "class_name": "person", "confidence": 0.92, "bbox": [100.0, 100.0, 160.0, 260.0]},
        {"track_id": 2, "class_id": 7, "class_name": "forklift", "confidence": 0.89, "bbox": [200.0, 200.0, 320.0, 340.0]},
    ]
    st1 = tm.update("CAM_001", raw1, (480, 640), timestamp=100.0)
    assert st1["zone_people_counts"]["Z1"] == 1
    evs1 = ev.generate(st1)
    types1 = {e["event_type"] for e in evs1}
    assert "PERSON_ENTERED" in types1
    assert "VEHICLE_DETECTED" in types1

    # Frame 2: person missed (temporary occlusion) -> LOST
    raw2 = [{"track_id": 2, "class_id": 7, "class_name": "forklift", "confidence": 0.90, "bbox": [220.0, 200.0, 340.0, 340.0]}]
    st2 = tm.update("CAM_001", raw2, (480, 640), timestamp=100.1)
    evs2 = ev.generate(st2)
    assert any(e["event_type"] == "OBJECT_TRACK_LOST" for e in evs2)
    assert any(e["event_type"] == "FORKLIFT_MOVEMENT" for e in evs2)

    # Frame 3: person reappears -> OBJECT_REAPPEARED
    raw3 = [
        {"track_id": 1, "class_id": 0, "class_name": "person", "confidence": 0.91, "bbox": [100.5, 100.0, 160.5, 260.0]},
        {"track_id": 2, "class_id": 7, "class_name": "forklift", "confidence": 0.90, "bbox": [230.0, 200.0, 350.0, 340.0]},
    ]
    st3 = tm.update("CAM_001", raw3, (480, 640), timestamp=100.25)
    evs3 = ev.generate(st3)
    types3 = {e["event_type"] for e in evs3}
    assert "OBJECT_REAPPEARED" in types3
    assert "WORKER_STATIONARY" in types3
    # Ensure stationary event does NOT claim injury/danger
    stat_ev = [e for e in evs3 if e["event_type"] == "WORKER_STATIONARY"][0]
    assert "not a danger/injury determination" in stat_ev["note"]

    # Visualizer produces valid BGR frame
    vis = TrackVisualizer.draw(np.zeros((480, 640, 3), dtype=np.uint8), st3, zones)
    assert vis.shape == (480, 640, 3)


def test_bytetrack_and_botsort_integration_multicamera():
    base = Path(__file__).resolve().parent.parent
    cfg = yaml.safe_load((base / "tracking" / "config.yaml").read_text())
    bt_cam1 = ByteTrackTracker(weights_path=str(base / cfg["detector"]["weights_path"]), conf=0.3)
    bs_cam2 = BoTSORTTracker(weights_path=str(base / cfg["detector"]["weights_path"]), conf=0.3)

    img = np.zeros((480, 640, 3), dtype=np.uint8)
    assert isinstance(bt_cam1.update(img), list)
    assert isinstance(bs_cam2.update(img), list)
