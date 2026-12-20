from backend.tracking.tracker import MultiObjectTracker
from backend.monitoring.zone_monitor import ZoneMonitor
from backend.monitoring.proximity_monitor import ProximityMonitor


def test_tracking_lifecycle_and_zones():
    tracker = MultiObjectTracker(lost_timeout_frames=3)
    zm = ZoneMonitor([{
        "zone_id": "FURNACE_ROOM",
        "name": "Furnace",
        "camera_id": "CAM01",
        "restricted": True,
        "max_occupancy": 1,
        "authorized_tokens": [],
        "polygon": [[0.5, 0.2], [0.95, 0.2], [0.95, 0.9], [0.5, 0.9]],
    }])
    pm = ProximityMonitor(danger_px=100.0, warning_px=180.0)

    dets_f1 = [
        {"class_name": "person", "confidence": 0.9, "track_id": 1, "bbox": {"x1": 400, "y1": 200, "x2": 460, "y2": 360}},
        {"class_name": "forklift", "confidence": 0.85, "track_id": None, "bbox": {"x1": 430, "y1": 220, "x2": 520, "y2": 360}},
    ]
    people, life1 = tracker.process_detections("CAM01", dets_f1)
    assert len(people) == 1
    assert 1 in life1["entered"]

    occ, z_alerts, _ = zm.evaluate("CAM01", people, 640, 480)
    assert occ["FURNACE_ROOM"] == 1
    assert any(a["event_type"] == "RESTRICTED_ZONE_ENTRY" for a in z_alerts)

    p_alerts = pm.evaluate(people, dets_f1)
    assert any(a["event_type"] == "PROXIMITY_DANGER" for a in p_alerts)

    # Simulate track loss & reacquisition
    tracker.process_detections("CAM01", [])
    people_re, life_re = tracker.process_detections("CAM01", dets_f1)
    assert len(people_re) == 1
    assert 1 in life_re["reacquired"]
