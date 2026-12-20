from pathlib import Path
import numpy as np
import pytest
import yaml
from activity import (
    ActivityManager,
    ActivityVisualizer,
    Phase4ActivityClassifier,
    TemporalAnalyzer,
    ZoneAnalyzer,
)
from activity.live_tester import create_tester_app
from events import EventManager, SafetyEventGenerator
from fastapi.testclient import TestClient


def test_single_frame_rejection_and_uncertain_fallback():
    ta = TemporalAnalyzer(window_frames=12, min_frames=6)
    clf = Phase4ActivityClassifier({"walking_speed_px": 2.5}, conf_threshold=0.60)
    stats = ta.update("CAM_A", 1, [100, 100, 150, 260], speed_px=0.2, timestamp=1.0, pose=None)
    assert stats["window_ready"] is False
    act, conf = clf.classify(stats, {"restricted": False, "zone_type": "general"}, False, 0.0)
    assert act == "uncertain"
    assert conf < 0.60


def test_camera_state_isolation_and_occlusion_handling():
    ta = TemporalAnalyzer(window_frames=12, min_frames=6)
    for i in range(6):
        ta.update("CAM_A", 1, [100 + i * 5, 100, 150 + i * 5, 260], speed_px=5.0, timestamp=float(i))
    # CAM_B with same track_id=1 must NOT inherit CAM_A's temporal window
    st_b = ta.update("CAM_B", 1, [200, 100, 250, 260], speed_px=0.1, timestamp=1.0)
    assert st_b["frames_observed"] == 1
    assert st_b["window_ready"] is False


def test_safety_events_fall_guardrail_and_access_control(tmp_path):
    gen = SafetyEventGenerator(cooldown_sec=5.0, evidence_dir=tmp_path)
    mgr = EventManager(authorized_roles={"safety_supervisor"})

    # Stationary worker alone must NOT trigger POSSIBLE_FALL_DETECTED
    evs_stat = gen.generate({
        "camera_id": "CAM_001",
        "timestamp": 100.0,
        "observations": [{
            "track_id": 5, "object_label": "PERSON_005", "zone_id": "WORKER_CORRIDOR_01",
            "zone_restricted": False, "zone_authorized": True, "activity": "stationary_extended",
            "confidence": 0.80, "near_machinery": False, "stationary_duration_sec": 20.0,
            "temporal_stats": {"window_ready": True},
        }],
        "zone_summary": [],
        "ppe_tracks": [],
    }, annotated_frame=np.zeros((240, 320, 3), dtype=np.uint8))
    assert len(evs_stat) == 1
    assert evs_stat[0]["event_type"] == "WORKER_STATIONARY_TOO_LONG"
    assert evs_stat[0]["severity"] == "REVIEW_REQUIRED"

    # Possible fall explicitly requires human supervisor verification
    evs_fall = gen.generate({
        "camera_id": "CAM_001",
        "timestamp": 101.0,
        "observations": [{
            "track_id": 6, "object_label": "PERSON_006", "zone_id": "GENERAL_FLOOR",
            "zone_restricted": False, "zone_authorized": True, "activity": "possible_fall",
            "confidence": 0.82, "near_machinery": False, "stationary_duration_sec": 0.0,
            "temporal_stats": {"window_ready": True},
        }],
        "zone_summary": [],
        "ppe_tracks": [],
    })
    assert evs_fall[0]["event_type"] == "POSSIBLE_FALL_DETECTED"
    assert "not a medical diagnosis" in evs_fall[0]["description"]

    mgr.add_events(evs_stat + evs_fall)
    with pytest.raises(PermissionError):
        mgr.export_json(tmp_path / "unauth.json", reviewer_role="guest")
    out = mgr.export_json(tmp_path / "auth.json", reviewer_role="safety_supervisor")
    assert out.exists()


def test_local_tester_app_routes():
    app = create_tester_app(source="runs/phase3_tracking/real_cctv_video5.mp4", camera_id="CAM_001")
    with TestClient(app) as client:
        assert client.get("/").status_code == 200
        assert client.get("/state").status_code == 200
        assert client.get("/export").status_code == 200
