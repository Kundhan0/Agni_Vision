from pathlib import Path
import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from spatial import (
    BlueprintManager,
    CameraCalibrationManager,
    CameraCoverageAnalyzer,
    CoordinateMapper,
    FloorManager,
    HomographyTransform,
    SpatialEventGenerator,
    SpatialTracker,
    SpatialZoneManager,
)
from spatial.live_blueprint_app import create_blueprint_app


def test_blueprint_loading_and_scaling(tmp_path):
    base = Path(__file__).resolve().parent.parent
    bp = BlueprintManager(base_dir=base)
    entry = bp.load_blueprint("F1", "assets/sample_factory_blueprint.png", width_meters=60.0, height_meters=40.0)
    assert entry["width_px"] == 1200 and entry["height_px"] == 800
    assert bp.px_to_meters("F1", 600, 400) == (30.0, 20.0)
    assert bp.meters_to_px("F1", 30.0, 20.0) == (600.0, 400.0)

    # Unsupported extension error handling
    bad = tmp_path / "plan.xyz"
    bad.write_text("dummy")
    with pytest.raises(ValueError):
        bp.load_blueprint("BAD", bad)


def test_calibration_failure_and_uncalibrated_camera():
    with pytest.raises(ValueError):
        HomographyTransform.fit([[0, 0], [1, 1]], [[0, 0], [1, 1]])

    # Collinear points must fail cleanly
    with pytest.raises(ValueError):
        HomographyTransform.fit([[0, 0], [10, 0], [20, 0], [30, 0]], [[0, 0], [10, 0], [20, 0], [30, 0]])

    bp = BlueprintManager()
    cal = CameraCalibrationManager()
    cal.calibrate_camera("UNCAL_CAM", "F1", [0, 0], 4.0, 0.0, 75.0, [640, 480], [], [])
    mapper = CoordinateMapper(cal, bp)
    res = mapper.map_observation("UNCAL_CAM", 1, "person", [100, 100, 150, 250])
    assert res["calibrated"] is False
    assert res["blueprint_x"] is None
    assert res["mapping_status"] == "UNCALIBRATED"


def test_multicamera_overlap_and_spatial_queries():
    base = Path(__file__).resolve().parent.parent
    bp_mgr = BlueprintManager(base_dir=base)
    fl_mgr = FloorManager(bp_mgr, base_dir=base)
    fl_mgr.load_from_yaml("configs/phase5_blueprint_config.yaml")
    cal_mgr = CameraCalibrationManager(base_dir=base)
    cal_mgr.load_from_yaml("configs/phase5_camera_calibration.yaml")
    zone_mgr = SpatialZoneManager()
    zone_mgr.load_from_yaml("configs/phase5_spatial_zones.yaml", base_dir=base)

    # Worker inside restricted zone, forklift inside pedestrian zone
    assert zone_mgr.is_worker_in_restricted_zone("BLDG_A_F1", 950, 200)["zone_id"] == "ZONE_FURNACE_RESTRICTED"
    assert zone_mgr.is_forklift_in_pedestrian_zone("BLDG_A_F1", 300, 650)["zone_id"] == "ZONE_WORKER_WALKWAY"

    # Overlapping cameras must preserve camera-local IDs and flag UNCERTAIN_OVERLAP
    mapper = CoordinateMapper(cal_mgr, bp_mgr)
    tracker = SpatialTracker(mapper, overlap_radius_px=80.0)
    obs = tracker.aggregate_multi_camera({
        "CAM_001": [{"camera_id": "CAM_001", "track_id": 1, "object_label": "PERSON_001", "object_class": "person", "floor_id": "BLDG_A_F1", "blueprint_x": 700.0, "blueprint_y": 250.0}],
        "CAM_002": [{"camera_id": "CAM_002", "track_id": 4, "object_label": "PERSON_004", "object_class": "person", "floor_id": "BLDG_A_F1", "blueprint_x": 720.0, "blueprint_y": 260.0}],
    })
    assert len(obs["observations"]) == 2
    assert len(obs["uncertain_cross_camera_overlaps"]) == 1
    assert obs["uncertain_cross_camera_overlaps"][0]["status"] == "UNCERTAIN_OVERLAP"


def test_live_blueprint_app_and_save_screenshot():
    base = Path(__file__).resolve().parent.parent
    app = create_blueprint_app()
    with TestClient(app) as client:
        assert client.get("/").status_code == 200
        r_img = client.get("/api/blueprint/render?floor_id=BLDG_A_F1")
        assert r_img.status_code == 200
        assert r_img.headers["content-type"] == "image/png"
        # Save genuine rendered blueprint screenshot artifact
        out_png = base / "reports" / "phase5_blueprint_ui_screenshot.png"
        out_png.write_bytes(r_img.content)

        r_ins = client.get("/api/spatial/inspect?camera_id=CAM_001&u=320&v=290")
        assert r_ins.status_code == 200
        assert r_ins.json()["mapped"]["calibrated"] is True
