#!/usr/bin/env python3
"""
evaluate_spatial_accuracy.py
Evaluates Phase 5 spatial zone classification accuracy, multi-camera overlap handling,
camera coverage queries, and spatial event generation.
"""

import json
from pathlib import Path
from spatial import (
    BlueprintManager,
    CameraCalibrationManager,
    CameraCoverageAnalyzer,
    CoordinateMapper,
    FloorManager,
    SpatialEventGenerator,
    SpatialTracker,
    SpatialZoneManager,
)

BASE_DIR = Path(__file__).resolve().parent.parent
OUT_JSON = BASE_DIR / "reports" / "phase5_spatial_accuracy_metrics.json"


def main():
    bp_mgr = BlueprintManager(base_dir=BASE_DIR)
    fl_mgr = FloorManager(bp_mgr, base_dir=BASE_DIR)
    fl_mgr.load_from_yaml("configs/phase5_blueprint_config.yaml")

    cal_mgr = CameraCalibrationManager(base_dir=BASE_DIR)
    cal_mgr.load_from_yaml("configs/phase5_camera_calibration.yaml")

    zone_mgr = SpatialZoneManager()
    zone_mgr.load_from_yaml("configs/phase5_spatial_zones.yaml", base_dir=BASE_DIR)
    cov_mgr = CameraCoverageAnalyzer(cal_mgr)
    mapper = CoordinateMapper(cal_mgr, bp_mgr)
    sp_tracker = SpatialTracker(mapper, overlap_radius_px=60.0)
    sp_ev = SpatialEventGenerator(zone_mgr, cooldown_sec=0.0)

    # Test 7 ground-truth blueprint points against expected zone IDs
    gt_zone_probes = [
        ([200, 200], "ZONE_MACHINERY_BAY"),
        ([600, 200], "ZONE_CHEMICAL_STORAGE"),
        ([960, 200], "ZONE_FURNACE_RESTRICTED"),
        ([400, 450], "ZONE_FORKLIFT_AISLE"),
        ([960, 450], "ZONE_ELECTRICAL_ROOM"),
        ([500, 650], "ZONE_WORKER_WALKWAY"),
        ([1040, 650], "ZONE_EMERGENCY_EXIT"),
    ]
    correct = 0
    for (bx, by), expected_zid in gt_zone_probes:
        hits = [z["zone_id"] for z in zone_mgr.get_zones_for_point("BLDG_A_F1", bx, by)]
        if expected_zid in hits:
            correct += 1

    # Multi-camera overlapping coverage & spatial query checks
    res1 = sp_tracker.update_from_tracks("CAM_001", {
        "camera_id": "CAM_001",
        "timestamp": 100.0,
        "active_tracks": [
            {"track_id": 1, "object_label": "PERSON_001", "class_name": "person", "confidence": 0.9, "bbox": [520, 150, 560, 310]},
            {"track_id": 2, "object_label": "FORKLIFT_002", "class_name": "forklift", "confidence": 0.88, "bbox": [250, 300, 350, 460]},
        ],
    })
    res2 = sp_tracker.update_from_tracks("CAM_002", {
        "camera_id": "CAM_002",
        "timestamp": 100.0,
        "active_tracks": [
            {"track_id": 1, "object_label": "PERSON_001", "class_name": "person", "confidence": 0.9, "bbox": [110, 140, 160, 300]},
        ],
    })
    agg = sp_tracker.aggregate_multi_camera({"CAM_001": res1["observations"], "CAM_002": res2["observations"]})
    evs = sp_ev.generate(agg["observations"])
    cams_furnace = cov_mgr.cameras_observing_point("BLDG_A_F1", 900, 200)

    out = {
        "zone_classification_accuracy": round(correct / len(gt_zone_probes), 4),
        "zone_probes_correct": correct,
        "zone_probes_total": len(gt_zone_probes),
        "cameras_observing_furnace_point": cams_furnace,
        "uncertain_cross_camera_overlaps_detected": len(agg["uncertain_cross_camera_overlaps"]),
        "spatial_events_generated": [e["event_type"] for e in evs],
    }
    OUT_JSON.write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
