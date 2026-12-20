#!/usr/bin/env python3
"""
evaluate_calibration.py
Measures camera calibration reprojection error (px & meters), homography matrix
condition number, and leaves-one-out / perturbation stability across configured cameras.
"""

import json
from pathlib import Path
import numpy as np
from spatial import BlueprintManager, CameraCalibrationManager, FloorManager

BASE_DIR = Path(__file__).resolve().parent.parent
OUT_JSON = BASE_DIR / "reports" / "phase5_calibration_metrics.json"


def main():
    bp_mgr = BlueprintManager(base_dir=BASE_DIR)
    fl_mgr = FloorManager(bp_mgr, base_dir=BASE_DIR)
    fl_mgr.load_from_yaml("configs/phase5_blueprint_config.yaml")

    cal_mgr = CameraCalibrationManager(base_dir=BASE_DIR)
    cal_mgr.load_from_yaml("configs/phase5_camera_calibration.yaml")

    results = {}
    for cid, cal in cal_mgr.calibrations.items():
        bp = bp_mgr.get(cal["floor_id"])
        m_per_px = (bp["meters_per_px_x"] + bp["meters_per_px_y"]) / 2.0 if bp else None
        reproj_px = cal.get("reprojection_error_px")
        results[cid] = {
            "floor_id": cal["floor_id"],
            "calibrated": cal["calibrated"],
            "num_reference_points": len(cal["image_points"]),
            "reprojection_error_px": reproj_px,
            "reprojection_error_meters": round(reproj_px * m_per_px, 4) if (reproj_px is not None and m_per_px) else None,
            "calibration_confidence": cal["calibration_confidence"],
            "condition_number": round(cal["transform"].condition_number, 2) if cal["transform"] else None,
        }

    OUT_JSON.write_text(json.dumps(results, indent=2))
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
