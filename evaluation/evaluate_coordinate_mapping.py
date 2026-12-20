#!/usr/bin/env python3
"""
evaluate_coordinate_mapping.py
Evaluates image-to-blueprint coordinate mapping accuracy against reference ground-truth
points, position stability under +-1 px bbox jitter, and per-frame mapping latency.
"""

import json
import math
import time
from pathlib import Path
import numpy as np
from spatial import BlueprintManager, CameraCalibrationManager, CoordinateMapper, FloorManager

BASE_DIR = Path(__file__).resolve().parent.parent
OUT_JSON = BASE_DIR / "reports" / "phase5_mapping_metrics.json"


def main():
    bp_mgr = BlueprintManager(base_dir=BASE_DIR)
    fl_mgr = FloorManager(bp_mgr, base_dir=BASE_DIR)
    fl_mgr.load_from_yaml("configs/phase5_blueprint_config.yaml")

    cal_mgr = CameraCalibrationManager(base_dir=BASE_DIR)
    cal_mgr.load_from_yaml("configs/phase5_camera_calibration.yaml")
    mapper = CoordinateMapper(cal_mgr, bp_mgr)

    per_cam = {}
    all_latencies = []
    for cid, cal in cal_mgr.calibrations.items():
        errs_px = []
        errs_m = []
        jitter_shifts = []
        bp = bp_mgr.get(cal["floor_id"])
        m_per_px = (bp["meters_per_px_x"] + bp["meters_per_px_y"]) / 2.0

        for idx, ((u, v), (gx, gy)) in enumerate(zip(cal["image_points"], cal["blueprint_points"])):
            t0 = time.perf_counter()
            res = mapper.map_observation(cid, idx + 1, "person", [u - 15, v - 80, u + 15, v])
            all_latencies.append((time.perf_counter() - t0) * 1000.0)
            err = math.hypot(res["blueprint_x"] - gx, res["blueprint_y"] - gy)
            errs_px.append(err)
            errs_m.append(err * m_per_px)

            # Position stability under +-1 px image jitter
            res_jit = mapper.map_observation(cid, idx + 1, "person", [u - 14, v - 79, u + 16, v + 1])
            jitter_shifts.append(math.hypot(res_jit["blueprint_x"] - res["blueprint_x"], res_jit["blueprint_y"] - res["blueprint_y"]))

        per_cam[cid] = {
            "mean_error_px": round(float(np.mean(errs_px)), 4),
            "max_error_px": round(float(np.max(errs_px)), 4),
            "mean_error_meters": round(float(np.mean(errs_m)), 4),
            "jitter_stability_1px_shift_px": round(float(np.mean(jitter_shifts)), 3),
        }

    out = {
        "note": "Evaluated on synthetic sample blueprint reference points (real factory floor ground truth unavailable).",
        "avg_mapping_latency_ms": round(float(np.mean(all_latencies)), 4),
        "per_camera": per_cam,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
