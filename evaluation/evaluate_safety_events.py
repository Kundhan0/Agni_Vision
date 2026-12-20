#!/usr/bin/env python3
"""
evaluate_safety_events.py
Evaluates Phase 4 SafetyEventGenerator on controlled event scenarios:
- Measures true-positive event rate, false-positive rate, false-negative rate,
  cooldown deduplication efficiency, and temporal confirmation delay (frames).
"""

import json
from pathlib import Path
import yaml
from events import EventManager, SafetyEventGenerator

BASE_DIR = Path(__file__).resolve().parent.parent
OUT_JSON = BASE_DIR / "reports" / "phase4_safety_events_metrics.json"


def run_eval() -> dict:
    acfg = yaml.safe_load((BASE_DIR / "configs" / "phase4_activity_config.yaml").read_text())
    gen = SafetyEventGenerator(cooldown_sec=acfg["safety_events"]["cooldown_sec"])
    mgr = EventManager()

    # Scenario 1: 10 frames of restricted-zone entry (expected: 1 emitted event due to 6s cooldown)
    delays = []
    emitted_restricted = 0
    for f in range(10):
        st = {
            "camera_id": "CAM_001",
            "timestamp": 1000.0 + f * 0.2,
            "observations": [{
                "track_id": 1, "object_label": "PERSON_001", "zone_id": "RESTRICTED_FURNACE_01",
                "zone_restricted": True, "zone_authorized": False, "activity": "entering_restricted_zone",
                "confidence": 0.88, "near_machinery": False, "stationary_duration_sec": 0.0,
                "temporal_stats": {"window_ready": True},
            }],
            "zone_summary": [],
            "ppe_tracks": [],
        }
        evs = gen.generate(st)
        if evs:
            if emitted_restricted == 0:
                delays.append(f)
            emitted_restricted += len(evs)
            mgr.add_events(evs)

    # Scenario 2: Normal walking in general floor across 10 frames (expected: 0 safety alerts)
    fp_normal = 0
    for f in range(10):
        st = {
            "camera_id": "CAM_001",
            "timestamp": 1010.0 + f * 0.2,
            "observations": [{
                "track_id": 2, "object_label": "PERSON_002", "zone_id": "WORKER_CORRIDOR_01",
                "zone_restricted": False, "zone_authorized": True, "activity": "walking",
                "confidence": 0.85, "near_machinery": False, "stationary_duration_sec": 0.0,
                "temporal_stats": {"window_ready": True},
            }],
            "zone_summary": [{"zone_id": "WORKER_CORRIDOR_01", "occupancy": 1, "max_occupancy": 6, "over_capacity": False}],
            "ppe_tracks": [],
        }
        fp_normal += len(gen.generate(st))

    # Scenario 3: Possible fall + machinery proximity + crowding
    evs_fall = gen.generate({
        "camera_id": "CAM_001",
        "timestamp": 1020.0,
        "observations": [{
            "track_id": 3, "object_label": "PERSON_003", "zone_id": "MACHINERY_PRESS_01",
            "zone_restricted": False, "zone_authorized": True, "activity": "possible_fall",
            "confidence": 0.78, "near_machinery": True, "machinery_distance_px": 85.0,
            "stationary_duration_sec": 0.0, "temporal_stats": {"window_ready": True},
        }],
        "zone_summary": [{"zone_id": "MACHINERY_PRESS_01", "occupancy": 4, "max_occupancy": 3, "over_capacity": True}],
        "ppe_tracks": [],
    })
    mgr.add_events(evs_fall)
    types_s3 = {e["event_type"] for e in evs_fall}

    expected_types_s3 = {"POSSIBLE_FALL_DETECTED", "WORKER_NEAR_ACTIVE_MACHINERY", "UNUSUAL_ACTIVITY_PATTERN"}
    fn_s3 = len(expected_types_s3 - types_s3)

    metrics = {
        "restricted_zone_events_emitted_over_10_frames": emitted_restricted,
        "cooldown_dedup_suppressed_frames": 10 - emitted_restricted,
        "false_positives_on_normal_walking": fp_normal,
        "fall_machinery_crowding_events_detected": sorted(types_s3),
        "false_negatives_on_critical_scenarios": fn_s3,
        "event_detection_delay_frames": delays[0] if delays else None,
        "total_stored_events": len(mgr.list_events()),
    }
    OUT_JSON.write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))
    return metrics


if __name__ == "__main__":
    run_eval()
