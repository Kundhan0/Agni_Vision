from datetime import datetime, timezone
from pathlib import Path
import uuid
import cv2
import numpy as np
from backend.schemas.events import SafetyEvent


class FactoryIntelligenceEngine:
    """
    Converts raw detections, tracks, activities, and safety observations into
    structured SafetyEvents and natural-language factory intelligence logs.
    Includes per-track/event cooldowns to avoid spamming duplicate alerts every frame.
    """

    def __init__(self, evidence_dir: Path, cooldown_sec: float = 5.0):
        self.evidence_dir = evidence_dir
        self.evidence_dir.mkdir(parents=True, exist_ok=True)
        self.cooldown_sec = cooldown_sec
        self._last_emitted: dict[str, float] = {}

    def _should_emit(self, key: str, now_ts: float) -> bool:
        last = self._last_emitted.get(key, 0.0)
        if now_ts - last >= self.cooldown_sec:
            self._last_emitted[key] = now_ts
            return True
        return False

    def _save_evidence(self, frame: np.ndarray, camera_id: str, event_id: str) -> str:
        fname = f"{camera_id}_{event_id}.jpg"
        fpath = self.evidence_dir / fname
        cv2.imwrite(str(fpath), frame)
        return f"/evidence/{fname}"

    def generate_events(
        self,
        camera_id: str,
        zone_default: str,
        annotated_frame: np.ndarray,
        people: list[dict],
        lifecycle: dict,
        ppe_obs: list[dict],
        zone_alerts: list[dict],
        proximity_alerts: list[dict],
        activity_alerts: list[dict],
    ) -> tuple[list[SafetyEvent], list[str]]:
        now = datetime.now(timezone.utc)
        now_ts = now.timestamp()
        ts_iso = now.isoformat()
        clock = now.strftime("%H:%M:%S")
        events: list[SafetyEvent] = []
        nl_logs: list[str] = []

        # Track entry / reacquisition
        for tid in lifecycle.get("entered", []):
            label = f"PERSON_{tid:03d}"
            nl_logs.append(f"{clock} — {label} detected in {zone_default}.")

        for tid in lifecycle.get("reacquired", []):
            label = f"PERSON_{tid:03d}"
            nl_logs.append(f"{clock} — {label} reacquired in {zone_default}.")

        # Periodic activity log
        for p in people:
            if self._should_emit(f"act:{camera_id}:{p['label']}:{p['movement']}", now_ts):
                nl_logs.append(f"{clock} — {p['label']} movement: {p['movement']} (Zone: {p.get('zone', zone_default)}).")

        # Collect alert payloads
        raw_alerts = []
        for o in ppe_obs:
            raw_alerts.append({
                "key": f"ppe:{camera_id}:{o['tracking_id']}:{o['ppe_item']}",
                "tracking_id": o["tracking_id"],
                "detected_object": o["ppe_item"],
                "activity": None,
                "zone": zone_default,
                "confidence": o["confidence"],
                "severity": o["severity"],
                "event_type": "PPE_OBSERVATION",
                "description": o["description"],
            })
        for z in zone_alerts:
            raw_alerts.append({
                "key": f"zone:{camera_id}:{z.get('tracking_id')}:{z['zone_id']}:{z['event_type']}",
                "tracking_id": z.get("tracking_id"),
                "detected_object": "person",
                "activity": "ZONE_ENTRY",
                "zone": z["zone_id"],
                "confidence": z["confidence"],
                "severity": z["severity"],
                "event_type": z["event_type"],
                "description": z["description"],
            })
        for pr in proximity_alerts:
            raw_alerts.append({
                "key": f"prox:{camera_id}:{pr['tracking_id']}:{pr['detected_object']}:{pr['event_type']}",
                "tracking_id": pr["tracking_id"],
                "detected_object": pr["detected_object"],
                "activity": None,
                "zone": zone_default,
                "confidence": pr["confidence"],
                "severity": pr["severity"],
                "event_type": pr["event_type"],
                "description": pr["description"],
            })
        for act in activity_alerts:
            raw_alerts.append({
                "key": f"act_alert:{camera_id}:{act['tracking_id']}:{act['event_type']}",
                "tracking_id": act["tracking_id"],
                "detected_object": "person",
                "activity": act["activity"],
                "zone": zone_default,
                "confidence": act["confidence"],
                "severity": act["severity"],
                "event_type": act["event_type"],
                "description": act["description"],
            })

        for a in raw_alerts:
            if not self._should_emit(a["key"], now_ts):
                continue
            eid = uuid.uuid4().hex[:10]
            ev_ref = self._save_evidence(annotated_frame, camera_id, eid)
            ev = SafetyEvent(
                event_id=eid,
                timestamp=ts_iso,
                camera_id=camera_id,
                tracking_id=a["tracking_id"],
                detected_object=a["detected_object"],
                activity=a["activity"],
                location_zone=a["zone"],
                confidence=round(float(a["confidence"]), 3),
                severity=a["severity"],
                event_type=a["event_type"],
                description=a["description"],
                evidence_image_ref=ev_ref,
                acknowledged=False,
                advisory_only=True,
            )
            events.append(ev)
            nl_logs.append(f"{clock} — [{ev.severity}] {ev.description}")

        return events, nl_logs
