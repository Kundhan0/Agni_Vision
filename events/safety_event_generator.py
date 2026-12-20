"""Phase 4 configurable safety-event generator with temporal confirmation & cooldowns."""

from datetime import datetime, timezone
from pathlib import Path
import time
import uuid
import cv2
import numpy as np


class SafetyEventGenerator:
    """
    Generates structured safety & operational events:
    - WORKER_ENTERED_RESTRICTED_ZONE
    - WORKER_STATIONARY_TOO_LONG
    - POSSIBLE_FALL_DETECTED
    - WORKER_NEAR_ACTIVE_MACHINERY
    - UNUSUAL_ACTIVITY_PATTERN
    - ACTIVITY_CLASSIFICATION_UNCERTAIN
    - PPE_COMPLIANCE_OBSERVATION

    Note: Possible falls and stationary events are advisory notifications requiring
    human supervisor verification, never medical diagnoses or automated enforcement.
    """

    def __init__(
        self,
        cooldown_sec: float = 6.0,
        evidence_dir: str | Path = "logs/phase4_evidence",
        retention_hours: int = 72,
    ) -> None:
        self.cooldown_sec = cooldown_sec
        self.evidence_dir = Path(evidence_dir)
        self.evidence_dir.mkdir(parents=True, exist_ok=True)
        self.retention_hours = retention_hours
        self._last_emitted: dict[str, float] = {}
        self._active_incidents: dict[str, dict] = {}

    def _cooldown_ok(self, key: str, now_ts: float) -> bool:
        if now_ts - self._last_emitted.get(key, 0.0) >= self.cooldown_sec:
            self._last_emitted[key] = now_ts
            return True
        return False

    def _save_evidence(self, frame: np.ndarray | None, camera_id: str, event_id: str) -> str | None:
        if frame is None:
            return None
        fname = f"{camera_id}_{event_id}.jpg"
        fpath = self.evidence_dir / fname
        cv2.imwrite(str(fpath), frame)
        return str(fpath)

    def purge_expired_evidence(self, now_ts: float | None = None) -> int:
        ts = now_ts if now_ts is not None else time.time()
        cutoff = ts - self.retention_hours * 3600.0
        removed = 0
        for p in self.evidence_dir.glob("*.jpg"):
            if p.stat().st_mtime < cutoff:
                p.unlink(missing_ok=True)
                removed += 1
        return removed

    def generate(self, activity_state: dict, annotated_frame: np.ndarray | None = None) -> list[dict]:
        cam_id = activity_state["camera_id"]
        now_ts = activity_state.get("timestamp") or time.time()
        ts_iso = datetime.fromtimestamp(now_ts, tz=timezone.utc).isoformat()
        emitted: list[dict] = []
        active_keys_this_frame: set[str] = set()

        def _emit(
            event_type: str,
            track_id: int | None,
            object_label: str | None,
            zone_id: str,
            confidence: float,
            severity: str,
            description: str,
        ):
            key = f"{event_type}:{cam_id}:{track_id}:{zone_id}"
            active_keys_this_frame.add(key)
            if key not in self._active_incidents:
                self._active_incidents[key] = {
                    "start_ts": ts_iso,
                    "end_ts": ts_iso,
                }
            else:
                self._active_incidents[key]["end_ts"] = ts_iso

            if not self._cooldown_ok(key, now_ts):
                return

            eid = f"EVT_{uuid.uuid4().hex[:10]}"
            ev_ref = self._save_evidence(annotated_frame, cam_id, eid)
            emitted.append({
                "event_id": eid,
                "camera_id": cam_id,
                "track_id": track_id,
                "object_label": object_label,
                "event_type": event_type,
                "start_timestamp": self._active_incidents[key]["start_ts"],
                "end_timestamp": self._active_incidents[key]["end_ts"],
                "confidence": round(float(confidence), 3),
                "zone_id": zone_id,
                "evidence_ref": ev_ref,
                "severity": severity,
                "status": "OPEN_FOR_REVIEW",
                "description": description,
            })

        for obs in activity_state.get("observations", []):
            tid = obs["track_id"]
            lbl = obs["object_label"]
            zid = obs["zone_id"]
            act = obs["activity"]
            conf = obs["confidence"]

            if obs.get("zone_restricted") and not obs.get("zone_authorized", False):
                _emit(
                    "WORKER_ENTERED_RESTRICTED_ZONE",
                    tid,
                    lbl,
                    zid,
                    conf,
                    "CRITICAL",
                    f"{lbl} entered restricted zone {zid} without active authorization.",
                )

            if act == "possible_fall":
                _emit(
                    "POSSIBLE_FALL_DETECTED",
                    tid,
                    lbl,
                    zid,
                    conf,
                    "CRITICAL",
                    f"Possible fall or sudden posture change observed for {lbl} (requires human supervisor verification; not a medical diagnosis).",
                )

            if obs.get("near_machinery"):
                _emit(
                    "WORKER_NEAR_ACTIVE_MACHINERY",
                    tid,
                    lbl,
                    zid,
                    conf,
                    "WARNING",
                    f"{lbl} observed within {obs.get('machinery_distance_px')} px of machinery/vehicle.",
                )

            if act == "stationary_extended":
                _emit(
                    "WORKER_STATIONARY_TOO_LONG",
                    tid,
                    lbl,
                    zid,
                    conf,
                    "REVIEW_REQUIRED",
                    f"{lbl} remained stationary for {obs.get('stationary_duration_sec')}s in {zid} (requires supervisor check).",
                )

            if act == "uncertain" and obs.get("temporal_stats", {}).get("window_ready"):
                _emit(
                    "ACTIVITY_CLASSIFICATION_UNCERTAIN",
                    tid,
                    lbl,
                    zid,
                    conf,
                    "INFO",
                    f"Insufficient posture/motion confidence for {lbl} in {zid}.",
                )

        # Zone crowding / over-capacity & vehicle in worker-only zone
        for z in activity_state.get("zone_summary", []):
            if z.get("over_capacity"):
                _emit(
                    "UNUSUAL_ACTIVITY_PATTERN",
                    None,
                    None,
                    z["zone_id"],
                    1.0,
                    "WARNING",
                    f"Occupancy ({z['occupancy']}) exceeded max capacity ({z['max_occupancy']}) in {z['zone_id']}.",
                )

        # Temporal PPE observation (e.g., no_hardhat / no_safety_vest tracked)
        for ppe in activity_state.get("ppe_tracks", []):
            if ppe["class_name"] in ("no_hardhat", "no_safety_vest") and ppe.get("frames_tracked", 0) >= 3:
                _emit(
                    "PPE_COMPLIANCE_OBSERVATION",
                    ppe["track_id"],
                    ppe["object_label"],
                    "CAMERA_VIEW",
                    ppe["confidence"],
                    "WARNING",
                    f"Temporal PPE observation: {ppe['class_name']} persisted across {ppe['frames_tracked']} frames.",
                )

        # Close resolved incidents
        for k in list(self._active_incidents.keys()):
            if k not in active_keys_this_frame:
                del self._active_incidents[k]

        return emitted
