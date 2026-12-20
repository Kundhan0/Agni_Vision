"""Generates spatial safety events from blueprint-mapped worker & vehicle positions."""

from datetime import datetime, timezone
import time
import uuid
from spatial.zone_manager import SpatialZoneManager


class SpatialEventGenerator:
    """Emits blueprint-level spatial events with cooldown deduplication."""

    def __init__(self, zone_manager: SpatialZoneManager, cooldown_sec: float = 5.0) -> None:
        self.zone_manager = zone_manager
        self.cooldown_sec = cooldown_sec
        self._last_emitted: dict[str, float] = {}

    def _allow(self, key: str, now_ts: float) -> bool:
        if now_ts - self._last_emitted.get(key, 0.0) >= self.cooldown_sec:
            self._last_emitted[key] = now_ts
            return True
        return False

    def generate(self, spatial_observations: list[dict]) -> list[dict]:
        events = []
        now_ts = time.time()
        ts_iso = datetime.fromtimestamp(now_ts, tz=timezone.utc).isoformat()
        floor_ids = {o["floor_id"] for o in spatial_observations if o.get("floor_id")}

        for obs in spatial_observations:
            cam_id = obs["camera_id"]
            lbl = obs.get("object_label", f"{obs['object_class']}_{obs['track_id']}")
            if not obs.get("calibrated"):
                if self._allow(f"uncal:{cam_id}", now_ts):
                    events.append({
                        "event_id": f"SP_{uuid.uuid4().hex[:8]}",
                        "event_type": "CAMERA_UNCALIBRATED",
                        "camera_id": cam_id,
                        "floor_id": obs.get("floor_id"),
                        "severity": "INFO",
                        "timestamp": ts_iso,
                        "description": f"Camera {cam_id} lacks valid blueprint homography calibration.",
                    })
                continue

            bx, by = obs.get("blueprint_x"), obs.get("blueprint_y")
            fid = obs.get("floor_id")
            if bx is None or by is None or not fid:
                continue

            if obs["object_class"] == "person":
                rz = self.zone_manager.is_worker_in_restricted_zone(fid, bx, by)
                if rz and self._allow(f"sp_rest:{cam_id}:{lbl}:{rz['zone_id']}", now_ts):
                    events.append({
                        "event_id": f"SP_{uuid.uuid4().hex[:8]}",
                        "event_type": "SPATIAL_RESTRICTED_ZONE_ENTRY",
                        "camera_id": cam_id,
                        "object_label": lbl,
                        "floor_id": fid,
                        "zone_id": rz["zone_id"],
                        "blueprint_coords": [bx, by],
                        "severity": "CRITICAL",
                        "timestamp": ts_iso,
                        "description": f"{lbl} ({cam_id}) mapped inside {rz['zone_id']} at blueprint ({bx}, {by}).",
                    })
            elif obs["object_class"] in ("forklift", "industrial_vehicle"):
                pz = self.zone_manager.is_forklift_in_pedestrian_zone(fid, bx, by)
                if pz and self._allow(f"sp_fork_ped:{cam_id}:{lbl}:{pz['zone_id']}", now_ts):
                    events.append({
                        "event_id": f"SP_{uuid.uuid4().hex[:8]}",
                        "event_type": "VEHICLE_IN_PEDESTRIAN_ZONE",
                        "camera_id": cam_id,
                        "object_label": lbl,
                        "floor_id": fid,
                        "zone_id": pz["zone_id"],
                        "blueprint_coords": [bx, by],
                        "severity": "CRITICAL",
                        "timestamp": ts_iso,
                        "description": f"{lbl} ({cam_id}) entered pedestrian-only zone {pz['zone_id']}.",
                    })

        for fid in floor_ids:
            occ = self.zone_manager.query_room_occupancy(fid, spatial_observations)
            for z in self.zone_manager.zones:
                if z.get("floor_id") == fid and occ.get(z["zone_id"], 0) > z.get("max_occupancy", 99):
                    if self._allow(f"sp_occ:{fid}:{z['zone_id']}", now_ts):
                        events.append({
                            "event_id": f"SP_{uuid.uuid4().hex[:8]}",
                            "event_type": "SPATIAL_ZONE_OVER_CAPACITY",
                            "floor_id": fid,
                            "zone_id": z["zone_id"],
                            "severity": "WARNING",
                            "timestamp": ts_iso,
                            "description": f"Room {z['zone_id']} occupancy ({occ[z['zone_id']]}) exceeded max ({z['max_occupancy']}).",
                        })

        return events
