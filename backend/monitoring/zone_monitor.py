import cv2
import numpy as np


class ZoneMonitor:
    """Polygon-based restricted zone monitoring."""

    def __init__(self, zones: list[dict]):
        self.zones = zones

    def update_zones(self, zones: list[dict]):
        self.zones = zones

    @staticmethod
    def point_in_polygon(nx: float, ny: float, polygon: list[list[float]]) -> bool:
        if len(polygon) < 3:
            return False
        poly = np.array(polygon, dtype=np.float32)
        return cv2.pointPolygonTest(poly, (float(nx), float(ny)), False) >= 0

    def evaluate(
        self,
        camera_id: str,
        people: list[dict],
        frame_w: int,
        frame_h: int,
        authorized_tokens: set[str] | None = None,
    ) -> tuple[dict[str, int], list[dict], list[dict]]:
        cam_zones = [z for z in self.zones if z.get("camera_id") == camera_id]
        occupancy: dict[str, int] = {z["zone_id"]: 0 for z in cam_zones}
        zone_alerts: list[dict] = []
        enriched_zones: list[dict] = []

        for p in people:
            cx, cy = p["center"]
            nx = cx / max(1.0, float(frame_w))
            ny = cy / max(1.0, float(frame_h))
            assigned_zone = None
            for z in cam_zones:
                if self.point_in_polygon(nx, ny, z.get("polygon", [])):
                    zid = z["zone_id"]
                    occupancy[zid] += 1
                    assigned_zone = zid
                    if z.get("restricted", False):
                        auth_set = set(z.get("authorized_tokens", [])) | (authorized_tokens or set())
                        if not auth_set:
                            zone_alerts.append({
                                "tracking_id": p["label"],
                                "zone_id": zid,
                                "confidence": p["confidence"],
                                "severity": "CRITICAL",
                                "event_type": "RESTRICTED_ZONE_ENTRY",
                                "description": f"Worker {p['label']} entered configured restricted zone {zid} (no active authorization token).",
                            })
                    break
            p["zone"] = assigned_zone or "GENERAL_FLOOR"

        for z in cam_zones:
            zid = z["zone_id"]
            occ = occupancy.get(zid, 0)
            max_occ = z.get("max_occupancy", 99)
            enriched_zones.append({**z, "occupancy": occ})
            if occ > max_occ:
                zone_alerts.append({
                    "tracking_id": None,
                    "zone_id": zid,
                    "confidence": 1.0,
                    "severity": "WARNING",
                    "event_type": "ZONE_OCCUPANCY_EXCEEDED",
                    "description": f"Zone {zid} occupancy ({occ}) exceeded configured maximum ({max_occ}).",
                })
        return occupancy, zone_alerts, enriched_zones
