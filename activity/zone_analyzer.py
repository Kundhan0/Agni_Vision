"""Industrial zone analyzer with polygon containment and worker-machinery proximity."""

import math
import cv2
import numpy as np


def _point_in_polygon(nx: float, ny: float, polygon: list[list[float]]) -> bool:
    if len(polygon) < 3:
        return False
    poly = np.array(polygon, dtype=np.float32)
    return cv2.pointPolygonTest(poly, (float(nx), float(ny)), False) >= 0


class ZoneAnalyzer:
    """Evaluates per-camera polygon zones, occupancy, and worker-machinery proximity."""

    def __init__(self, zones: list[dict], machinery_proximity_px: float = 140.0) -> None:
        self.zones = zones
        self.machinery_proximity_px = machinery_proximity_px

    def get_camera_zones(self, camera_id: str) -> list[dict]:
        return [z for z in self.zones if z.get("camera_id") == camera_id]

    def analyze_person(
        self,
        camera_id: str,
        person_center: list[float],
        frame_shape: tuple[int, int],
        machinery_boxes: list[dict],
    ) -> tuple[dict, bool, float | None]:
        h, w = frame_shape[:2]
        nx = person_center[0] / max(1.0, float(w))
        ny = person_center[1] / max(1.0, float(h))

        matched_zone = {
            "zone_id": "GENERAL_FLOOR",
            "zone_type": "general",
            "restricted": False,
            "authorized_access": True,
            "max_occupancy": 99,
        }
        for z in self.get_camera_zones(camera_id):
            if _point_in_polygon(nx, ny, z.get("polygon", [])):
                matched_zone = z
                break

        min_dist = None
        for m in machinery_boxes:
            mb = m["bbox"]
            mcx = (mb[0] + mb[2]) / 2.0
            mcy = (mb[1] + mb[3]) / 2.0
            d = math.hypot(person_center[0] - mcx, person_center[1] - mcy)
            if min_dist is None or d < min_dist:
                min_dist = d

        near_machinery = min_dist is not None and min_dist <= self.machinery_proximity_px
        return matched_zone, near_machinery, (round(min_dist, 1) if min_dist is not None else None)

    def count_zone_occupancy(self, camera_id: str, observations: list[dict]) -> list[dict]:
        cam_zones = self.get_camera_zones(camera_id)
        counts = {z["zone_id"]: 0 for z in cam_zones}
        for obs in observations:
            zid = obs.get("zone_id")
            if zid in counts:
                counts[zid] += 1
        enriched = []
        for z in cam_zones:
            occ = counts[z["zone_id"]]
            enriched.append({**z, "occupancy": occ, "over_capacity": occ > z.get("max_occupancy", 99)})
        return enriched
