"""Blueprint-level industrial zone manager and spatial query engine."""

from pathlib import Path
import cv2
import numpy as np
import yaml


class SpatialZoneManager:
    """Manages blueprint polygon zones and executes spatial occupancy/intersection queries."""

    def __init__(self) -> None:
        self.zones: list[dict] = []

    def load_from_yaml(self, config_path: str | Path, base_dir: str | Path = ".") -> None:
        p = Path(config_path)
        if not p.is_absolute():
            p = Path(base_dir) / p
        cfg = yaml.safe_load(p.read_text()) or {}
        self.zones = cfg.get("spatial_zones", [])

    @staticmethod
    def point_in_polygon(x: float, y: float, polygon_px: list[list[float]]) -> bool:
        if len(polygon_px) < 3:
            return False
        poly = np.array(polygon_px, dtype=np.float32)
        return cv2.pointPolygonTest(poly, (float(x), float(y)), False) >= 0

    def get_zones_for_point(self, floor_id: str, x: float, y: float) -> list[dict]:
        hits = []
        for z in self.zones:
            if z.get("floor_id") != floor_id:
                continue
            if self.point_in_polygon(x, y, z.get("polygon_px", [])):
                hits.append(z)
        return hits

    def is_worker_in_restricted_zone(self, floor_id: str, x: float, y: float) -> dict | None:
        for z in self.get_zones_for_point(floor_id, x, y):
            if z.get("restricted") or z.get("zone_type") == "restricted_zone":
                return z
        return None

    def is_forklift_in_pedestrian_zone(self, floor_id: str, x: float, y: float) -> dict | None:
        for z in self.get_zones_for_point(floor_id, x, y):
            if z.get("pedestrian_only") or z.get("zone_type") == "worker_movement_area":
                return z
        return None

    def count_workers_in_zone(self, zone_id: str, spatial_observations: list[dict]) -> int:
        z = next((item for item in self.zones if item["zone_id"] == zone_id), None)
        if not z:
            return 0
        count = 0
        for obs in spatial_observations:
            if obs.get("object_class") != "person" or obs.get("blueprint_x") is None:
                continue
            if obs.get("floor_id") != z.get("floor_id"):
                continue
            if self.point_in_polygon(obs["blueprint_x"], obs["blueprint_y"], z.get("polygon_px", [])):
                count += 1
        return count

    def query_room_occupancy(self, floor_id: str, spatial_observations: list[dict]) -> dict[str, int]:
        counts = {}
        for z in self.zones:
            if z.get("floor_id") == floor_id:
                counts[z["zone_id"]] = self.count_workers_in_zone(z["zone_id"], spatial_observations)
        return counts
