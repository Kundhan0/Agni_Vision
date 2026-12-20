"""Multi-building and multi-floor factory layout registry."""

from pathlib import Path
import yaml
from spatial.blueprint_manager import BlueprintManager


class FloorManager:
    """Manages buildings, floors, and loaded blueprints."""

    def __init__(self, blueprint_manager: BlueprintManager | None = None, base_dir: str | Path = ".") -> None:
        self.base_dir = Path(base_dir)
        self.blueprint_manager = blueprint_manager or BlueprintManager(base_dir=self.base_dir)
        self.buildings: dict[str, dict] = {}
        self.floors: dict[str, dict] = {}

    def load_from_yaml(self, config_path: str | Path) -> None:
        p = Path(config_path)
        if not p.is_absolute():
            p = self.base_dir / p
        cfg = yaml.safe_load(p.read_text()) or {}
        for b in cfg.get("buildings", []):
            bid = b["building_id"]
            self.buildings[bid] = {"building_id": bid, "name": b.get("name", bid), "floor_ids": []}
            for fl in b.get("floors", []):
                fid = fl["floor_id"]
                self.register_floor(
                    building_id=bid,
                    floor_id=fid,
                    name=fl.get("name", fid),
                    level=fl.get("level", 1),
                    blueprint_path=fl["blueprint_path"],
                    width_meters=fl.get("width_meters", 60.0),
                    height_meters=fl.get("height_meters", 40.0),
                    labels=fl.get("labels", []),
                    is_synthetic_sample=fl.get("is_synthetic_sample", False),
                )

    def register_floor(
        self,
        building_id: str,
        floor_id: str,
        name: str,
        level: int,
        blueprint_path: str | Path,
        width_meters: float,
        height_meters: float,
        labels: list[dict] | None = None,
        is_synthetic_sample: bool = False,
    ) -> dict:
        if building_id not in self.buildings:
            self.buildings[building_id] = {"building_id": building_id, "name": building_id, "floor_ids": []}
        if floor_id not in self.buildings[building_id]["floor_ids"]:
            self.buildings[building_id]["floor_ids"].append(floor_id)

        bp = self.blueprint_manager.load_blueprint(
            floor_id=floor_id,
            file_path=blueprint_path,
            width_meters=width_meters,
            height_meters=height_meters,
            labels=labels,
            is_synthetic_sample=is_synthetic_sample,
        )
        meta = {
            "building_id": building_id,
            "floor_id": floor_id,
            "name": name,
            "level": level,
            "width_px": bp["width_px"],
            "height_px": bp["height_px"],
            "width_meters": bp["width_meters"],
            "height_meters": bp["height_meters"],
            "labels": bp["labels"],
            "is_synthetic_sample": bp["is_synthetic_sample"],
        }
        self.floors[floor_id] = meta
        return meta

    def list_floors(self) -> list[dict]:
        return list(self.floors.values())

    def get_floor(self, floor_id: str) -> dict | None:
        return self.floors.get(floor_id)
