"""Per-camera physical placement and homography calibration registry."""

from pathlib import Path
import yaml
from spatial.homography_transform import HomographyTransform


class CameraCalibrationManager:
    """Manages manual/configured camera-to-blueprint calibrations with error reporting."""

    def __init__(self, base_dir: str | Path = ".") -> None:
        self.base_dir = Path(base_dir)
        self.calibrations: dict[str, dict] = {}

    def load_from_yaml(self, config_path: str | Path) -> None:
        p = Path(config_path)
        if not p.is_absolute():
            p = self.base_dir / p
        cfg = yaml.safe_load(p.read_text()) or {}
        for cam in cfg.get("cameras", []):
            self.calibrate_camera(
                camera_id=cam["camera_id"],
                floor_id=cam["floor_id"],
                position_px=cam["position_px"],
                height_meters=cam.get("height_meters", 3.5),
                viewing_direction_deg=cam.get("viewing_direction_deg", 0.0),
                fov_deg=cam.get("fov_deg", 75.0),
                image_size=cam.get("image_size", [640, 480]),
                image_points=cam.get("image_points", []),
                blueprint_points=cam.get("blueprint_points", []),
            )

    def calibrate_camera(
        self,
        camera_id: str,
        floor_id: str,
        position_px: list[float],
        height_meters: float,
        viewing_direction_deg: float,
        fov_deg: float,
        image_size: list[int],
        image_points: list[list[float]],
        blueprint_points: list[list[float]],
    ) -> dict:
        transform = None
        calibrated = False
        error_msg = None
        reproj_err = None
        confidence = 0.0

        if len(image_points) >= 4 and len(blueprint_points) >= 4:
            try:
                transform = HomographyTransform.fit(image_points, blueprint_points)
                reproj_err = round(transform.reprojection_error_px, 4)
                # Calibration confidence decays with reprojection error and ill-conditioning
                if transform.condition_number > 1e7:
                    error_msg = f"Ill-conditioned homography (cond={transform.condition_number:.2e})"
                    transform = None
                else:
                    calibrated = True
                    confidence = round(max(0.10, min(0.99, 1.0 / (1.0 + reproj_err / 10.0))), 3)
            except Exception as exc:
                error_msg = str(exc)
        else:
            error_msg = "Insufficient calibration points (< 4 pairs)."

        rec = {
            "camera_id": camera_id,
            "floor_id": floor_id,
            "position_px": list(position_px),
            "height_meters": float(height_meters),
            "viewing_direction_deg": float(viewing_direction_deg),
            "fov_deg": float(fov_deg),
            "image_size": list(image_size),
            "image_points": image_points,
            "blueprint_points": blueprint_points,
            "calibrated": calibrated,
            "calibration_confidence": confidence,
            "reprojection_error_px": reproj_err,
            "error": error_msg,
            "transform": transform,
        }
        self.calibrations[camera_id] = rec
        return self.get_public_info(camera_id)

    def get(self, camera_id: str) -> dict | None:
        return self.calibrations.get(camera_id)

    def get_public_info(self, camera_id: str) -> dict | None:
        rec = self.calibrations.get(camera_id)
        if not rec:
            return None
        return {
            k: (v.matrix.tolist() if k == "transform" and v is not None else v)
            for k, v in rec.items()
        }

    def list_cameras(self) -> list[dict]:
        return [self.get_public_info(cid) for cid in self.calibrations]
