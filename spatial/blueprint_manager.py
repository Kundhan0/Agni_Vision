"""Blueprint loading (PNG, JPG, PDF), scaling, and coordinate system utilities."""

from pathlib import Path
import shutil
import subprocess
import tempfile
import cv2
import numpy as np


class BlueprintManager:
    """Loads PNG, JPG, and PDF floor plans and manages pixel <-> meter scaling."""

    SUPPORTED_EXTS = {".png", ".jpg", ".jpeg", ".pdf"}

    def __init__(self, base_dir: str | Path = ".") -> None:
        self.base_dir = Path(base_dir)
        self._cache: dict[str, dict] = {}

    def load_blueprint(
        self,
        floor_id: str,
        file_path: str | Path,
        width_meters: float = 60.0,
        height_meters: float = 40.0,
        labels: list[dict] | None = None,
        is_synthetic_sample: bool = False,
    ) -> dict:
        p = Path(file_path)
        if not p.is_absolute():
            p = self.base_dir / p
        if not p.exists():
            raise FileNotFoundError(f"Blueprint file not found: {p}")
        ext = p.suffix.lower()
        if ext not in self.SUPPORTED_EXTS:
            raise ValueError(f"Unsupported blueprint format '{ext}'. Supported: {sorted(self.SUPPORTED_EXTS)}")

        if ext == ".pdf":
            img = self._render_pdf_first_page(p)
        else:
            img = cv2.imread(str(p), cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError(f"Failed to decode blueprint image: {p}")

        h_px, w_px = img.shape[:2]
        entry = {
            "floor_id": floor_id,
            "path": str(p),
            "format": ext.lstrip("."),
            "image": img,
            "width_px": w_px,
            "height_px": h_px,
            "width_meters": float(width_meters),
            "height_meters": float(height_meters),
            "meters_per_px_x": float(width_meters) / max(1, w_px),
            "meters_per_px_y": float(height_meters) / max(1, h_px),
            "labels": labels or [],
            "is_synthetic_sample": is_synthetic_sample,
        }
        self._cache[floor_id] = entry
        return entry

    @staticmethod
    def _render_pdf_first_page(pdf_path: Path) -> np.ndarray:
        if not shutil.which("pdftoppm"):
            raise RuntimeError("PDF blueprint rendering requires 'pdftoppm' (poppler-utils) on PATH.")
        with tempfile.TemporaryDirectory() as tmpdir:
            out_prefix = Path(tmpdir) / "page"
            subprocess.run(
                ["pdftoppm", "-png", "-f", "1", "-l", "1", "-r", "150", str(pdf_path), str(out_prefix)],
                check=True,
                capture_output=True,
            )
            pngs = sorted(Path(tmpdir).glob("page*.png"))
            if not pngs:
                raise RuntimeError(f"pdftoppm produced no PNG output for {pdf_path}")
            img = cv2.imread(str(pngs[0]), cv2.IMREAD_COLOR)
            if img is None:
                raise RuntimeError(f"Unable to read rendered PDF PNG: {pngs[0]}")
            return img

    def get(self, floor_id: str) -> dict | None:
        return self._cache.get(floor_id)

    def px_to_meters(self, floor_id: str, x_px: float, y_px: float) -> tuple[float, float] | None:
        bp = self._cache.get(floor_id)
        if not bp:
            return None
        return (
            round(x_px * bp["meters_per_px_x"], 3),
            round(y_px * bp["meters_per_px_y"], 3),
        )

    def meters_to_px(self, floor_id: str, x_m: float, y_m: float) -> tuple[float, float] | None:
        bp = self._cache.get(floor_id)
        if not bp:
            return None
        return (
            round(x_m / max(1e-6, bp["meters_per_px_x"]), 2),
            round(y_m / max(1e-6, bp["meters_per_px_y"]), 2),
        )
