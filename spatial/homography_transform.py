"""OpenCV homography solver and geometric validation utilities."""

import math
import cv2
import numpy as np


class HomographyTransform:
    """Computes and validates 2D perspective homography H: image (u,v) -> blueprint (X,Y)."""

    def __init__(self, matrix: np.ndarray, reprojection_error_px: float, condition_number: float) -> None:
        self.matrix = matrix.astype(np.float64)
        self.reprojection_error_px = float(reprojection_error_px)
        self.condition_number = float(condition_number)

    @classmethod
    def fit(cls, image_points: list[list[float]], blueprint_points: list[list[float]]) -> "HomographyTransform":
        if len(image_points) < 4 or len(blueprint_points) < 4:
            raise ValueError("At least 4 corresponding point pairs are required for homography.")
        if len(image_points) != len(blueprint_points):
            raise ValueError("image_points and blueprint_points must have equal length.")

        src = np.array(image_points, dtype=np.float64)
        dst = np.array(blueprint_points, dtype=np.float64)
        H, _ = cv2.findHomography(src, dst, method=0)
        if H is None or not np.all(np.isfinite(H)):
            raise ValueError("Degenerate point configuration: could not compute valid homography matrix.")

        det = float(np.linalg.det(H))
        if abs(det) < 1e-9:
            raise ValueError("Singular homography matrix (determinant near zero).")

        cond = float(np.linalg.cond(H))
        # Compute mean forward reprojection error in blueprint pixels
        projected = cv2.perspectiveTransform(src.reshape(-1, 1, 2), H).reshape(-1, 2)
        errs = np.linalg.norm(projected - dst, axis=1)
        mean_err = float(np.mean(errs))
        return cls(matrix=H, reprojection_error_px=mean_err, condition_number=cond)

    def map_point(
        self,
        u: float,
        v: float,
        bounds_wh: tuple[int, int] | None = None,
    ) -> tuple[float, float, bool]:
        """
        Transforms image point (u, v) -> (X, Y, in_bounds).
        Raises ValueError if projective divisor w_h <= 0 (horizon/behind-camera singularity).
        """
        pt = np.array([u, v, 1.0], dtype=np.float64)
        res = self.matrix @ pt
        if abs(res[2]) < 1e-6 or res[2] <= 0:
            raise ValueError(f"Point ({u}, {v}) maps near or behind projective horizon (w={res[2]:.4f}).")
        x = float(res[0] / res[2])
        y = float(res[1] / res[2])
        if not (math.isfinite(x) and math.isfinite(y)):
            raise ValueError("Non-finite projected coordinate.")
        in_bounds = True
        if bounds_wh is not None:
            bw, bh = bounds_wh
            in_bounds = (0.0 <= x <= float(bw)) and (0.0 <= y <= float(bh))
        return round(x, 2), round(y, 2), in_bounds
