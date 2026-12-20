"""Phase 4 Pose Estimation wrapper using YOLO11-Pose."""

from pathlib import Path
import numpy as np
import torch
from ultralytics import YOLO


class Phase4PoseEstimator:
    """Extracts 17-keypoint COCO pose estimations and matches them to tracked worker bounding boxes."""

    def __init__(
        self,
        weights_path: str = "model_weights/pose/yolo11n-pose.pt",
        conf: float = 0.35,
        imgsz: int = 640,
        device: str = "auto",
    ) -> None:
        self.weights_path = str(weights_path)
        self.conf = conf
        self.imgsz = imgsz
        self.device = ("cuda:0" if torch.cuda.is_available() else "cpu") if device == "auto" else device
        wpath = Path(self.weights_path)
        self.model = YOLO(str(wpath) if wpath.exists() else "yolo11n-pose.pt")
        # Warm up predictor on creator thread
        self.model.predict(
            source=np.zeros((64, 64, 3), dtype=np.uint8),
            conf=self.conf,
            imgsz=self.imgsz,
            device=self.device,
            verbose=False,
        )

    def estimate(self, frame: np.ndarray) -> list[dict]:
        """Run pose estimation on a BGR frame."""
        results = self.model.predict(
            source=frame,
            conf=self.conf,
            imgsz=self.imgsz,
            device=self.device,
            verbose=False,
        )
        poses: list[dict] = []
        if not results or results[0].keypoints is None or results[0].boxes is None:
            return poses
        r = results[0]
        kpts_xy = r.keypoints.xy.cpu().numpy()
        kpts_cf = r.keypoints.conf.cpu().numpy() if r.keypoints.conf is not None else None
        boxes = r.boxes.xyxy.cpu().numpy()
        for i in range(len(boxes)):
            poses.append({
                "bbox": [round(float(v), 2) for v in boxes[i].tolist()],
                "keypoints": kpts_xy[i].tolist(),
                "keypoint_conf": kpts_cf[i].tolist() if kpts_cf is not None else [1.0] * len(kpts_xy[i]),
            })
        return poses

    @staticmethod
    def match_pose_to_bbox(person_bbox: list[float], poses: list[dict]) -> dict | None:
        """Match the closest pose skeleton to a tracked person bounding box via IoU / center distance."""
        px1, py1, px2, py2 = person_bbox
        pcx, pcy = (px1 + px2) / 2.0, (py1 + py2) / 2.0
        best_pose = None
        best_score = -1.0

        for pose in poses:
            bx1, by1, bx2, by2 = pose["bbox"]
            ix1, iy1 = max(px1, bx1), max(py1, by1)
            ix2, iy2 = min(px2, bx2), min(py2, by2)
            inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
            union = max(1e-6, (px2 - px1) * (py2 - py1) + (bx2 - bx1) * (by2 - by1) - inter)
            iou = inter / union
            bcx, bcy = (bx1 + bx2) / 2.0, (by1 + by2) / 2.0
            dist = abs(pcx - bcx) + abs(pcy - bcy)
            score = iou - 0.001 * dist
            if iou > 0.20 and score > best_score:
                best_score = score
                best_pose = pose
        return best_pose
