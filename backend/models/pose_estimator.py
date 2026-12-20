import logging
from pathlib import Path
import numpy as np
import torch
from ultralytics import YOLO

logger = logging.getLogger(__name__)


class PoseEstimator:
    def __init__(self, weights_path: str = "model_weights/pose/yolo11n-pose.pt", conf: float = 0.35, device: str | None = None):
        self.device = device or ("cuda:0" if torch.cuda.is_available() else "cpu")
        self.conf = conf
        wpath = Path(weights_path)
        wpath.parent.mkdir(parents=True, exist_ok=True)
        model_arg = str(wpath) if wpath.exists() else "yolo11n-pose.pt"
        try:
            self.model = YOLO(model_arg)
            self.available = True
        except Exception as exc:
            logger.warning("PoseEstimator failed to load %s: %s", model_arg, exc)
            self.model = None
            self.available = False

    def estimate(self, frame: np.ndarray) -> list[dict]:
        if not self.available or self.model is None:
            return []
        results = self.model.predict(frame, conf=self.conf, device=self.device, verbose=False)
        poses = []
        if not results or results[0].keypoints is None or results[0].boxes is None:
            return poses
        r = results[0]
        kpts = r.keypoints.xy.cpu().numpy()
        kconf = r.keypoints.conf.cpu().numpy() if r.keypoints.conf is not None else None
        boxes = r.boxes.xyxy.cpu().numpy()
        for i in range(len(boxes)):
            poses.append({
                "bbox": boxes[i].tolist(),
                "keypoints": kpts[i].tolist(),  # 17 x [x, y]
                "keypoint_conf": kconf[i].tolist() if kconf is not None else [1.0] * len(kpts[i]),
            })
        return poses
