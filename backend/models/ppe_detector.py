import logging
from pathlib import Path
import numpy as np
import torch
from ultralytics import YOLO

logger = logging.getLogger(__name__)


class PPEDetector:
    def __init__(self, weights_path: str, conf: float = 0.35, iou: float = 0.45, imgsz: int = 640, device: str | None = None):
        self.device = device or ("cuda:0" if torch.cuda.is_available() else "cpu")
        self.conf = conf
        self.iou = iou
        self.imgsz = imgsz
        wpath = Path(weights_path)
        self.available = wpath.exists()
        self.model = YOLO(str(wpath)) if self.available else None
        self.model_status = "fine_tuned" if self.available else "unavailable"
        logger.info("PPEDetector status=%s (%s)", self.model_status, weights_path)

    def detect(self, frame: np.ndarray) -> list[dict]:
        if not self.available or self.model is None:
            return []
        results = self.model.predict(
            frame, conf=self.conf, iou=self.iou, imgsz=self.imgsz, device=self.device, verbose=False
        )
        items = []
        if not results or results[0].boxes is None:
            return items
        r = results[0]
        names = r.names
        for i in range(len(r.boxes)):
            xyxy = r.boxes.xyxy[i].cpu().tolist()
            cls_id = int(r.boxes.cls[i].item())
            conf = float(r.boxes.conf[i].item())
            items.append({
                "class_id": cls_id,
                "class_name": names.get(cls_id, str(cls_id)),
                "confidence": round(conf, 4),
                "bbox": {"x1": xyxy[0], "y1": xyxy[1], "x2": xyxy[2], "y2": xyxy[3]},
                "track_id": None,
                "source_model": "ppe",
            })
        return items
