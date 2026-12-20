import logging
from pathlib import Path
import numpy as np
import torch
from ultralytics import YOLO

logger = logging.getLogger(__name__)


class ObjectDetector:
    def __init__(self, weights_path: str, fallback_weights: str = "yolo11n.pt", conf: float = 0.35, iou: float = 0.45, imgsz: int = 640, device: str | None = None):
        self.device = device or ("cuda:0" if torch.cuda.is_available() else "cpu")
        self.conf = conf
        self.iou = iou
        self.imgsz = imgsz
        wpath = Path(weights_path)
        if wpath.exists():
            self.model = YOLO(str(wpath))
            self.model_status = "fine_tuned"
            self.weights_used = str(wpath)
        else:
            self.model = YOLO(fallback_weights)
            self.model_status = "pretrained_fallback"
            self.weights_used = fallback_weights
        logger.info("ObjectDetector initialized (%s: %s on %s)", self.model_status, self.weights_used, self.device)

    def detect(self, frame: np.ndarray) -> list[dict]:
        results = self.model.predict(
            frame, conf=self.conf, iou=self.iou, imgsz=self.imgsz, device=self.device, verbose=False
        )
        return self._parse_results(results)

    def track(self, frame: np.ndarray, tracker_cfg: str = "bytetrack.yaml") -> list[dict]:
        results = self.model.track(
            frame,
            conf=self.conf,
            iou=self.iou,
            imgsz=self.imgsz,
            device=self.device,
            persist=True,
            tracker=tracker_cfg,
            verbose=False,
        )
        return self._parse_results(results)

    def _parse_results(self, results) -> list[dict]:
        items = []
        if not results:
            return items
        r = results[0]
        names = r.names
        if r.boxes is None:
            return items
        boxes = r.boxes
        for i in range(len(boxes)):
            xyxy = boxes.xyxy[i].cpu().tolist()
            cls_id = int(boxes.cls[i].item())
            conf = float(boxes.conf[i].item())
            tid = int(boxes.id[i].item()) if boxes.id is not None else None
            items.append({
                "class_id": cls_id,
                "class_name": names.get(cls_id, str(cls_id)),
                "confidence": round(conf, 4),
                "bbox": {"x1": xyxy[0], "y1": xyxy[1], "x2": xyxy[2], "y2": xyxy[3]},
                "track_id": tid,
                "source_model": "detection",
            })
        return items
