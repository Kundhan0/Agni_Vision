"""
phase1_detector.py
Clean wrapper around the Phase 1 4-class Industrial Object & PPE Detector
(person, forklift, hardhat, no_hardhat).
"""

from pathlib import Path
import torch
from ultralytics import YOLO


class Phase1Detector:
    def __init__(self, weights_path: str, conf: float = 0.25, iou: float = 0.45, imgsz: int = 640, device: str | None = None):
        self.weights_path = str(Path(weights_path))
        self.conf = conf
        self.iou = iou
        self.imgsz = imgsz
        self.device = device or ("cuda:0" if torch.cuda.is_available() else "cpu")
        self.model = YOLO(self.weights_path)
        self.names = self.model.names

    def predict_frame(self, source, conf: float | None = None):
        c = self.conf if conf is None else conf
        results = self.model.predict(
            source=source,
            conf=c,
            iou=self.iou,
            imgsz=self.imgsz,
            device=self.device,
            verbose=False,
        )
        return results
