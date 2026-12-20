"""BoT-SORT multi-object tracker wrapper using Ultralytics YOLO tracking (with GMC)."""

import tempfile
import numpy as np
import torch
import yaml
from ultralytics import YOLO


class BoTSORTTracker:
    """Camera-isolated BoT-SORT tracker with Global Motion Compensation (sparseOptFlow)."""

    def __init__(
        self,
        weights_path: str = "weights/phase2_best.pt",
        conf: float = 0.30,
        iou: float = 0.45,
        imgsz: int = 640,
        device: str = "auto",
        tracker_params: dict | None = None,
    ) -> None:
        self.weights_path = str(weights_path)
        self.conf = conf
        self.iou = iou
        self.imgsz = imgsz
        self.device = ("cuda:0" if torch.cuda.is_available() else "cpu") if device == "auto" else device
        self.model = YOLO(self.weights_path)
        self.names = self.model.names
        self.tracker_cfg_path = self._write_tracker_yaml(tracker_params or {})
        # Warm up predictor in track mode on creator thread so setup_model/deepcopy never runs on a worker thread
        self.model.track(
            source=np.zeros((64, 64, 3), dtype=np.uint8),
            conf=self.conf,
            iou=self.iou,
            imgsz=self.imgsz,
            device=self.device,
            persist=True,
            tracker=self.tracker_cfg_path,
            verbose=False,
        )
        if getattr(self.model, "predictor", None) is not None and hasattr(self.model.predictor, "trackers"):
            for tr in self.model.predictor.trackers:
                tr.reset()

    def _write_tracker_yaml(self, params: dict) -> str:
        cfg = {
            "tracker_type": "botsort",
            "track_high_thresh": params.get("track_high_thresh", 0.30),
            "track_low_thresh": params.get("track_low_thresh", 0.10),
            "new_track_thresh": params.get("new_track_thresh", 0.30),
            "track_buffer": params.get("track_buffer", 30),
            "match_thresh": params.get("match_thresh", 0.80),
            "fuse_score": params.get("fuse_score", True),
            "gmc_method": params.get("gmc_method", "sparseOptFlow"),
            "proximity_thresh": params.get("proximity_thresh", 0.50),
            "appearance_thresh": params.get("appearance_thresh", 0.80),
            "with_reid": params.get("with_reid", False),
            "model": "auto",
        }
        tmp = tempfile.NamedTemporaryFile(mode="w", suffix="_botsort.yaml", delete=False)
        yaml.safe_dump(cfg, tmp, sort_keys=False)
        tmp.close()
        return tmp.name

    def reset(self) -> None:
        self.model = YOLO(self.weights_path)

    def update(self, frame: np.ndarray, classes: list[int] | None = None) -> list[dict]:
        """Run detection + BoT-SORT association on a single BGR frame."""
        results = self.model.track(
            source=frame,
            conf=self.conf,
            iou=self.iou,
            imgsz=self.imgsz,
            device=self.device,
            persist=True,
            tracker=self.tracker_cfg_path,
            classes=classes,
            verbose=False,
        )
        return self._parse(results)

    def _parse(self, results) -> list[dict]:
        tracks: list[dict] = []
        if not results or results[0].boxes is None:
            return tracks
        boxes = results[0].boxes
        for i in range(len(boxes)):
            tid = int(boxes.id[i].item()) if boxes.id is not None else None
            if tid is None:
                continue
            cls_id = int(boxes.cls[i].item())
            conf = float(boxes.conf[i].item())
            x1, y1, x2, y2 = [round(float(v), 2) for v in boxes.xyxy[i].cpu().tolist()]
            tracks.append({
                "track_id": tid,
                "class_id": cls_id,
                "class_name": self.names.get(cls_id, str(cls_id)),
                "confidence": round(conf, 4),
                "bbox": [x1, y1, x2, y2],
            })
        return tracks
