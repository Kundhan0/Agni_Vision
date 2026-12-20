from pathlib import Path
import cv2
import numpy as np
from backend.models.object_detector import ObjectDetector
from backend.models.ppe_detector import PPEDetector


def test_detection_and_ppe_inference():
    base = Path(__file__).resolve().parent.parent
    det = ObjectDetector(str(base / "model_weights" / "detection" / "best.pt"))
    ppe = PPEDetector(str(base / "model_weights" / "ppe" / "best.pt"))

    # Find a real validation image if available, else blank frame
    data_dir = base.parent / "agni-vision-data" / "datasets" / "processed" / "ppe" / "hf_hard_hat_detection" / "images"
    imgs = list(data_dir.glob("*.jpg"))[:1] if data_dir.exists() else []
    frame = cv2.imread(str(imgs[0])) if imgs else np.zeros((480, 640, 3), dtype=np.uint8)

    det_res = det.detect(frame)
    ppe_res = ppe.detect(frame)
    assert isinstance(det_res, list)
    assert isinstance(ppe_res, list)
    if imgs:
        assert ppe.available
        assert len(ppe_res) > 0
