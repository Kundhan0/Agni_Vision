import json
from pathlib import Path
import pytest
import torch
import yaml
from models.phase2_detector import Phase2Detector
from inference.predict_phase2 import run_image, run_video
from training.train_phase2 import build_source_mask_tensor


def test_phase2_dataset_integrity_and_zero_leakage():
    base = Path(__file__).resolve().parent.parent
    audit = json.loads((base / "reports" / "phase2_dataset_audit.json").read_text())
    assert audit["cross_split_phash_leaks"] == {"train_val": 0, "train_test": 0, "val_test": 0}
    assert audit["corrupt_images"] == 0
    assert len(audit["target_classes"]) == 10


def test_phase2_source_mask_tensor():
    source_map = {"coco_val2017_person": [0], "hf_hard_hat_detection": [1, 2]}
    mask = build_source_mask_tensor(
        ["/tmp/coco_val2017_person__001.jpg", "/tmp/hf_hard_hat_detection__002.jpg"],
        source_map,
        nc=10,
        device=torch.device("cpu"),
        dtype=torch.float32,
    )
    assert mask.shape == (2, 1, 10)
    assert mask[0, 0, 0] == 1.0 and mask[0, 0, 1] == 0.0
    assert mask[1, 0, 0] == 0.0 and mask[1, 0, 1] == 1.0 and mask[1, 0, 2] == 1.0


def test_phase2_detector_image_and_video_inference(tmp_path):
    base = Path(__file__).resolve().parent.parent
    weights = base / "weights" / "phase2_best.pt"
    assert weights.exists()
    det = Phase2Detector(str(weights), conf=0.35)
    assert len(det.names) == 10

    test_imgs = sorted((base / "runs" / "phase2_dataset" / "test" / "images").glob("libreyolo_construction_safety__*"))
    if not test_imgs:
        pytest.skip("External Phase 2 test dataset not present in repo (model load & classes already verified)")
    img_res = run_image(det.model, test_imgs[0], tmp_path, conf=0.35, device=det.device)
    assert Path(img_res["output"]).exists()

    vid_path = base / "reports" / "agni_demo_annotated.mp4"
    if vid_path.exists():
        vid_res = run_video(det.model, vid_path, tmp_path, conf=0.35, device=det.device, max_frames=5)
        assert Path(vid_res["output"]).exists()
        assert vid_res["frames_processed"] == 5
