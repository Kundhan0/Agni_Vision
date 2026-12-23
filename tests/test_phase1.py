import json
from pathlib import Path
import pytest
import yaml
from models.phase1_detector import Phase1Detector
from inference.predict_phase1 import run_image, run_video


def test_phase1_dataset_integrity_and_zero_leakage():
    base = Path(__file__).resolve().parent.parent
    audit_path = base / "reports" / "phase1_dataset_audit.json"
    assert audit_path.exists()
    audit = json.loads(audit_path.read_text())
    assert audit["cross_split_phash_leaks"] == {"train_val": 0, "train_test": 0, "val_test": 0}
    assert audit["corrupt_images"] == 0
    assert set(audit["target_classes"].values()) == {"person", "forklift", "hardhat", "no_hardhat"}


def test_phase1_config_consistency():
    base = Path(__file__).resolve().parent.parent
    with open(base / "configs" / "phase1_class_mapping.yaml") as f:
        m = yaml.safe_load(f)
    with open(base / "configs" / "phase1_dataset.yaml") as f:
        d = yaml.safe_load(f)
    assert m["target_classes"] == d["names"]


def test_phase1_detector_image_and_video_inference(tmp_path):
    base = Path(__file__).resolve().parent.parent
    weights = base / "weights" / "phase1_best.pt"
    assert weights.exists()
    det = Phase1Detector(str(weights), conf=0.35)
    assert set(det.names.values()) == {"person", "forklift", "hardhat", "no_hardhat"}

    test_imgs = sorted((base / "runs" / "phase1_dataset" / "test" / "images").glob("hf_forklift_detection__*"))
    if not test_imgs:
        pytest.skip("External Phase 1 test dataset not present in repo (model load & classes already verified)")
    img_res = run_image(det.model, test_imgs[0], tmp_path, conf=0.35, device=det.device)
    assert Path(img_res["output"]).exists()
    assert len(img_res["detections"]) >= 1

    vid_path = base / "reports" / "agni_demo_annotated.mp4"
    if vid_path.exists():
        vid_res = run_video(det.model, vid_path, tmp_path, conf=0.35, device=det.device, max_frames=5)
        assert Path(vid_res["output"]).exists()
        assert vid_res["frames_processed"] == 5
