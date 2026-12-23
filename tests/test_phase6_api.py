import time
from pathlib import Path
import cv2
import numpy as np
from fastapi.testclient import TestClient

from api.main import app
from camera import is_valid_frame, redact_source


def test_credential_redaction_and_invalid_frames():
    assert redact_source("rtsp://admin:supersecret@192.168.1.50:554/h264") == "rtsp://***@192.168.1.50:554/h264"
    assert "supersecret" not in redact_source("rtsp://admin:supersecret@192.168.1.50:554/h264")
    assert is_valid_frame(None) is False
    assert is_valid_frame(np.zeros((8, 8, 3), dtype=np.uint8)) is False
    assert is_valid_frame(np.zeros((240, 320, 3), dtype=np.uint8)) is True


def test_phase6_full_api_and_websocket():
    base = Path(__file__).resolve().parent.parent
    sample_vid_path = base / "runs" / "phase3_tracking" / "real_cctv_video5.mp4"
    use_file_source = sample_vid_path.exists()

    with TestClient(app) as client:
        assert client.get("/api/v1/health").status_code == 200
        assert client.get("/api/v1/system/info").status_code == 200
        assert len(client.get("/api/v1/models").json()["models"]) >= 3

        # Image upload detection
        test_imgs = sorted((base / "runs" / "phase2_dataset" / "test" / "images").glob("hf_forklift_detection__*"))
        if test_imgs:
            r_img = client.post(
                "/api/v1/detections/image",
                files={"file": ("test.jpg", test_imgs[0].read_bytes(), "image/jpeg")},
                data={"camera_id": "CAM_001", "conf": "0.30"},
            )
            assert r_img.status_code == 200
            assert len(r_img.json()["detections"]) >= 1

        # Multi-camera isolation + invalid RTSP resilience
        r_c1 = client.post("/api/v1/cameras/connect", json={
            "camera_id": "CAM_001",
            "name": "CCTV 01",
            "zone": "FURNACE_ROOM",
            "source_type": "file" if use_file_source else "synthetic",
            "source": str(sample_vid_path) if use_file_source else "synth_cam_01",
            "fps_limit": 15,
            "tracker_algorithm": "bytetrack",
        })
        assert r_c1.status_code == 200
        if use_file_source:
            assert r_c1.json()["camera"]["source_masked"].startswith("local:")
        else:
            assert r_c1.json()["camera"]["source_masked"]

        r_c2 = client.post("/api/v1/cameras/connect", json={
            "camera_id": "CAM_002",
            "name": "Synthetic Cam 02",
            "zone": "GENERAL_FLOOR",
            "source_type": "synthetic",
            "source": "synth",
            "fps_limit": 10,
            "tracker_algorithm": "botsort",
        })
        assert r_c2.status_code == 200

        r_bad = client.post("/api/v1/cameras/connect", json={
            "camera_id": "CAM_BAD_RTSP",
            "name": "Bad RTSP",
            "zone": "FLOOR",
            "source_type": "rtsp",
            "source": "rtsp://admin:secretpw@127.0.0.1:59998/stream",
            "fps_limit": 5,
        })
        assert r_bad.status_code == 200
        assert "secretpw" not in r_bad.json()["camera"]["source_masked"]

        # Poll up to 8s for workers to flush at least one snapshot frame
        snap_status = 404
        deadline = time.time() + 8.0
        while time.time() < deadline:
            snap_status = client.get("/api/v1/cameras/CAM_001/snapshot").status_code
            if snap_status == 200:
                break
            time.sleep(0.25)

        assert len(client.get("/api/v1/cameras").json()["cameras"]) == 3
        assert client.get("/api/v1/cameras/CAM_001/status").status_code == 200
        assert snap_status == 200
        assert client.get("/api/v1/cameras/CAM_001/detections").status_code == 200
        assert client.get("/api/v1/cameras/CAM_001/tracks").status_code == 200
        assert client.get("/api/v1/cameras/CAM_001/activities").status_code == 200
        assert client.get("/api/v1/cameras/CAM_001/spatial").status_code == 200
        assert client.get("/api/v1/blueprint").status_code == 200
        assert client.get("/api/v1/blueprint/render?floor_id=BLDG_A_F1").status_code == 200
        assert client.get("/api/v1/blueprint/objects").status_code == 200
        assert client.get("/api/v1/metrics").status_code == 200

        # Blueprint calibration POST
        r_cal = client.post("/api/v1/blueprint/calibration", json={
            "camera_id": "CAM_001",
            "floor_id": "BLDG_A_F1",
            "position_px": [780, 340],
            "image_points": [[100, 140], [540, 140], [580, 440], [60, 440]],
            "blueprint_points": [[120, 120], [720, 120], [740, 520], [100, 520]],
        })
        assert r_cal.status_code == 200
        assert r_cal.json()["calibration"]["calibrated"] is True

        # Events & acknowledgment
        evs = client.get("/api/v1/events").json()["events"]
        if evs:
            eid = evs[0]["event_id"]
            assert client.get(f"/api/v1/events/{eid}").status_code == 200
            assert client.post(f"/api/v1/events/{eid}/acknowledge", json={"reviewer_role": "safety_supervisor"}).status_code == 200

        # WebSocket /ws/vision receives live vision_update
        with client.websocket_connect("/ws/vision") as ws:
            msg = ws.receive_json()
            assert msg["type"] in ("vision_update", "heartbeat")

        for cid in ("CAM_001", "CAM_002", "CAM_BAD_RTSP"):
            assert client.post(f"/api/v1/cameras/{cid}/disconnect").status_code == 200
