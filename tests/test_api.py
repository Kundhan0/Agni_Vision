import cv2
import numpy as np
from fastapi.testclient import TestClient
from backend.main import app


def test_api_health_zones_and_image_inference():
    with TestClient(app) as client:
        r = client.get("/health")
        assert r.status_code == 200
        assert r.json()["advisory_only"] is True

        # Low-light synthetic test frame
        low_light = np.full((320, 480, 3), 12, dtype=np.uint8)
        ok, buf = cv2.imencode(".jpg", low_light)
        assert ok
        r2 = client.post(
            "/api/detection/image",
            files={"file": ("low_light.jpg", buf.tobytes(), "image/jpeg")},
            data={"camera_id": "TEST_CAM", "zone": "FURNACE_ROOM"},
        )
        assert r2.status_code == 200
        assert "detections" in r2.json()

        r3 = client.get("/api/zones")
        assert r3.status_code == 200
        assert len(r3.json()["zones"]) >= 1

        # Multi-camera registration + WebSocket live endpoint
        for cid in ("CAM_A", "CAM_B"):
            rc = client.post("/api/cameras", json={
                "camera_id": cid,
                "name": f"Test {cid}",
                "zone": "FURNACE_ROOM",
                "source_type": "file",
                "source": "reports/agni_demo_annotated.mp4",
                "fps_limit": 5,
            })
            assert rc.status_code == 200

        rcams = client.get("/api/cameras")
        assert len(rcams.json()["cameras"]) >= 2

        with client.websocket_connect("/ws/live") as ws:
            ws.send_text("ping")

        for cid in ("CAM_A", "CAM_B"):
            client.delete(f"/api/cameras/{cid}")
