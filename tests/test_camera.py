import time
import numpy as np
from backend.core.camera_manager import CameraManager
from backend.utils.video_utils import is_valid_frame


class _DummyProcessor:
    def process(self, frame, camera_id, zone_default, use_tracking=True):
        return {"camera_id": camera_id, "fps": 10.0}


def test_corrupt_frame_and_disconnected_camera_resilience():
    assert is_valid_frame(None) is False
    assert is_valid_frame(np.zeros((4, 4, 3), dtype=np.uint8)) is False
    assert is_valid_frame(np.zeros((120, 160, 3), dtype=np.uint8)) is True

    cm = CameraManager(frame_processor=_DummyProcessor(), on_result=lambda r: None)
    # Invalid RTSP / missing file should not crash server
    cm.add_camera("BAD_CAM", "Bad", "FLOOR", "rtsp", "rtsp://127.0.0.1:59999/nonexistent", fps_limit=5)
    time.sleep(0.3)
    cams = cm.list_cameras()
    assert len(cams) == 1
    assert cams[0]["status"] in ("CONNECTING", "DISCONNECTED", "ERROR")
    cm.shutdown_all()
