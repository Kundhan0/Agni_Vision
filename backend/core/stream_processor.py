import logging
import threading
import time
import cv2
from backend.utils.video_utils import is_valid_frame

logger = logging.getLogger(__name__)


class StreamProcessor:
    """
    Threaded camera stream reader with reconnection handling, frame-rate limiting,
    and isolated error boundaries so one failed camera never crashes the server.
    """

    def __init__(
        self,
        camera_id: str,
        name: str,
        zone: str,
        source_type: str,
        source: str,
        fps_limit: int,
        frame_processor,
        on_result,
        reconnect_interval_sec: int = 5,
    ):
        self.camera_id = camera_id
        self.name = name
        self.zone = zone
        self.source_type = source_type
        self.source = source
        self.fps_limit = max(1, fps_limit)
        self.frame_processor = frame_processor
        self.on_result = on_result
        self.reconnect_interval_sec = reconnect_interval_sec

        self.status = "IDLE"  # IDLE | CONNECTING | CONNECTED | DISCONNECTED | ERROR | STOPPED
        self.last_error: str | None = None
        self.frames_processed = 0
        self.corrupt_frames = 0
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self):
        if self._thread and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._run, daemon=True, name=f"cam-{self.camera_id}")
        self._thread.start()

    def stop(self):
        self._stop_event.set()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=3.0)
        self.status = "STOPPED"

    def _open_capture(self) -> cv2.VideoCapture:
        src = int(self.source) if self.source_type == "webcam" and str(self.source).isdigit() else self.source
        cap = cv2.VideoCapture(src)
        return cap

    def _run(self):
        interval = 1.0 / self.fps_limit
        while not self._stop_event.is_set():
            self.status = "CONNECTING"
            cap = None
            try:
                cap = self._open_capture()
                if not cap.isOpened():
                    self.status = "DISCONNECTED"
                    self.last_error = f"Unable to open source: {self.source}"
                    logger.warning("[%s] %s; retrying in %ds", self.camera_id, self.last_error, self.reconnect_interval_sec)
                    time.sleep(self.reconnect_interval_sec)
                    continue

                self.status = "CONNECTED"
                self.last_error = None
                while not self._stop_event.is_set():
                    t0 = time.perf_counter()
                    ok, frame = cap.read()
                    if not ok:
                        if self.source_type == "file":
                            # Loop uploaded video cleanly for continuous testing
                            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                            ok2, frame = cap.read()
                            if not ok2:
                                break
                        else:
                            self.status = "DISCONNECTED"
                            self.last_error = "Stream read failed / disconnected"
                            break

                    if not is_valid_frame(frame):
                        self.corrupt_frames += 1
                        continue

                    result = self.frame_processor.process(frame, self.camera_id, self.zone, use_tracking=True)
                    if result is not None:
                        self.frames_processed += 1
                        self.on_result(result)

                    elapsed = time.perf_counter() - t0
                    if elapsed < interval:
                        time.sleep(interval - elapsed)
            except Exception as exc:
                self.status = "ERROR"
                self.last_error = str(exc)
                logger.exception("[%s] Stream error: %s", self.camera_id, exc)
                time.sleep(self.reconnect_interval_sec)
            finally:
                if cap is not None:
                    cap.release()
