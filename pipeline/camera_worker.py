"""Asynchronous per-camera processing worker thread with reconnect & error isolation."""

import logging
import threading
import time

from camera.camera_connection import CameraConnection
from camera.frame_reader import FrameReader, is_valid_frame
from pipeline.frame_processor import UnifiedFrameProcessor
from pipeline.resource_manager import ResourceManager

logger = logging.getLogger(__name__)


class CameraWorker:
    """Independent worker thread for one camera stream; never blocks other cameras."""

    def __init__(
        self,
        connection: CameraConnection,
        resources: ResourceManager,
        processor: UnifiedFrameProcessor,
        on_result,
    ) -> None:
        self.conn = connection
        self.res = resources
        self.processor = processor
        self.on_result = on_result

        self.tracker = resources.create_camera_tracker(
            connection.tracker_algorithm, connection.confidence_threshold
        )
        self.components = resources.create_camera_components()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self.latest_output: dict | None = None

    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(
            target=self._run, daemon=True, name=f"worker-{self.conn.camera_id}"
        )
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=3.0)
        self.conn.status = "STOPPED"

    def _run(self) -> None:
        cfg_pipe = self.res.cfg["pipeline"]
        pose_interval = int(cfg_pipe.get("pose_interval", 2))
        spatial_interval = int(cfg_pipe.get("spatial_interval", 1))
        reconnect_sec = float(cfg_pipe.get("reconnect_interval_sec", 4.0))
        interval = 1.0 / max(1, self.conn.fps_limit)

        while not self._stop_event.is_set():
            self.conn.status = "CONNECTING"
            reader = FrameReader(self.conn.source_type, self.conn.source)
            try:
                if not reader.open():
                    self.conn.status = "DISCONNECTED"
                    self.conn.last_error = "Unable to open camera source"
                    self.conn.reconnect_count += 1
                    time.sleep(reconnect_sec)
                    continue

                self.conn.status = "CONNECTED"
                self.conn.last_error = None
                raw_idx = 0
                proc_idx = 0

                while not self._stop_event.is_set():
                    t0 = time.perf_counter()
                    ok, frame = reader.read()
                    if not ok:
                        self.conn.status = "DISCONNECTED"
                        self.conn.last_error = "Stream read failed"
                        self.conn.reconnect_count += 1
                        break

                    raw_idx += 1
                    self.conn.frames_read += 1
                    if not is_valid_frame(frame):
                        self.conn.corrupt_frames += 1
                        continue

                    if (raw_idx - 1) % max(1, self.conn.frame_skip) != 0:
                        continue

                    proc_idx += 1
                    out = self.processor.process_frame(
                        frame=frame,
                        camera_id=self.conn.camera_id,
                        tracker=self.tracker,
                        components=self.components,
                        frame_counter=proc_idx,
                        pose_interval=pose_interval,
                        spatial_interval=spatial_interval,
                        use_tracking=True,
                    )
                    if out is not None:
                        self.latest_output = out
                        self.on_result(out)

                    elapsed = time.perf_counter() - t0
                    if elapsed < interval:
                        time.sleep(interval - elapsed)
            except Exception as exc:
                self.conn.status = "ERROR"
                self.conn.last_error = str(exc)
                logger.exception("Worker error on %s", self.conn.camera_id)
                time.sleep(reconnect_sec)
            finally:
                reader.close()
