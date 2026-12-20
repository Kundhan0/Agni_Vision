import logging
from backend.core.stream_processor import StreamProcessor

logger = logging.getLogger(__name__)


class CameraManager:
    def __init__(self, frame_processor, on_result):
        self.frame_processor = frame_processor
        self.on_result = on_result
        self.streams: dict[str, StreamProcessor] = {}

    def add_camera(self, camera_id: str, name: str, zone: str, source_type: str, source: str, fps_limit: int = 12, auto_start: bool = True) -> dict:
        if camera_id in self.streams:
            self.streams[camera_id].stop()
        sp = StreamProcessor(
            camera_id=camera_id,
            name=name,
            zone=zone,
            source_type=source_type,
            source=source,
            fps_limit=fps_limit,
            frame_processor=self.frame_processor,
            on_result=self.on_result,
        )
        self.streams[camera_id] = sp
        if auto_start and source:
            sp.start()
        return self.get_camera_status(camera_id)

    def start_camera(self, camera_id: str) -> bool:
        sp = self.streams.get(camera_id)
        if not sp:
            return False
        sp.start()
        return True

    def stop_camera(self, camera_id: str) -> bool:
        sp = self.streams.get(camera_id)
        if not sp:
            return False
        sp.stop()
        return True

    def remove_camera(self, camera_id: str) -> bool:
        sp = self.streams.pop(camera_id, None)
        if not sp:
            return False
        sp.stop()
        return True

    def get_camera_status(self, camera_id: str) -> dict:
        sp = self.streams[camera_id]
        return {
            "camera_id": sp.camera_id,
            "name": sp.name,
            "zone": sp.zone,
            "source_type": sp.source_type,
            "source": sp.source,
            "fps_limit": sp.fps_limit,
            "status": sp.status,
            "last_error": sp.last_error,
            "frames_processed": sp.frames_processed,
            "corrupt_frames": sp.corrupt_frames,
        }

    def list_cameras(self) -> list[dict]:
        return [self.get_camera_status(cid) for cid in self.streams]

    def active_count(self) -> int:
        return sum(1 for sp in self.streams.values() if sp.status in ("CONNECTED", "CONNECTING"))

    def shutdown_all(self):
        for sp in self.streams.values():
            sp.stop()
        logger.info("All camera streams gracefully shut down.")
