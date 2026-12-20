"""Camera registry and connectivity testing manager."""

from camera.camera_connection import CameraConnection
from camera.frame_reader import FrameReader


class CameraRegistryManager:
    """Tracks registered cameras, settings, and sanitized connectivity tests."""

    def __init__(self) -> None:
        self._connections: dict[str, CameraConnection] = {}

    def register(
        self,
        camera_id: str,
        name: str,
        zone: str,
        source_type: str,
        source: str,
        fps_limit: int = 12,
        frame_skip: int = 1,
        confidence_threshold: float = 0.30,
        tracker_algorithm: str = "bytetrack",
    ) -> CameraConnection:
        conn = CameraConnection(
            camera_id=camera_id,
            name=name,
            zone=zone,
            source_type=source_type,
            source=source,
            fps_limit=max(1, fps_limit),
            frame_skip=max(1, frame_skip),
            confidence_threshold=confidence_threshold,
            tracker_algorithm=tracker_algorithm,
            status="CONNECTING",
        )
        self._connections[camera_id] = conn
        return conn

    def get(self, camera_id: str) -> CameraConnection | None:
        return self._connections.get(camera_id)

    def remove(self, camera_id: str) -> bool:
        return self._connections.pop(camera_id, None) is not None

    def list_public(self) -> list[dict]:
        return [c.to_public_dict() for c in self._connections.values()]

    @staticmethod
    def test_connectivity(source_type: str, source: str) -> dict:
        reader = FrameReader(source_type=source_type, source=source)
        ok = reader.open()
        frame_ok = False
        if ok:
            f_ok, frame = reader.read()
            frame_ok = bool(f_ok and frame is not None)
        reader.close()
        return {"reachable": bool(ok and frame_ok), "source_type": source_type}
