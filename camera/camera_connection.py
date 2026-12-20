"""Camera connection descriptor with credential redaction and health state."""

import re
from dataclasses import dataclass, field


def redact_source(source: str) -> str:
    """Masks user:password credentials in RTSP/HTTP URLs and hides internal host paths."""
    if "://" in source:
        return re.sub(r"://[^/@]+@", "://***@", source)
    if "/" in source or "\\" in source:
        return f"local:{source.replace('\\', '/').split('/')[-1]}"
    return source


@dataclass
class CameraConnection:
    camera_id: str
    name: str
    zone: str
    source_type: str  # file | webcam | rtsp | synthetic
    source: str
    fps_limit: int = 12
    frame_skip: int = 1
    confidence_threshold: float = 0.30
    tracker_algorithm: str = "bytetrack"
    status: str = "DISCONNECTED"  # DISCONNECTED | CONNECTING | CONNECTED | ERROR | STOPPED
    last_error: str | None = None
    frames_read: int = 0
    corrupt_frames: int = 0
    reconnect_count: int = 0
    extra: dict = field(default_factory=dict)

    def to_public_dict(self) -> dict:
        return {
            "camera_id": self.camera_id,
            "name": self.name,
            "zone": self.zone,
            "source_type": self.source_type,
            "source_masked": redact_source(self.source),
            "fps_limit": self.fps_limit,
            "frame_skip": self.frame_skip,
            "confidence_threshold": self.confidence_threshold,
            "tracker_algorithm": self.tracker_algorithm,
            "status": self.status,
            "last_error": self.last_error,
            "frames_read": self.frames_read,
            "corrupt_frames": self.corrupt_frames,
            "reconnect_count": self.reconnect_count,
        }
