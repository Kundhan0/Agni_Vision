"""Resilient OpenCV frame reader with validation and synthetic stream support."""

import hashlib
from pathlib import Path
import shutil
import subprocess
import tempfile
import cv2
import numpy as np


def is_valid_frame(frame: np.ndarray | None) -> bool:
    if frame is None or not isinstance(frame, np.ndarray) or frame.size == 0:
        return False
    if len(frame.shape) < 2 or frame.shape[0] < 16 or frame.shape[1] < 16:
        return False
    return True


class FrameReader:
    """Wraps cv2.VideoCapture for RTSP, local video files, webcams, or synthetic test frames."""

    def __init__(self, source_type: str, source: str) -> None:
        self.source_type = source_type
        self.source = source
        self.cap: cv2.VideoCapture | None = None
        self._synth_idx = 0

    def open(self) -> bool:
        if self.source_type == "synthetic":
            return True
        src = int(self.source) if (self.source_type == "webcam" and str(self.source).isdigit()) else self.source
        if self.source_type == "file" and isinstance(src, str) and src.lower().endswith(".avi") and shutil.which("ffmpeg"):
            digest = hashlib.md5(src.encode()).hexdigest()[:10]
            cached_mp4 = Path(tempfile.gettempdir()) / f"agni_norm_{digest}.mp4"
            if not cached_mp4.exists():
                subprocess.run(
                    [
                        "ffmpeg", "-y", "-v", "error", "-i", src,
                        "-c:v", "libx264", "-preset", "veryfast", "-pix_fmt", "yuv420p",
                        "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2", "-an", str(cached_mp4),
                    ],
                    check=True,
                    capture_output=True,
                )
            src = str(cached_mp4)
        self.cap = cv2.VideoCapture(src)
        return bool(self.cap and self.cap.isOpened())

    def read(self) -> tuple[bool, np.ndarray | None]:
        if self.source_type == "synthetic":
            self._synth_idx += 1
            frame = np.full((480, 640, 3), 120, dtype=np.uint8)
            x = (self._synth_idx * 12) % 520
            cv2.rectangle(frame, (x, 160), (x + 60, 320), (40, 180, 80), -1)
            return True, frame

        if self.cap is None or not self.cap.isOpened():
            return False, None
        ok, frame = self.cap.read()
        if not ok and self.source_type == "file":
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ok, frame = self.cap.read()
        return ok, frame

    def close(self) -> None:
        if self.cap is not None:
            self.cap.release()
            self.cap = None
