import cv2
import numpy as np


def is_valid_frame(frame: np.ndarray | None) -> bool:
    if frame is None or not isinstance(frame, np.ndarray) or frame.size == 0:
        return False
    if len(frame.shape) < 2 or frame.shape[0] < 16 or frame.shape[1] < 16:
        return False
    return True


def create_video_writer(out_path: str, fps: float, width: int, height: int) -> cv2.VideoWriter:
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    return cv2.VideoWriter(out_path, fourcc, max(1.0, fps), (width, height))
