import numpy as np
from backend.core.frame_processor import FrameProcessor


class InferenceService:
    def __init__(self, frame_processor: FrameProcessor, event_service):
        self.frame_processor = frame_processor
        self.event_service = event_service
        self.latest_results: dict[str, dict] = {}
        self.metrics_snapshot: dict = {
            "fps": 0.0,
            "latency_ms": 0.0,
            "gpu_memory_mb": 0.0,
            "tracked_people_count": 0,
        }

    def process_single_frame(self, frame: np.ndarray, camera_id: str = "UPLOAD_IMG", zone: str = "GENERAL_FLOOR") -> dict | None:
        res = self.frame_processor.process(frame, camera_id=camera_id, zone_default=zone, use_tracking=False)
        if res:
            self.record_result(res)
        return res

    def record_result(self, res: dict):
        self.latest_results[res["camera_id"]] = res
        self.event_service.add_events(res.get("new_events", []), res.get("natural_language_log", []))
        self.metrics_snapshot = {
            "fps": res.get("fps", 0.0),
            "latency_ms": res.get("latency_ms", 0.0),
            "gpu_memory_mb": res.get("gpu_memory_mb", 0.0),
            "tracked_people_count": res.get("tracked_people_count", 0),
        }
