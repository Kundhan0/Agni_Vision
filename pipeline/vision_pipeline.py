"""High-level VisionPipeline entrypoint for single-frame and camera-stream inference."""

import numpy as np
from pipeline.frame_processor import UnifiedFrameProcessor
from pipeline.resource_manager import ResourceManager


class VisionPipeline:
    """Coordinates unified frame inference using ResourceManager."""

    def __init__(self, resources: ResourceManager) -> None:
        self.resources = resources
        self.processor = UnifiedFrameProcessor(resources)
        self._single_frame_components: dict[str, dict] = {}
        self._single_frame_trackers: dict[str, object] = {}

    def infer_image(self, frame: np.ndarray, camera_id: str = "API_UPLOAD", conf: float | None = None) -> dict | None:
        if camera_id not in self._single_frame_trackers:
            c = conf if conf is not None else self.resources.cfg["models"]["confidence_threshold"]
            self._single_frame_trackers[camera_id] = self.resources.create_camera_tracker("bytetrack", c)
            self._single_frame_components[camera_id] = self.resources.create_camera_components()
        return self.processor.process_frame(
            frame=frame,
            camera_id=camera_id,
            tracker=self._single_frame_trackers[camera_id],
            components=self._single_frame_components[camera_id],
            frame_counter=1,
            pose_interval=1,
            spatial_interval=1,
            use_tracking=False,
        )
