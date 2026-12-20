from .person_tracker import PersonTrackerState


class MultiObjectTracker:
    """Wrapper coordinating YOLO ByteTrack/BoT-SORT + PersonTrackerState."""

    def __init__(self, tracker_config: str = "bytetrack.yaml", trail_length: int = 30, lost_timeout_frames: int = 30):
        self.tracker_config = tracker_config
        self.person_states: dict[str, PersonTrackerState] = {}
        self.trail_length = trail_length
        self.lost_timeout_frames = lost_timeout_frames

    def get_camera_state(self, camera_id: str) -> PersonTrackerState:
        if camera_id not in self.person_states:
            self.person_states[camera_id] = PersonTrackerState(
                trail_length=self.trail_length,
                lost_timeout_frames=self.lost_timeout_frames,
            )
        return self.person_states[camera_id]

    def process_detections(self, camera_id: str, detections: list[dict]) -> tuple[list[dict], dict]:
        person_dets = [d for d in detections if d["class_name"] == "person"]
        state = self.get_camera_state(camera_id)
        return state.update(person_dets)
