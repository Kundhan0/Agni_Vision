from typing import Dict, List, Optional, Tuple
from pydantic import BaseModel, Field
from .detection import BBox


class TrackedPerson(BaseModel):
    track_id: int
    label: str  # e.g., PERSON_001
    bbox: BBox
    center: Tuple[float, float]
    confidence: float
    movement: str = "UNKNOWN"  # WALKING | RUNNING | STANDING | SITTING | FALLING | BENDING | LIFTING | UNKNOWN
    direction_deg: Optional[float] = None
    speed_px_per_frame: float = 0.0
    zone: Optional[str] = None
    trail: List[Tuple[float, float]] = Field(default_factory=list)
    frames_seen: int = 1
    frames_stationary: int = 0
    activity_confidence: float = 0.0
    ppe_status: Dict[str, str] = Field(default_factory=dict)
    reacquired: bool = False


class TrackingSummary(BaseModel):
    camera_id: str
    timestamp: str
    active_tracks: int
    lost_tracks: int
    zone_occupancy: Dict[str, int] = Field(default_factory=dict)
    people: List[TrackedPerson] = Field(default_factory=list)
