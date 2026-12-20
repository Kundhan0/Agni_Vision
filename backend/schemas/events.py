from typing import List, Optional
from pydantic import BaseModel, Field


class SafetyEvent(BaseModel):
    event_id: str
    timestamp: str
    camera_id: str
    tracking_id: Optional[str] = None
    detected_object: Optional[str] = None
    activity: Optional[str] = None
    location_zone: Optional[str] = None
    confidence: float
    severity: str  # INFO | WARNING | CRITICAL | REVIEW_REQUIRED
    event_type: str
    description: str
    evidence_image_ref: Optional[str] = None
    acknowledged: bool = False
    advisory_only: bool = True


class CameraConfigRequest(BaseModel):
    camera_id: str
    name: str
    zone: str = "UNASSIGNED"
    source_type: str  # file | webcam | rtsp
    source: str
    fps_limit: int = 12


class ZoneConfigModel(BaseModel):
    zone_id: str
    name: str
    camera_id: str
    restricted: bool = True
    max_occupancy: int = 2
    authorized_tokens: List[str] = Field(default_factory=list)
    polygon: List[List[float]] = Field(default_factory=list)


class FrameInferencePayload(BaseModel):
    camera_id: str
    zone: str
    timestamp: str
    fps: float
    latency_ms: float
    gpu_utilization_pct: Optional[float] = None
    gpu_memory_mb: Optional[float] = None
    active_cameras: int
    tracked_people_count: int
    detections: List[dict] = Field(default_factory=list)
    tracks: List[dict] = Field(default_factory=list)
    zone_occupancy: dict = Field(default_factory=dict)
    zones: List[dict] = Field(default_factory=list)
    new_events: List[SafetyEvent] = Field(default_factory=list)
    natural_language_log: List[str] = Field(default_factory=list)
    annotated_frame_b64: Optional[str] = None
