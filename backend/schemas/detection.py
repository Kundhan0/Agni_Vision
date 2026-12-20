from typing import List, Optional
from pydantic import BaseModel, Field


class BBox(BaseModel):
    x1: float
    y1: float
    x2: float
    y2: float


class DetectionItem(BaseModel):
    class_id: int
    class_name: str
    confidence: float
    bbox: BBox
    track_id: Optional[int] = None
    source_model: str = "detection"


class DetectionResponse(BaseModel):
    camera_id: str
    timestamp: str
    frame_index: int
    image_width: int
    image_height: int
    latency_ms: float
    detections: List[DetectionItem] = Field(default_factory=list)
    annotated_image_b64: Optional[str] = None
