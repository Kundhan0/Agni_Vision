"""Pydantic schemas for Agni Vision AI Phase 6 API."""

from typing import List, Optional
from pydantic import BaseModel, Field


class CameraConnectRequest(BaseModel):
    camera_id: str
    name: str
    zone: str = "GENERAL_FLOOR"
    source_type: str = "file"  # file | webcam | rtsp | synthetic
    source: str
    fps_limit: int = 12
    frame_skip: int = 1
    confidence_threshold: float = 0.30
    tracker_algorithm: str = "bytetrack"


class CameraTestRequest(BaseModel):
    source_type: str
    source: str


class BlueprintCalibrationRequest(BaseModel):
    camera_id: str
    floor_id: str = "BLDG_A_F1"
    position_px: List[float]
    height_meters: float = 4.0
    viewing_direction_deg: float = 0.0
    fov_deg: float = 75.0
    image_size: List[int] = Field(default_factory=lambda: [640, 480])
    image_points: List[List[float]]
    blueprint_points: List[List[float]]


class AcknowledgeRequest(BaseModel):
    reviewer_role: str = "safety_supervisor"
