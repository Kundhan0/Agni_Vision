"""Tracking state route."""

from fastapi import APIRouter, Request

router = APIRouter(prefix="/api/v1/cameras", tags=["tracking"])


@router.get("/{camera_id}/tracks")
def get_camera_tracks(camera_id: str, request: Request):
    out = request.app.state.pipeline_manager.get_camera_output(camera_id)
    if not out:
        return {"camera_id": camera_id, "tracks": [], "zone_people_counts": {}}
    return {
        "camera_id": camera_id,
        "timestamp": out["timestamp"],
        "tracks": out["tracks"],
        "zone_people_counts": out["zone_people_counts"],
    }
