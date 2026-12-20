"""Activity recognition route."""

from fastapi import APIRouter, Request

router = APIRouter(prefix="/api/v1/cameras", tags=["activities"])


@router.get("/{camera_id}/activities")
def get_camera_activities(camera_id: str, request: Request):
    out = request.app.state.pipeline_manager.get_camera_output(camera_id)
    if not out:
        return {"camera_id": camera_id, "activities": []}
    return {
        "camera_id": camera_id,
        "timestamp": out["timestamp"],
        "activities": out["activities"],
    }
