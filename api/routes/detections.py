"""Detection endpoints (per-camera latest detections and single-image upload inference)."""

import cv2
import numpy as np
from fastapi import APIRouter, File, Form, HTTPException, Request, UploadFile

router = APIRouter(prefix="/api/v1", tags=["detections"])


@router.get("/cameras/{camera_id}/detections")
def get_camera_detections(camera_id: str, request: Request):
    out = request.app.state.pipeline_manager.get_camera_output(camera_id)
    if not out:
        return {"camera_id": camera_id, "detections": [], "timestamp": None}
    return {
        "camera_id": camera_id,
        "timestamp": out["timestamp"],
        "detections": out["detections"],
    }


@router.post("/detections/image")
async def detect_uploaded_image(
    request: Request,
    file: UploadFile = File(...),
    camera_id: str = Form("CAM_001"),
    conf: float = Form(0.30),
):
    raw = await file.read()
    arr = np.frombuffer(raw, dtype=np.uint8)
    frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if frame is None:
        raise HTTPException(status_code=400, detail="Invalid or corrupted image")
    res = request.app.state.pipeline_manager.vision_pipeline.infer_image(
        frame, camera_id=camera_id, conf=conf
    )
    if res is None:
        raise HTTPException(status_code=400, detail="Frame rejected")
    # Also store in latest_by_camera & broadcast so dashboard immediately renders
    request.app.state.pipeline_manager._handle_worker_output(res)
    return res
