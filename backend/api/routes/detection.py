from fastapi import APIRouter, File, Form, HTTPException, Request, UploadFile
from backend.utils.image_utils import decode_image_bytes

router = APIRouter(prefix="/api/detection", tags=["detection"])


@router.post("/image")
async def detect_image(
    request: Request,
    file: UploadFile = File(...),
    camera_id: str = Form("UPLOAD_IMG"),
    zone: str = Form("GENERAL_FLOOR"),
):
    raw = await file.read()
    img = decode_image_bytes(raw)
    if img is None:
        raise HTTPException(status_code=400, detail="Invalid or corrupted image file")
    res = request.app.state.inference_service.process_single_frame(img, camera_id=camera_id, zone=zone)
    if res is None:
        raise HTTPException(status_code=400, detail="Frame rejected by validator")
    return res


@router.get("/status")
def model_status(request: Request):
    fp = request.app.state.frame_processor
    return {
        "object_detector": {
            "status": fp.detector.model_status,
            "weights": fp.detector.weights_used,
            "device": fp.detector.device,
        },
        "ppe_detector": {
            "status": fp.ppe_detector.model_status,
            "available": fp.ppe_detector.available,
        },
        "pose_estimator": {
            "available": fp.pose_estimator.available,
        },
        "activity_classifier": {
            "status": "temporal_pose_kinematics",
            "experimental_lstm": "requires_video_dataset",
        },
    }
