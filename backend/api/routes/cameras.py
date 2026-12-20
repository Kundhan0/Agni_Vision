from pathlib import Path
import shutil
import uuid
from fastapi import APIRouter, File, Form, HTTPException, Request, UploadFile
from backend.schemas.events import CameraConfigRequest

router = APIRouter(prefix="/api/cameras", tags=["cameras"])


@router.get("")
def list_cameras(request: Request):
    return {"cameras": request.app.state.camera_service.list_cameras()}


@router.post("")
def add_camera(req: CameraConfigRequest, request: Request):
    cam = request.app.state.camera_service.add_camera(req.model_dump())
    return {"camera": cam}


@router.post("/upload-video")
async def upload_video(
    request: Request,
    file: UploadFile = File(...),
    camera_id: str = Form("CAM_VIDEO_01"),
    name: str = Form("Uploaded Factory Video"),
    zone: str = Form("FURNACE_ROOM"),
    fps_limit: int = Form(10),
):
    upload_dir = Path(request.app.state.base_dir) / "logs" / "uploads"
    upload_dir.mkdir(parents=True, exist_ok=True)
    safe_name = f"{uuid.uuid4().hex[:8]}_{Path(file.filename or 'video.mp4').name}"
    dest = upload_dir / safe_name
    with open(dest, "wb") as f:
        shutil.copyfileobj(file.file, f)

    cam = request.app.state.camera_service.add_camera({
        "camera_id": camera_id,
        "name": name,
        "zone": zone,
        "source_type": "file",
        "source": str(dest),
        "fps_limit": fps_limit,
    })
    return {"camera": cam, "saved_path": str(dest)}


@router.post("/{camera_id}/start")
def start_camera(camera_id: str, request: Request):
    if not request.app.state.camera_service.start_camera(camera_id):
        raise HTTPException(status_code=404, detail="Camera not found")
    return {"status": "started", "camera_id": camera_id}


@router.post("/{camera_id}/stop")
def stop_camera(camera_id: str, request: Request):
    if not request.app.state.camera_service.stop_camera(camera_id):
        raise HTTPException(status_code=404, detail="Camera not found")
    return {"status": "stopped", "camera_id": camera_id}


@router.delete("/{camera_id}")
def delete_camera(camera_id: str, request: Request):
    if not request.app.state.camera_service.remove_camera(camera_id):
        raise HTTPException(status_code=404, detail="Camera not found")
    return {"status": "removed", "camera_id": camera_id}
