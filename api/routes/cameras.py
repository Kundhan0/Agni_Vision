"""Camera connection, disconnection, status, snapshot, and video upload routes."""

from pathlib import Path
import shutil
import subprocess
import uuid
from fastapi import APIRouter, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import Response

from api.schemas.vision_schema import CameraConnectRequest, CameraTestRequest
from camera import CameraRegistryManager

router = APIRouter(prefix="/api/v1/cameras", tags=["cameras"])


@router.post("/connect")
def connect_camera(req: CameraConnectRequest, request: Request):
    pm = request.app.state.pipeline_manager
    cam = pm.connect_camera(
        camera_id=req.camera_id,
        name=req.name,
        zone=req.zone,
        source_type=req.source_type,
        source=req.source,
        fps_limit=req.fps_limit,
        frame_skip=req.frame_skip,
        confidence_threshold=req.confidence_threshold,
        tracker_algorithm=req.tracker_algorithm,
    )
    return {"camera": cam}


@router.post("/{camera_id}/disconnect")
def disconnect_camera(camera_id: str, request: Request):
    if not request.app.state.pipeline_manager.disconnect_camera(camera_id):
        raise HTTPException(status_code=404, detail="Camera not found")
    return {"status": "disconnected", "camera_id": camera_id}


@router.post("/test")
def test_camera_connectivity(req: CameraTestRequest):
    return CameraRegistryManager.test_connectivity(req.source_type, req.source)


@router.post("/upload-video")
async def upload_video_camera(
    request: Request,
    file: UploadFile = File(...),
    camera_id: str = Form("CAM_001"),
    name: str = Form("Uploaded Video Stream"),
    zone: str = Form("GENERAL_FLOOR"),
    fps_limit: int = Form(10),
    tracker_algorithm: str = Form("bytetrack"),
):
    upload_dir = request.app.state.resources.logs_dir / "uploads"
    upload_dir.mkdir(parents=True, exist_ok=True)
    safe_name = f"{uuid.uuid4().hex[:8]}_{Path(file.filename or 'video.mp4').name}"
    dest = upload_dir / safe_name
    with open(dest, "wb") as f:
        shutil.copyfileobj(file.file, f)

    # Normalize non-MP4 uploads (e.g., rawvideo .avi) to H.264 MP4 so OpenCV never hits libswscale bugs
    if dest.suffix.lower() != ".mp4" and shutil.which("ffmpeg"):
        mp4_dest = dest.with_suffix(".mp4")
        try:
            subprocess.run(
                [
                    "ffmpeg", "-y", "-v", "error", "-i", str(dest),
                    "-c:v", "libx264", "-preset", "veryfast", "-pix_fmt", "yuv420p",
                    "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2", "-an", str(mp4_dest),
                ],
                check=True,
                capture_output=True,
            )
            dest.unlink(missing_ok=True)
            dest = mp4_dest
        except subprocess.CalledProcessError as exc:
            raise HTTPException(status_code=400, detail=f"Video transcode failed: {exc.stderr.decode(errors='ignore')[:200]}")

    cam = request.app.state.pipeline_manager.connect_camera(
        camera_id=camera_id,
        name=name,
        zone=zone,
        source_type="file",
        source=str(dest),
        fps_limit=fps_limit,
        tracker_algorithm=tracker_algorithm,
    )
    return {"camera": cam}


@router.get("")
def list_cameras(request: Request):
    return {"cameras": request.app.state.pipeline_manager.registry.list_public()}


@router.get("/{camera_id}/status")
def camera_status(camera_id: str, request: Request):
    conn = request.app.state.pipeline_manager.registry.get(camera_id)
    if not conn:
        raise HTTPException(status_code=404, detail="Camera not found")
    return {"camera": conn.to_public_dict()}


@router.get("/{camera_id}/snapshot")
def camera_snapshot(camera_id: str, request: Request):
    snap = request.app.state.resources.snapshots_dir / f"{camera_id}.jpg"
    if not snap.exists():
        raise HTTPException(status_code=404, detail="Snapshot unavailable")
    return Response(content=snap.read_bytes(), media_type="image/jpeg")
