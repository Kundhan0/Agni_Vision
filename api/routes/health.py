"""Health, system info, and model metadata routes."""

import platform
import sys
import torch
import ultralytics
from fastapi import APIRouter, Request

router = APIRouter(prefix="/api/v1", tags=["system"])


@router.get("/health")
def health(request: Request):
    pm = request.app.state.pipeline_manager
    return {
        "status": "ok",
        "service": "agni-vision-ai-v6",
        "advisory_only": True,
        "connected_cameras": pm.get_metrics()["connected_cameras"],
    }


@router.get("/system/info")
def system_info(request: Request):
    return {
        "python_version": sys.version.split()[0],
        "platform": platform.system(),
        "pytorch_version": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "ultralytics_version": ultralytics.__version__,
        "device": request.app.state.resources.device,
    }


@router.get("/models")
def list_models(request: Request):
    res = request.app.state.resources
    return {
        "models": [
            {
                "role": "object_and_ppe_detector",
                "architecture": "yolo11s",
                "checkpoint_name": res.detector_weights.split("/")[-1],
                "device": res.device,
                "status": "loaded",
            },
            {
                "role": "pose_estimator",
                "architecture": "yolo11n-pose",
                "checkpoint_name": "yolo11n-pose.pt",
                "device": res.device,
                "status": "loaded",
            },
            {
                "role": "tracker",
                "algorithms": ["bytetrack", "botsort"],
                "default": res.cfg["pipeline"]["tracker_algorithm"],
            },
            {
                "role": "activity_classifier",
                "mode": "temporal_pose_kinematics",
                "window_frames": res.act_cfg["temporal"]["window_frames"],
            },
        ]
    }
