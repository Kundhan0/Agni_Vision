import asyncio
from contextlib import asynccontextmanager
from pathlib import Path
import yaml
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from backend.api.routes import activities, cameras, detection, events, tracking, zones
from backend.api.websocket import router as ws_router, ws_manager
from backend.core.camera_manager import CameraManager
from backend.core.event_engine import FactoryIntelligenceEngine
from backend.core.frame_processor import FrameProcessor
from backend.models.activity_classifier import ActivityClassifier
from backend.models.object_detector import ObjectDetector
from backend.models.pose_estimator import PoseEstimator
from backend.models.ppe_detector import PPEDetector
from backend.monitoring.occupancy_monitor import OccupancyMonitor
from backend.monitoring.ppe_monitor import PPEMonitor
from backend.monitoring.proximity_monitor import ProximityMonitor
from backend.monitoring.zone_monitor import ZoneMonitor
from backend.services.camera_service import CameraService
from backend.services.event_service import EventService
from backend.services.inference_service import InferenceService
from backend.tracking.tracker import MultiObjectTracker
from backend.utils.logging_config import setup_logging

BASE_DIR = Path(__file__).resolve().parent.parent


def _load_yaml(path: Path) -> dict:
    with open(path, "r") as f:
        return yaml.safe_load(f) or {}


def create_app() -> FastAPI:
    setup_logging(BASE_DIR / "logs")
    settings = _load_yaml(BASE_DIR / "config" / "settings.yaml")
    det_cfg = _load_yaml(BASE_DIR / "config" / "detection_config.yaml")
    trk_cfg = _load_yaml(BASE_DIR / "config" / "tracking_config.yaml")
    act_cfg = _load_yaml(BASE_DIR / "config" / "activity_config.yaml")
    zon_cfg = _load_yaml(BASE_DIR / "config" / "zones_config.yaml")

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.loop = asyncio.get_running_loop()
        yield
        app.state.camera_manager.shutdown_all()

    app = FastAPI(title=settings["app"]["name"], version=settings["app"]["version"], lifespan=lifespan)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings["app"].get("cors_origins", ["*"]),
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    evidence_dir = BASE_DIR / settings["runtime"]["evidence_dir"]
    evidence_dir.mkdir(parents=True, exist_ok=True)
    app.mount("/evidence", StaticFiles(directory=str(evidence_dir)), name="evidence")

    device = settings["runtime"].get("device")
    detector = ObjectDetector(
        weights_path=str(BASE_DIR / det_cfg["detection"]["weights_path"]),
        fallback_weights=det_cfg["detection"]["fallback_pretrained"],
        conf=det_cfg["detection"]["confidence_threshold"],
        iou=det_cfg["detection"]["iou_threshold"],
        imgsz=det_cfg["detection"]["imgsz"],
        device=device,
    )
    ppe_detector = PPEDetector(
        weights_path=str(BASE_DIR / det_cfg["ppe"]["weights_path"]),
        conf=det_cfg["ppe"]["confidence_threshold"],
        iou=det_cfg["ppe"]["iou_threshold"],
        imgsz=det_cfg["ppe"]["imgsz"],
        device=device,
    )
    pose_estimator = PoseEstimator(
        weights_path=str(BASE_DIR / act_cfg["activity"]["pose_weights_path"]),
        device=device,
    )
    activity_classifier = ActivityClassifier(
        window_frames=act_cfg["activity"]["temporal_window_frames"],
        min_frames=act_cfg["activity"]["min_frames_for_decision"],
        conf_threshold=act_cfg["activity"]["confidence_threshold"],
    )
    tracker = MultiObjectTracker(
        tracker_config=trk_cfg["tracking"]["tracker_config"],
        trail_length=trk_cfg["tracking"]["trail_length"],
        lost_timeout_frames=trk_cfg["tracking"]["lost_timeout_frames"],
    )
    ppe_monitor = PPEMonitor(
        check_vest=det_cfg["ppe"].get("check_vest", True),
        check_gloves=det_cfg["ppe"].get("check_gloves", False),
        check_boots=det_cfg["ppe"].get("check_boots", False),
    )
    zone_monitor = ZoneMonitor(zon_cfg.get("zones", []))
    occupancy_monitor = OccupancyMonitor()
    prox_cfg = zon_cfg.get("proximity", {})
    proximity_monitor = ProximityMonitor(
        danger_px=prox_cfg.get("danger_pixel_distance", 110.0),
        warning_px=prox_cfg.get("warning_pixel_distance", 180.0),
        hazard_classes=prox_cfg.get("hazard_classes"),
        meters_per_pixel=prox_cfg.get("calibrated_meters_per_pixel"),
    )
    event_engine = FactoryIntelligenceEngine(evidence_dir=evidence_dir)
    frame_processor = FrameProcessor(
        detector=detector,
        ppe_detector=ppe_detector,
        pose_estimator=pose_estimator,
        activity_classifier=activity_classifier,
        tracker=tracker,
        ppe_monitor=ppe_monitor,
        zone_monitor=zone_monitor,
        occupancy_monitor=occupancy_monitor,
        proximity_monitor=proximity_monitor,
        event_engine=event_engine,
    )

    event_service = EventService()
    inference_service = InferenceService(frame_processor, event_service)

    def on_stream_result(payload: dict):
        inference_service.record_result(payload)
        payload["active_cameras"] = camera_manager.active_count()
        loop = getattr(app.state, "loop", None)
        if loop and not loop.is_closed():
            asyncio.run_coroutine_threadsafe(ws_manager.broadcast({"type": "frame_update", "data": payload}), loop)

    camera_manager = CameraManager(frame_processor=frame_processor, on_result=on_stream_result)
    camera_service = CameraService(camera_manager)

    app.state.base_dir = BASE_DIR
    app.state.frame_processor = frame_processor
    app.state.zone_monitor = zone_monitor
    app.state.event_service = event_service
    app.state.inference_service = inference_service
    app.state.camera_manager = camera_manager
    app.state.camera_service = camera_service

    app.include_router(cameras.router)
    app.include_router(detection.router)
    app.include_router(tracking.router)
    app.include_router(activities.router)
    app.include_router(zones.router)
    app.include_router(events.router)
    app.include_router(ws_router)

    @app.get("/health")
    def health():
        return {"status": "ok", "service": "agni-vision-ai", "advisory_only": True}

    return app


app = create_app()
