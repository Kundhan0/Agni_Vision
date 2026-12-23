"""Standalone FastAPI application for Agni Map Vision AI (Phase 6)."""

import asyncio
from contextlib import asynccontextmanager
import logging
import os
from pathlib import Path
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from api.routes import activities, cameras, detections, events, health, metrics, spatial, tracking
from api.websocket.vision_stream import router as ws_router, ws_stream_manager
from pipeline import PipelineManager, ResourceManager

BASE_DIR = Path(__file__).resolve().parent.parent


def create_app(config_path: Path | None = None) -> FastAPI:
    resources = ResourceManager(base_dir=BASE_DIR, config_path=config_path)
    log_level_name = os.getenv("AGNI_LOG_LEVEL", "INFO").upper()
    logging.basicConfig(
        level=getattr(logging, log_level_name, logging.INFO),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        handlers=[
            logging.FileHandler(resources.logs_dir / "phase6_api.log"),
            logging.StreamHandler(),
        ],
    )

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.loop = asyncio.get_running_loop()
        yield
        app.state.pipeline_manager.shutdown()

    app = FastAPI(
        title="Agni Map Vision AI — Standalone Phase 6 API",
        version="6.0.0",
        lifespan=lifespan,
    )
    env_cors = os.getenv("AGNI_CORS_ORIGINS", "").strip()
    cors_origins = (
        [o.strip() for o in env_cors.split(",") if o.strip()]
        if env_cors
        else resources.cfg.get("server", {}).get("cors_origins", ["*"])
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    def on_frame_update(payload: dict):
        loop = getattr(app.state, "loop", None)
        if loop and not loop.is_closed():
            msg = {
                "type": "vision_update",
                "data": payload,
                "metrics": pipeline_manager.get_metrics(),
            }
            asyncio.run_coroutine_threadsafe(ws_stream_manager.broadcast(msg), loop)

    pipeline_manager = PipelineManager(resources=resources, on_frame_callback=on_frame_update)
    app.state.resources = resources
    app.state.pipeline_manager = pipeline_manager

    app.include_router(health.router)
    app.include_router(cameras.router)
    app.include_router(detections.router)
    app.include_router(tracking.router)
    app.include_router(activities.router)
    app.include_router(spatial.router)
    app.include_router(events.router)
    app.include_router(metrics.router)
    app.include_router(ws_router)

    return app


app = create_app()
