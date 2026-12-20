"""System & pipeline metrics route."""

from fastapi import APIRouter, Request

router = APIRouter(prefix="/api/v1", tags=["metrics"])


@router.get("/metrics")
def get_metrics(request: Request):
    return request.app.state.pipeline_manager.get_metrics()
