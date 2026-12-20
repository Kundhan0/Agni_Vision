from fastapi import APIRouter, HTTPException, Request

router = APIRouter(prefix="/api/events", tags=["events"])


@router.get("")
def list_events(request: Request, limit: int = 100):
    return {
        "events": [e.model_dump() for e in request.app.state.event_service.list_events(limit=limit)],
        "natural_language_log": request.app.state.event_service.list_logs(limit=limit),
    }


@router.post("/{event_id}/acknowledge")
def acknowledge_event(event_id: str, request: Request):
    ok = request.app.state.event_service.acknowledge_event(event_id)
    if not ok:
        raise HTTPException(status_code=404, detail="Event not found")
    return {"status": "acknowledged", "event_id": event_id}


@router.get("/metrics")
def get_metrics(request: Request):
    snap = request.app.state.inference_service.metrics_snapshot
    return {
        **snap,
        "active_cameras": request.app.state.camera_manager.active_count(),
        "total_cameras": len(request.app.state.camera_manager.list_cameras()),
        "latest_results": {
            cid: {k: v for k, v in res.items() if k != "annotated_frame_b64"}
            for cid, res in request.app.state.inference_service.latest_results.items()
        },
    }
