"""Safety & spatial event query, acknowledgment, and evidence image routes."""

from pathlib import Path
from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import Response

from api.schemas.vision_schema import AcknowledgeRequest

router = APIRouter(prefix="/api/v1", tags=["events"])


@router.get("/events")
def list_events(request: Request, limit: int = 100, event_type: str | None = None):
    evs = request.app.state.resources.event_manager.list_events(limit=limit, event_type=event_type)
    return {"events": evs}


@router.get("/events/{event_id}")
def get_event(event_id: str, request: Request):
    evs = request.app.state.resources.event_manager.list_events(limit=1000)
    for e in evs:
        if e["event_id"] == event_id:
            return {"event": e}
    raise HTTPException(status_code=404, detail="Event not found")


@router.post("/events/{event_id}/acknowledge")
def acknowledge_event(event_id: str, req: AcknowledgeRequest, request: Request):
    try:
        ok = request.app.state.resources.event_manager.acknowledge(event_id, reviewer_role=req.reviewer_role)
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=str(exc))
    if not ok:
        raise HTTPException(status_code=404, detail="Event not found")
    return {"status": "ACKNOWLEDGED", "event_id": event_id}


@router.get("/evidence/{filename}")
def get_evidence_snapshot(filename: str, request: Request):
    safe_name = Path(filename).name
    p = request.app.state.resources.evidence_dir / safe_name
    if not p.exists():
        raise HTTPException(status_code=404, detail="Evidence not found")
    return Response(content=p.read_bytes(), media_type="image/jpeg")
