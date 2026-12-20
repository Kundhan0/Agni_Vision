from fastapi import APIRouter, Request
from backend.schemas.events import ZoneConfigModel

router = APIRouter(prefix="/api/zones", tags=["zones"])


@router.get("")
def list_zones(request: Request):
    return {"zones": request.app.state.zone_monitor.zones}


@router.post("")
def upsert_zone(zone: ZoneConfigModel, request: Request):
    zones = [z for z in request.app.state.zone_monitor.zones if z["zone_id"] != zone.zone_id]
    zones.append(zone.model_dump())
    request.app.state.zone_monitor.update_zones(zones)
    return {"zones": zones}
