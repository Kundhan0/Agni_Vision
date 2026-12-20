from fastapi import APIRouter, Request

router = APIRouter(prefix="/api/tracking", tags=["tracking"])


@router.get("/state")
def get_tracking_state(request: Request):
    latest = request.app.state.inference_service.latest_results
    cameras = {}
    for cid, payload in latest.items():
        cameras[cid] = {
            "tracked_people_count": payload.get("tracked_people_count", 0),
            "tracks": payload.get("tracks", []),
            "zone_occupancy": payload.get("zone_occupancy", {}),
        }
    return {"cameras": cameras}
