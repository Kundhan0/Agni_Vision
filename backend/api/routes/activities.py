from fastapi import APIRouter, Request

router = APIRouter(prefix="/api/activities", tags=["activities"])


@router.get("/state")
def get_activities_state(request: Request):
    latest = request.app.state.inference_service.latest_results
    activities = []
    for cid, payload in latest.items():
        for t in payload.get("tracks", []):
            activities.append({
                "camera_id": cid,
                "tracking_id": t["label"],
                "activity": t["movement"],
                "confidence": t.get("activity_confidence", 0.0),
                "zone": t.get("zone"),
                "frames_stationary": t.get("frames_stationary", 0),
            })
    return {"activities": activities}
