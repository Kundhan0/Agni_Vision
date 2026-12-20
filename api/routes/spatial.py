"""Blueprint, calibration, spatial coordinates, and floor-plan rendering routes."""

import cv2
from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import Response

from api.schemas.vision_schema import BlueprintCalibrationRequest
from spatial import SpatialVisualizer

router = APIRouter(prefix="/api/v1", tags=["spatial"])


@router.get("/cameras/{camera_id}/spatial")
def get_camera_spatial(camera_id: str, request: Request):
    out = request.app.state.pipeline_manager.get_camera_output(camera_id)
    return {
        "camera_id": camera_id,
        "timestamp": out["timestamp"] if out else None,
        "spatial": out["spatial"] if out else [],
    }


@router.get("/blueprint")
def get_blueprint_info(request: Request, floor_id: str = "BLDG_A_F1"):
    res = request.app.state.resources
    floor = res.floor_manager.get_floor(floor_id)
    if not floor:
        raise HTTPException(status_code=404, detail="Floor not found")
    cameras = []
    for c in res.calibration_manager.list_cameras():
        if c["floor_id"] == floor_id:
            cameras.append({
                "camera_id": c["camera_id"],
                "floor_id": c["floor_id"],
                "position_px": c["position_px"],
                "height_meters": c["height_meters"],
                "viewing_direction_deg": c["viewing_direction_deg"],
                "fov_deg": c["fov_deg"],
                "calibrated": c["calibrated"],
                "calibration_confidence": c["calibration_confidence"],
                "reprojection_error_px": c["reprojection_error_px"],
                "coverage_polygon_px": res.coverage_analyzer.get_camera_coverage_polygon(c["camera_id"]),
            })
    zones = [z for z in res.spatial_zone_manager.zones if z.get("floor_id") == floor_id]
    return {
        "floor": floor,
        "cameras": cameras,
        "zones": zones,
        "render_url": f"/api/v1/blueprint/render?floor_id={floor_id}",
    }


@router.get("/blueprint/render")
def render_blueprint(request: Request, floor_id: str = "BLDG_A_F1"):
    res = request.app.state.resources
    pm = request.app.state.pipeline_manager
    agg = pm.get_all_blueprint_objects()
    try:
        img = SpatialVisualizer.render_floor(
            floor_id=floor_id,
            blueprint_manager=res.blueprint_manager,
            calibration_manager=res.calibration_manager,
            coverage_analyzer=res.coverage_analyzer,
            zone_manager=res.spatial_zone_manager,
            observations=agg["observations"],
            events=res.event_manager.list_events(limit=5),
        )
    except KeyError:
        raise HTTPException(status_code=404, detail="Floor blueprint not found")
    ok, buf = cv2.imencode(".png", img)
    if not ok:
        raise HTTPException(status_code=500, detail="Encode error")
    return Response(content=buf.tobytes(), media_type="image/png")


@router.get("/blueprint/objects")
def get_blueprint_objects(request: Request):
    return request.app.state.pipeline_manager.get_all_blueprint_objects()


@router.post("/blueprint/calibration")
def update_blueprint_calibration(req: BlueprintCalibrationRequest, request: Request):
    res = request.app.state.resources
    info = res.calibration_manager.calibrate_camera(
        camera_id=req.camera_id,
        floor_id=req.floor_id,
        position_px=req.position_px,
        height_meters=req.height_meters,
        viewing_direction_deg=req.viewing_direction_deg,
        fov_deg=req.fov_deg,
        image_size=req.image_size,
        image_points=req.image_points,
        blueprint_points=req.blueprint_points,
    )
    return {"calibration": info}
