class CameraService:
    def __init__(self, camera_manager):
        self.camera_manager = camera_manager

    def list_cameras(self) -> list[dict]:
        return self.camera_manager.list_cameras()

    def add_camera(self, req: dict) -> dict:
        return self.camera_manager.add_camera(
            camera_id=req["camera_id"],
            name=req["name"],
            zone=req.get("zone", "GENERAL_FLOOR"),
            source_type=req["source_type"],
            source=req["source"],
            fps_limit=req.get("fps_limit", 12),
            auto_start=True,
        )

    def start_camera(self, camera_id: str) -> bool:
        return self.camera_manager.start_camera(camera_id)

    def stop_camera(self, camera_id: str) -> bool:
        return self.camera_manager.stop_camera(camera_id)

    def remove_camera(self, camera_id: str) -> bool:
        return self.camera_manager.remove_camera(camera_id)
