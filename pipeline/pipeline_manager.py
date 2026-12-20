"""Coordinates multiple independent CameraWorkers and aggregates live metrics."""

import time
import psutil
import torch

from camera import CameraRegistryManager
from pipeline.camera_worker import CameraWorker
from pipeline.frame_processor import UnifiedFrameProcessor
from pipeline.resource_manager import ResourceManager
from pipeline.vision_pipeline import VisionPipeline


class PipelineManager:
    """Lifecycle and state orchestrator for the Phase 6 Vision AI backend."""

    def __init__(self, resources: ResourceManager, on_frame_callback=None) -> None:
        self.resources = resources
        self.registry = CameraRegistryManager()
        self.processor = UnifiedFrameProcessor(resources)
        self.vision_pipeline = VisionPipeline(resources)
        self.workers: dict[str, CameraWorker] = {}
        self.latest_by_camera: dict[str, dict] = {}
        self.on_frame_callback = on_frame_callback
        self._start_ts = time.time()
        self._last_cpu_ts = 0.0
        self._last_cpu_pct = psutil.cpu_percent(interval=0.05)

    def connect_camera(
        self,
        camera_id: str,
        name: str,
        zone: str,
        source_type: str,
        source: str,
        fps_limit: int = 12,
        frame_skip: int = 1,
        confidence_threshold: float = 0.30,
        tracker_algorithm: str = "bytetrack",
    ) -> dict:
        if camera_id in self.workers:
            self.workers[camera_id].stop()
        conn = self.registry.register(
            camera_id=camera_id,
            name=name,
            zone=zone,
            source_type=source_type,
            source=source,
            fps_limit=fps_limit,
            frame_skip=frame_skip,
            confidence_threshold=confidence_threshold,
            tracker_algorithm=tracker_algorithm,
        )
        worker = CameraWorker(
            connection=conn,
            resources=self.resources,
            processor=self.processor,
            on_result=self._handle_worker_output,
        )
        self.workers[camera_id] = worker
        worker.start()
        return conn.to_public_dict()

    def disconnect_camera(self, camera_id: str) -> bool:
        w = self.workers.pop(camera_id, None)
        if not w:
            return False
        w.stop()
        self.registry.remove(camera_id)
        return True

    def _handle_worker_output(self, payload: dict) -> None:
        self.latest_by_camera[payload["camera_id"]] = payload
        if self.on_frame_callback:
            self.on_frame_callback(payload)

    def get_camera_output(self, camera_id: str) -> dict | None:
        return self.latest_by_camera.get(camera_id)

    def get_all_blueprint_objects(self) -> dict:
        per_cam = {}
        for cid, out in self.latest_by_camera.items():
            per_cam[cid] = out.get("spatial", [])
        return self.resources.spatial_tracker.aggregate_multi_camera(per_cam)

    def get_metrics(self) -> dict:
        outputs = list(self.latest_by_camera.values())
        avg_lat = round(sum(o["latency_ms"] for o in outputs) / len(outputs), 2) if outputs else 0.0
        avg_fps = round(sum(o["fps"] for o in outputs) / len(outputs), 2) if outputs else 0.0
        total_tracks = sum(len(o.get("tracks", [])) for o in outputs)
        total_dets = sum(len(o.get("detections", [])) for o in outputs)
        gpu_mem = round(torch.cuda.memory_allocated() / (1024 * 1024), 1) if torch.cuda.is_available() else 0.0
        gpu_util = None
        if torch.cuda.is_available():
            try:
                gpu_util = float(torch.cuda.utilization(0))
            except Exception:
                gpu_util = None
        now_t = time.time()
        if now_t - self._last_cpu_ts >= 1.5:
            self._last_cpu_pct = psutil.cpu_percent(interval=0.05)
            self._last_cpu_ts = now_t
        return {
            "uptime_sec": round(now_t - self._start_ts, 1),
            "connected_cameras": sum(1 for c in self.registry.list_public() if c["status"] == "CONNECTED"),
            "registered_cameras": len(self.registry.list_public()),
            "active_tracking_ids": total_tracks,
            "objects_detected": total_dets,
            "active_events": len(self.resources.event_manager.list_events(limit=500)),
            "avg_inference_latency_ms": avg_lat,
            "processing_fps": avg_fps,
            "gpu_memory_mb": gpu_mem,
            "gpu_utilization_pct": gpu_util,
            "cpu_utilization_pct": self._last_cpu_pct,
        }

    def shutdown(self) -> None:
        for w in list(self.workers.values()):
            w.stop()
        self.workers.clear()
