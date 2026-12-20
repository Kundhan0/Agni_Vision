# Agni Vision AI — Central AGNI / AGNI-HAZEMAP Integration Guide

This service is designed to plug into the central **AGNI API Gateway** without coupling internal Python modules:

1. **Service Base URL:** Configurable (default `http://localhost:8026`).
2. **Health Check:** Poll `GET /api/v1/health`.
3. **Real-Time Stream:** Subscribe to `WS /ws/vision` for `vision_update` payloads (`detections`, `tracks`, `activities`, `spatial`, `new_events`, `metrics`).
4. **Blueprint Overlay:** Fetch floor metadata via `GET /api/v1/blueprint`, live coordinates via `GET /api/v1/blueprint/objects`, and rendered PNG via `GET /api/v1/blueprint/render`.
5. **Events:** Poll `GET /api/v1/events` and acknowledge via `POST /api/v1/events/{event_id}/acknowledge`.
6. **CORS:** Configure `cors_origins` in `configs/phase6_config.yaml` (or `AGNI_CORS_ORIGINS` in `.env`).
