# Agni Vision AI — Standalone Testing Frontend

- **Stack:** React 19, TypeScript, Vite 6, Tailwind CSS v4, `lucide-react`.
- **Port:** `5176` (`vite.config.ts`).
- **Backend Proxy Config (`frontend/.env.example`):**
  ```env
  VITE_BACKEND_HTTP=http://127.0.0.1:8026
  VITE_BACKEND_WS=ws://127.0.0.1:8026
  ```
- **Build Command:** `cd frontend && npm run build`
- **Features:** Dashboard KPIs, Live Cameras, Tracking Panel, Activity Monitoring, Blueprint Map with clickable coordinate inspector, Event Monitoring with acknowledgment & evidence viewer, Camera Management (RTSP/webcam/file/synthetic + image/video upload with explicit `.avi` support).
