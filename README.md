# Agni Vision AI

Standalone Industrial Vision AI service for the **AGNI / AGNI Hazemap** platform. Provides object & PPE detection, ByteTrack/BoT-SORT tracking, temporal pose-based activity recognition, blueprint coordinate mapping, safety event generation, a FastAPI + WebSocket backend, and a standalone React testing dashboard.

> **Advisory Notice:** Does not perform fire/smoke detection (handled by Agni Purva / Agni Netra), face/biometric recognition, or automated machinery control. All safety alerts require human operator review.

## Quick Start

### 1. Backend (Port `8026`)
```bash
cd agni-vision-ai
PYTHONPATH=. .venv/bin/uvicorn api.main:app --host 0.0.0.0 --port 8026
```

### 2. Standalone Testing Frontend (Port `5176`)
```bash
cd agni-vision-ai/frontend
npm run dev -- --host 0.0.0.0 --port 5176
```
Open `http://127.0.0.1:5176`.

## Documentation
- [PROJECT_AUDIT.md](PROJECT_AUDIT.md)
- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)
- [docs/BACKEND_API.md](docs/BACKEND_API.md)
- [docs/FRONTEND.md](docs/FRONTEND.md)
- [docs/MODEL_INFORMATION.md](docs/MODEL_INFORMATION.md)
- [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md)
- [docs/INTEGRATION_GUIDE.md](docs/INTEGRATION_GUIDE.md)
