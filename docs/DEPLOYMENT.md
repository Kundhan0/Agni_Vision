# Agni Vision AI — Deployment Guide

## Option A: Local Execution
```bash
PYTHONPATH=. .venv/bin/uvicorn api.main:app --host 0.0.0.0 --port 8026
```

## Option B: Docker
```bash
docker build -t agni-vision-ai:latest .
docker run --rm -p 8026:8026 --gpus all agni-vision-ai:latest
```
*(Omit `--gpus all` for CPU fallback.)*

## System Requirements
- `ffmpeg` (for normalizing non-MP4 / rawvideo `.avi` uploads)
- `poppler-utils` (`pdftoppm` for PDF blueprint rendering)
