# Agni Vision AI — Standalone Inference Backend Container
FROM python:3.12-slim

RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    poppler-utils \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY api/ api/
COPY camera/ camera/
COPY pipeline/ pipeline/
COPY tracking/ tracking/
COPY activity/ activity/
COPY events/ events/
COPY spatial/ spatial/
COPY assets/ assets/
COPY configs/ configs/
COPY weights/phase1_best.pt weights/phase2_best.pt weights/
COPY model_weights/pose/yolo11n-pose.pt model_weights/pose/

ENV PYTHONPATH=/app
EXPOSE 8026

CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8026"]
