import type { CameraInfo, SafetyEventItem, SystemMetrics, VisionFramePayload } from '../types/vision';

export async function fetchHealth() {
  const r = await fetch('/api/v1/health');
  if (!r.ok) throw new Error('Health check failed');
  return r.json();
}

export async function fetchModels() {
  const r = await fetch('/api/v1/models');
  if (!r.ok) throw new Error('Models fetch failed');
  return r.json();
}

export async function fetchCameras(): Promise<CameraInfo[]> {
  const r = await fetch('/api/v1/cameras');
  if (!r.ok) throw new Error('Cameras fetch failed');
  const d = await r.json();
  return d.cameras ?? [];
}

export async function connectCamera(payload: {
  camera_id: string;
  name: string;
  zone: string;
  source_type: string;
  source: string;
  fps_limit: number;
  frame_skip: number;
  confidence_threshold: number;
  tracker_algorithm: string;
}) {
  const r = await fetch('/api/v1/cameras/connect', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  });
  if (!r.ok) throw new Error('Failed to connect camera');
  return r.json();
}

export async function disconnectCamera(cameraId: string) {
  const r = await fetch(`/api/v1/cameras/${cameraId}/disconnect`, { method: 'POST' });
  if (!r.ok) throw new Error('Failed to disconnect camera');
  return r.json();
}

export async function testCameraConnectivity(source_type: string, source: string) {
  const r = await fetch('/api/v1/cameras/test', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ source_type, source }),
  });
  if (!r.ok) throw new Error('Connectivity test failed');
  return r.json();
}

export async function uploadImageInfer(file: File, cameraId = 'CAM_001', conf = 0.30): Promise<VisionFramePayload> {
  const fd = new FormData();
  fd.append('file', file);
  fd.append('camera_id', cameraId);
  fd.append('conf', String(conf));
  const r = await fetch('/api/v1/detections/image', { method: 'POST', body: fd });
  if (!r.ok) throw new Error('Image inference failed');
  return r.json();
}

export async function uploadVideoCamera(file: File, cameraId = 'CAM_001', zone = 'FURNACE_ROOM') {
  const fd = new FormData();
  fd.append('file', file);
  fd.append('camera_id', cameraId);
  fd.append('name', file.name);
  fd.append('zone', zone);
  const r = await fetch('/api/v1/cameras/upload-video', { method: 'POST', body: fd });
  if (!r.ok) throw new Error('Video upload failed');
  return r.json();
}

export async function fetchEvents(): Promise<SafetyEventItem[]> {
  const r = await fetch('/api/v1/events');
  if (!r.ok) throw new Error('Events fetch failed');
  const d = await r.json();
  return d.events ?? [];
}

export async function acknowledgeEvent(eventId: string) {
  const r = await fetch(`/api/v1/events/${eventId}/acknowledge`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ reviewer_role: 'safety_supervisor' }),
  });
  if (!r.ok) throw new Error('Acknowledge failed');
  return r.json();
}

export async function fetchBlueprintInfo(floorId = 'BLDG_A_F1') {
  const r = await fetch(`/api/v1/blueprint?floor_id=${floorId}`);
  if (!r.ok) throw new Error('Blueprint fetch failed');
  return r.json();
}

export async function fetchBlueprintObjects() {
  const r = await fetch('/api/v1/blueprint/objects');
  if (!r.ok) throw new Error('Blueprint objects fetch failed');
  return r.json();
}

export async function fetchMetrics(): Promise<SystemMetrics> {
  const r = await fetch('/api/v1/metrics');
  if (!r.ok) throw new Error('Metrics fetch failed');
  return r.json();
}
