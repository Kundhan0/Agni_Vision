export type DashboardTab =
  | 'dashboard'
  | 'cameras'
  | 'tracking'
  | 'activities'
  | 'blueprint'
  | 'events'
  | 'management';

export interface CameraInfo {
  camera_id: string;
  name: string;
  zone: string;
  source_type: string;
  source_masked: string;
  fps_limit: number;
  frame_skip: number;
  confidence_threshold: number;
  tracker_algorithm: string;
  status: string;
  last_error?: string | null;
  frames_read: number;
  corrupt_frames: number;
  reconnect_count: number;
}

export interface TrackItem {
  camera_id: string;
  track_id: number;
  object_label: string;
  class_name: string;
  confidence: number;
  bbox: number[];
  center: [number, number];
  trajectory: [number, number][];
  speed_px: number;
  tracking_duration_sec: number;
  status: string;
}

export interface ActivityItem {
  camera_id: string;
  track_id: number;
  object_label: string;
  activity: string;
  confidence: number;
  duration_sec: number;
  zone_id: string;
  observation_only: boolean;
}

export interface SpatialObject {
  camera_id: string;
  track_id: number;
  object_label: string;
  object_class: string;
  floor_id: string | null;
  blueprint_x: number | null;
  blueprint_y: number | null;
  meters_x: number | null;
  meters_y: number | null;
  calibrated: boolean;
  calibration_confidence: number;
  mapping_status: string;
}

export interface SafetyEventItem {
  event_id: string;
  camera_id: string;
  track_id?: number | null;
  object_label?: string | null;
  event_type: string;
  start_timestamp?: string;
  timestamp?: string;
  confidence?: number;
  zone_id?: string;
  evidence_url?: string | null;
  severity: string;
  status?: string;
  description: string;
}

export interface SystemMetrics {
  uptime_sec: number;
  connected_cameras: number;
  registered_cameras: number;
  active_tracking_ids: number;
  objects_detected: number;
  active_events: number;
  avg_inference_latency_ms: number;
  processing_fps: number;
  gpu_memory_mb: number;
  gpu_utilization_pct?: number | null;
  cpu_utilization_pct: number;
}

export interface VisionFramePayload {
  camera_id: string;
  timestamp: string;
  frame_index: number;
  latency_ms: number;
  fps: number;
  detections: Array<{
    track_id: number;
    class_name: string;
    confidence: number;
    bbox: number[];
  }>;
  tracks: TrackItem[];
  zone_people_counts: Record<string, number>;
  activities: ActivityItem[];
  spatial: SpatialObject[];
  new_events: SafetyEventItem[];
  snapshot_b64?: string;
}
