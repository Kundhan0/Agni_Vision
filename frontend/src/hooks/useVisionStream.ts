import { useEffect, useState } from 'react';
import type { SafetyEventItem, SystemMetrics, VisionFramePayload } from '../types/vision';
import { fetchEvents, fetchMetrics } from '../services/api';

export function useVisionStream() {
  const [wsConnected, setWsConnected] = useState(false);
  const [framesByCamera, setFramesByCamera] = useState<Record<string, VisionFramePayload>>({});
  const [events, setEvents] = useState<SafetyEventItem[]>([]);
  const [metrics, setMetrics] = useState<SystemMetrics | null>(null);

  useEffect(() => {
    fetchEvents().then(setEvents).catch(() => {});
    fetchMetrics().then(setMetrics).catch(() => {});

    const proto = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
    const wsUrl = `${proto}//${window.location.host}/ws/vision`;
    let ws: WebSocket | null = null;
    let closed = false;

    const connect = () => {
      if (closed) return;
      ws = new WebSocket(wsUrl);
      ws.onopen = () => setWsConnected(true);
      ws.onclose = () => {
        setWsConnected(false);
        if (!closed) setTimeout(connect, 2500);
      };
      ws.onmessage = (ev) => {
        try {
          const msg = JSON.parse(ev.data);
          if (msg.type === 'vision_update' && msg.data) {
            const payload: VisionFramePayload = msg.data;
            setFramesByCamera((prev) => ({ ...prev, [payload.camera_id]: payload }));
            if (payload.new_events?.length) {
              setEvents((prev) => [...payload.new_events, ...prev].slice(0, 200));
            }
            if (msg.metrics) {
              setMetrics(msg.metrics);
            }
          }
        } catch {
          // ignore non-json heartbeat
        }
      };
    };
    connect();
    return () => {
      closed = true;
      ws?.close();
    };
  }, []);

  const pushManualFrame = (payload: VisionFramePayload) => {
    setFramesByCamera((prev) => ({ ...prev, [payload.camera_id]: payload }));
    if (payload.new_events?.length) {
      setEvents((prev) => [...payload.new_events, ...prev].slice(0, 200));
    }
  };

  return { wsConnected, framesByCamera, events, setEvents, metrics, pushManualFrame };
}
