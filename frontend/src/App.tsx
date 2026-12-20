import { useEffect, useState } from 'react';
import {
  Activity,
  AlertTriangle,
  Camera,
  CheckCircle2,
  Cpu,
  Gauge,
  LayoutDashboard,
  MapPin,
  Settings,
  ShieldAlert,
  Upload,
  Users,
  Wifi,
  WifiOff,
} from 'lucide-react';
import { useVisionStream } from './hooks/useVisionStream';
import {
  acknowledgeEvent,
  connectCamera,
  disconnectCamera,
  fetchBlueprintInfo,
  fetchCameras,
  fetchMetrics,
  fetchModels,
  testCameraConnectivity,
  uploadImageInfer,
  uploadVideoCamera,
} from './services/api';
import type { CameraInfo, DashboardTab, SpatialObject } from './types/vision';

const NAV: { id: DashboardTab; label: string; icon: typeof LayoutDashboard }[] = [
  { id: 'dashboard', label: 'Dashboard', icon: LayoutDashboard },
  { id: 'cameras', label: 'Live Cameras', icon: Camera },
  { id: 'tracking', label: 'Tracking Panel', icon: Users },
  { id: 'activities', label: 'Activity Monitoring', icon: Activity },
  { id: 'blueprint', label: 'Blueprint Map', icon: MapPin },
  { id: 'events', label: 'Event Monitoring', icon: AlertTriangle },
  { id: 'management', label: 'Camera Management', icon: Settings },
];

export default function App() {
  const [tab, setTab] = useState<DashboardTab>('dashboard');
  const [cameras, setCameras] = useState<CameraInfo[]>([]);
  const [modelsInfo, setModelsInfo] = useState<unknown>(null);
  const [blueprintMeta, setBlueprintMeta] = useState<unknown>(null);
  const [selectedSpatial, setSelectedSpatial] = useState<SpatialObject | null>(null);
  const [bpTick, setBpTick] = useState(0);

  // Camera Management form state
  const [camId, setCamId] = useState('CAM_001');
  const [camName, setCamName] = useState('Factory Floor CCTV 01');
  const [camZone, setCamZone] = useState('FURNACE_ROOM');
  const [sourceType, setSourceType] = useState('file');
  const [sourceVal, setSourceVal] = useState('runs/phase3_tracking/real_cctv_video5.mp4');
  const [trackerAlgo, setTrackerAlgo] = useState('bytetrack');
  const [fpsLimit, setFpsLimit] = useState(10);
  const [statusMsg, setStatusMsg] = useState<string | null>(null);

  const { wsConnected, framesByCamera, events, setEvents, metrics, pushManualFrame } = useVisionStream();

  const refresh = () => {
    fetchCameras().then(setCameras).catch(() => {});
    fetchMetrics().catch(() => {});
    setBpTick((t) => t + 1);
  };

  useEffect(() => {
    refresh();
    fetchModels().then(setModelsInfo).catch(() => {});
    fetchBlueprintInfo('BLDG_A_F1').then(setBlueprintMeta).catch(() => {});
    const iv = setInterval(refresh, 3000);
    return () => clearInterval(iv);
  }, []);

  const liveFrames = Object.values(framesByCamera);
  const allTracks = liveFrames.flatMap((f) => f.tracks);
  const allActivities = liveFrames.flatMap((f) => f.activities);
  const allSpatial = liveFrames.flatMap((f) => f.spatial);

  const handleConnect = async (e: React.FormEvent) => {
    e.preventDefault();
    setStatusMsg(null);
    try {
      await connectCamera({
        camera_id: camId,
        name: camName,
        zone: camZone,
        source_type: sourceType,
        source: sourceVal,
        fps_limit: fpsLimit,
        frame_skip: 1,
        confidence_threshold: 0.3,
        tracker_algorithm: trackerAlgo,
      });
      setStatusMsg(`Connected ${camId} (${trackerAlgo})`);
      refresh();
    } catch (err) {
      setStatusMsg((err as Error).message);
    }
  };

  const handleTestConn = async () => {
    try {
      const r = await testCameraConnectivity(sourceType, sourceVal);
      setStatusMsg(r.reachable ? 'Source reachable and decoding frames.' : 'Source unreachable or unreadable.');
    } catch (err) {
      setStatusMsg((err as Error).message);
    }
  };

  const handleImageUpload = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    const res = await uploadImageInfer(file, camId, 0.3);
    pushManualFrame(res);
    setStatusMsg(`Inferred ${res.detections.length} objects in ${res.latency_ms} ms`);
  };

  const handleVideoUpload = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    await uploadVideoCamera(file, camId, camZone);
    refresh();
    setStatusMsg(`Streaming uploaded video on ${camId}`);
  };

  const handleAck = async (eventId: string) => {
    await acknowledgeEvent(eventId);
    setEvents((prev) => prev.map((e) => (e.event_id === eventId ? { ...e, status: 'ACKNOWLEDGED' } : e)));
  };

  return (
    <div className="min-h-screen flex bg-slate-950 text-slate-100">
      {/* Sidebar */}
      <aside className="w-64 shrink-0 border-r border-white/10 bg-slate-900/75 flex flex-col">
        <div className="p-5 border-b border-white/10 flex items-center gap-3">
          <div className="h-9 w-9 rounded-lg bg-amber-500/20 border border-amber-500/40 flex items-center justify-center font-bold text-amber-400">
            AV
          </div>
          <div>
            <h1 className="text-sm font-bold tracking-wide text-white">AGNI VISION AI</h1>
            <p className="text-[11px] text-slate-400">Phase 6 Standalone Test UI</p>
          </div>
        </div>
        <nav className="flex-1 p-3 space-y-1">
          {NAV.map((item) => {
            const Icon = item.icon;
            const active = tab === item.id;
            return (
              <button
                key={item.id}
                onClick={() => setTab(item.id)}
                className={`w-full flex items-center gap-2.5 px-3 py-2.5 rounded-lg text-sm transition-colors ${
                  active
                    ? 'bg-amber-500/15 text-amber-300 border border-amber-500/30 font-medium'
                    : 'text-slate-300 hover:bg-white/5 border border-transparent'
                }`}
              >
                <Icon className="w-4 h-4" />
                {item.label}
              </button>
            );
          })}
        </nav>
        <div className="p-4 border-t border-white/10 text-[11px] text-slate-400">
          <p className="font-semibold text-slate-300">Advisory Safety Guardrail</p>
          <p className="mt-0.5">AI observations require human verification. No automated machinery control.</p>
        </div>
      </aside>

      {/* Main Content */}
      <div className="flex-1 flex flex-col min-w-0">
        <header className="h-14 border-b border-white/10 bg-slate-900/50 px-6 flex items-center justify-between text-xs">
          <div className="flex items-center gap-3">
            <span className="px-2.5 py-1 rounded-full bg-amber-500/15 text-amber-300 border border-amber-500/30 font-medium">
              Independent Vision AI Module
            </span>
            {statusMsg && <span className="text-sky-300">{statusMsg}</span>}
          </div>
          <div className="flex items-center gap-4">
            <label className="cursor-pointer inline-flex items-center gap-1.5 px-2.5 py-1 rounded bg-slate-800 hover:bg-slate-700 border border-white/10">
              <Upload className="w-3.5 h-3.5 text-sky-400" />
              Image Infer
              <input type="file" accept="image/*,.jpg,.jpeg,.png,.webp,.bmp" className="hidden" onChange={handleImageUpload} />
            </label>
            <label className="cursor-pointer inline-flex items-center gap-1.5 px-2.5 py-1 rounded bg-slate-800 hover:bg-slate-700 border border-white/10">
              <Upload className="w-3.5 h-3.5 text-emerald-400" />
              Video Stream
              <input type="file" accept="video/*,.avi,.mp4,.mov,.mkv,.webm,.mpeg,.mpg" className="hidden" onChange={handleVideoUpload} />
            </label>
            <span
              className={`inline-flex items-center gap-1.5 px-2.5 py-1 rounded border ${
                wsConnected
                  ? 'bg-emerald-500/10 text-emerald-300 border-emerald-500/30'
                  : 'bg-rose-500/10 text-rose-300 border-rose-500/30'
              }`}
            >
              {wsConnected ? <Wifi className="w-3.5 h-3.5" /> : <WifiOff className="w-3.5 h-3.5" />}
              {wsConnected ? 'WS /ws/vision Live' : 'WS Reconnecting'}
            </span>
          </div>
        </header>

        <main className="flex-1 p-6 space-y-6 overflow-y-auto">
          {/* A. Dashboard KPI Strip */}
          <div className="grid grid-cols-2 lg:grid-cols-4 gap-4">
            <KpiCard label="Connected Cameras" value={`${metrics?.connected_cameras ?? cameras.length}`} icon={Camera} />
            <KpiCard label="Active Tracks / Detections" value={`${metrics?.active_tracking_ids ?? allTracks.length} / ${metrics?.objects_detected ?? 0}`} icon={Users} />
            <KpiCard label="FPS / Avg Latency" value={`${metrics?.processing_fps ?? 0} FPS (${metrics?.avg_inference_latency_ms ?? 0} ms)`} icon={Gauge} />
            <KpiCard label="CPU / GPU Mem" value={`${metrics?.cpu_utilization_pct ?? 0}% / ${metrics?.gpu_memory_mb ?? 0} MB`} icon={Cpu} />
          </div>

          {/* B. Live Camera Monitoring */}
          {(tab === 'dashboard' || tab === 'cameras') && (
            <section className="space-y-3">
              <h2 className="text-sm font-semibold text-white">Live Camera Monitoring</h2>
              {liveFrames.length === 0 ? (
                <div className="rounded-xl border border-dashed border-white/15 bg-slate-900/40 p-8 text-center text-xs text-slate-400">
                  No active video stream yet. Connect a stream in Camera Management or upload an image/video above.
                </div>
              ) : (
                <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
                  {liveFrames.map((f) => (
                    <div key={f.camera_id} className="rounded-xl border border-white/10 bg-slate-900/70 overflow-hidden">
                      <div className="px-4 py-2 border-b border-white/10 flex justify-between text-xs">
                        <span className="font-semibold text-white">{f.camera_id}</span>
                        <span className="text-slate-300">{f.fps} FPS • {f.latency_ms} ms • {f.detections.length} objs</span>
                      </div>
                      {f.snapshot_b64 && (
                        <img
                          src={`data:image/jpeg;base64,${f.snapshot_b64}`}
                          alt={f.camera_id}
                          className="w-full max-h-[360px] object-contain bg-black"
                        />
                      )}
                    </div>
                  ))}
                </div>
              )}
            </section>
          )}

          {/* C. Tracking Panel */}
          {(tab === 'dashboard' || tab === 'tracking') && (
            <section className="rounded-xl border border-white/10 bg-slate-900/60 p-4">
              <h2 className="text-sm font-semibold text-white mb-3">Tracking Panel (Camera-Local IDs)</h2>
              <div className="overflow-x-auto">
                <table className="w-full text-left text-xs">
                  <thead className="text-slate-400 border-b border-white/10">
                    <tr>
                      <th className="py-2 pr-3">Track ID</th>
                      <th className="py-2 pr-3">Object</th>
                      <th className="py-2 pr-3">Camera</th>
                      <th className="py-2 pr-3">Position (px)</th>
                      <th className="py-2 pr-3">Speed</th>
                      <th className="py-2 pr-3">Duration</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-white/5">
                    {allTracks.length === 0 ? (
                      <tr><td colSpan={6} className="py-4 text-center text-slate-500">No active tracks.</td></tr>
                    ) : (
                      allTracks.map((t) => (
                        <tr key={`${t.camera_id}-${t.track_id}`}>
                          <td className="py-2 pr-3 font-mono text-amber-300">{t.object_label}</td>
                          <td className="py-2 pr-3">{t.class_name} ({(t.confidence * 100).toFixed(0)}%)</td>
                          <td className="py-2 pr-3">{t.camera_id}</td>
                          <td className="py-2 pr-3">({t.center[0]}, {t.center[1]})</td>
                          <td className="py-2 pr-3">{t.speed_px} px/f</td>
                          <td className="py-2 pr-3">{t.tracking_duration_sec}s</td>
                        </tr>
                      ))
                    )}
                  </tbody>
                </table>
              </div>
            </section>
          )}

          {/* D. Activity Monitoring */}
          {(tab === 'dashboard' || tab === 'activities') && (
            <section className="rounded-xl border border-white/10 bg-slate-900/60 p-4 space-y-2">
              <div className="flex items-center justify-between">
                <h2 className="text-sm font-semibold text-white">Activity Monitoring (Model Observations Only)</h2>
                <span className="text-[11px] text-amber-300 flex items-center gap-1">
                  <ShieldAlert className="w-3.5 h-3.5" /> Not confirmed safety incidents
                </span>
              </div>
              <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-3 text-xs">
                {allActivities.length === 0 ? (
                  <p className="text-slate-500">Waiting for temporal activity observations...</p>
                ) : (
                  allActivities.map((a) => (
                    <div key={`${a.camera_id}-${a.track_id}`} className="p-3 rounded-lg bg-slate-950/70 border border-white/10">
                      <p className="text-[11px] text-slate-400">CAMERA: {a.camera_id} • ZONE: {a.zone_id}</p>
                      <p className="font-semibold text-white mt-0.5">{a.object_label}: {a.activity.replaceAll('_', ' ')}</p>
                      <p className="text-slate-400 mt-0.5">Confidence: {(a.confidence * 100).toFixed(0)}% • Duration: {a.duration_sec}s</p>
                    </div>
                  ))
                )}
              </div>
            </section>
          )}

          {/* E. Blueprint Monitoring */}
          {(tab === 'dashboard' || tab === 'blueprint') && (
            <section className="rounded-xl border border-white/10 bg-slate-900/60 p-4 space-y-3">
              <h2 className="text-sm font-semibold text-white">Blueprint Spatial Intelligence (Floor BLDG_A_F1)</h2>
              <div className="grid grid-cols-1 xl:grid-cols-3 gap-4">
                <div className="xl:col-span-2">
                  <img
                    src={`/api/v1/blueprint/render?floor_id=BLDG_A_F1&t=${bpTick}`}
                    alt="Factory Blueprint"
                    className="w-full rounded-lg border border-white/10 bg-slate-950"
                  />
                </div>
                <div className="space-y-2 text-xs">
                  <p className="font-semibold text-slate-200">Mapped Objects (Click to Inspect)</p>
                  {allSpatial.map((s) => (
                    <button
                      key={`${s.camera_id}-${s.track_id}`}
                      onClick={() => setSelectedSpatial(s)}
                      className="w-full text-left p-2.5 rounded-lg bg-slate-950/80 hover:bg-slate-800 border border-white/10"
                    >
                      <div className="font-semibold text-amber-300">{s.camera_id}:{s.object_label}</div>
                      <div className="text-slate-400">
                        {s.calibrated && s.meters_x !== null
                          ? `(${s.meters_x}m, ${s.meters_y}m) • Conf ${s.calibration_confidence}`
                          : s.mapping_status}
                      </div>
                    </button>
                  ))}
                  {selectedSpatial && (
                    <pre className="p-2.5 rounded bg-slate-950 border border-white/10 text-[11px] overflow-x-auto">
                      {JSON.stringify(selectedSpatial, null, 2)}
                    </pre>
                  )}
                </div>
              </div>
            </section>
          )}

          {/* F. Event Monitoring */}
          {(tab === 'dashboard' || tab === 'events') && (
            <section className="rounded-xl border border-white/10 bg-slate-900/60 p-4">
              <h2 className="text-sm font-semibold text-white mb-3">Safety & Spatial Events</h2>
              <div className="overflow-x-auto">
                <table className="w-full text-left text-xs">
                  <thead className="text-slate-400 border-b border-white/10">
                    <tr>
                      <th className="py-2 pr-3">Event ID</th>
                      <th className="py-2 pr-3">Severity</th>
                      <th className="py-2 pr-3">Camera / Track</th>
                      <th className="py-2 pr-3">Type</th>
                      <th className="py-2 pr-3">Description</th>
                      <th className="py-2 pr-3">Evidence</th>
                      <th className="py-2 text-right">Status</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-white/5">
                    {events.length === 0 ? (
                      <tr><td colSpan={7} className="py-4 text-center text-slate-500">No events emitted yet.</td></tr>
                    ) : (
                      events.map((ev) => (
                        <tr key={ev.event_id}>
                          <td className="py-2 pr-3 font-mono">{ev.event_id}</td>
                          <td className="py-2 pr-3">{ev.severity}</td>
                          <td className="py-2 pr-3">{ev.camera_id} / {ev.object_label ?? '-'}</td>
                          <td className="py-2 pr-3 font-medium">{ev.event_type}</td>
                          <td className="py-2 pr-3">{ev.description}</td>
                          <td className="py-2 pr-3">
                            {ev.evidence_url ? (
                              <a href={ev.evidence_url} target="_blank" rel="noreferrer" className="text-sky-400 hover:underline">View</a>
                            ) : '-'}
                          </td>
                          <td className="py-2 text-right">
                            {ev.status === 'ACKNOWLEDGED' ? (
                              <span className="inline-flex items-center gap-1 text-emerald-400"><CheckCircle2 className="w-3.5 h-3.5" /> Ack</span>
                            ) : (
                              <button onClick={() => handleAck(ev.event_id)} className="px-2 py-1 rounded bg-slate-800 hover:bg-slate-700 border border-white/10">
                                Acknowledge
                              </button>
                            )}
                          </td>
                        </tr>
                      ))
                    )}
                  </tbody>
                </table>
              </div>
            </section>
          )}

          {/* G. Camera Management */}
          {tab === 'management' && (
            <section className="space-y-4">
              <form onSubmit={handleConnect} className="rounded-xl border border-white/10 bg-slate-900/60 p-4 grid grid-cols-1 md:grid-cols-3 gap-3 text-xs">
                <input value={camId} onChange={(e) => setCamId(e.target.value)} placeholder="Camera ID" className="bg-slate-950 border border-white/10 rounded px-3 py-2" />
                <input value={camName} onChange={(e) => setCamName(e.target.value)} placeholder="Camera Name" className="bg-slate-950 border border-white/10 rounded px-3 py-2" />
                <input value={camZone} onChange={(e) => setCamZone(e.target.value)} placeholder="Zone" className="bg-slate-950 border border-white/10 rounded px-3 py-2" />
                <select value={sourceType} onChange={(e) => setSourceType(e.target.value)} className="bg-slate-950 border border-white/10 rounded px-3 py-2">
                  <option value="file">Local Video File</option>
                  <option value="rtsp">RTSP Stream</option>
                  <option value="webcam">Webcam</option>
                  <option value="synthetic">Synthetic Stream</option>
                </select>
                <input value={sourceVal} onChange={(e) => setSourceVal(e.target.value)} placeholder="Source path / URL" className="bg-slate-950 border border-white/10 rounded px-3 py-2" />
                <div className="flex gap-2">
                  <select value={trackerAlgo} onChange={(e) => setTrackerAlgo(e.target.value)} className="bg-slate-950 border border-white/10 rounded px-2 py-2 flex-1">
                    <option value="bytetrack">ByteTrack</option>
                    <option value="botsort">BoT-SORT</option>
                  </select>
                  <input type="number" min={1} max={30} value={fpsLimit} onChange={(e) => setFpsLimit(Number(e.target.value))} className="bg-slate-950 border border-white/10 rounded px-2 py-2 w-20" />
                </div>
                <div className="md:col-span-3 flex gap-2">
                  <button type="submit" className="px-4 py-2 rounded bg-amber-500 text-slate-950 font-semibold">Connect Camera</button>
                  <button type="button" onClick={handleTestConn} className="px-4 py-2 rounded bg-slate-800 border border-white/10">Test Connectivity</button>
                </div>
              </form>

              <div className="rounded-xl border border-white/10 bg-slate-900/60 p-4 space-y-2 text-xs">
                <h3 className="font-semibold text-white">Registered Cameras (Credentials Redacted)</h3>
                {cameras.map((c) => (
                  <div key={c.camera_id} className="flex items-center justify-between p-2.5 rounded bg-slate-950/70 border border-white/10">
                    <div>
                      <span className="font-semibold text-white">{c.camera_id}</span>
                      <span className="text-slate-400 ml-2">({c.source_type}: {c.source_masked} • {c.tracker_algorithm} • {c.status})</span>
                    </div>
                    <button onClick={() => disconnectCamera(c.camera_id).then(refresh)} className="px-2.5 py-1 rounded bg-rose-500/20 text-rose-300 border border-rose-500/30">
                      Disconnect
                    </button>
                  </div>
                ))}
              </div>

              <div className="rounded-xl border border-white/10 bg-slate-900/60 p-4 text-xs">
                <h3 className="font-semibold text-white mb-2">Loaded Models & Blueprint Config</h3>
                <pre className="bg-slate-950 p-3 rounded border border-white/10 overflow-x-auto">
                  {JSON.stringify({ modelsInfo, blueprintMeta }, null, 2)}
                </pre>
              </div>
            </section>
          )}
        </main>
      </div>
    </div>
  );
}

function KpiCard({ label, value, icon: Icon }: { label: string; value: string; icon: typeof Camera }) {
  return (
    <div className="rounded-xl border border-white/10 bg-slate-900/60 p-4 flex items-center justify-between">
      <div>
        <p className="text-xs text-slate-400">{label}</p>
        <p className="text-base font-semibold text-white mt-1">{value}</p>
      </div>
      <div className="p-2.5 rounded-lg bg-white/5 text-amber-400">
        <Icon className="w-5 h-5" />
      </div>
    </div>
  );
}
