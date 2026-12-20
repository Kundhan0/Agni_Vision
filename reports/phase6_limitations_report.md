# Agni Map Vision AI — Phase 6 Limitations Report

1. **In-Memory Event & Camera Registry State:**
   - Camera connections and recent events (`EventManager`, max `1000`) are stored in memory; restarting `uvicorn` clears runtime stream state unless persisted to a database in a future integration phase.
2. **Thread-Level GPU Sharing:**
   - Each connected camera holds its own YOLO tracker instance for isolated ByteTrack/BoT-SORT state while sharing `Phase4PoseEstimator` under a mutex lock (`pose_lock`). Scaling beyond 4–6 concurrent high-FPS streams on a single 12 GB GPU will require batched multi-stream inference or frame-skipping.
3. **Browser Subagent Quota During Final Verification:**
   - The automated browser subagent encountered a `RESOURCE_EXHAUSTED` (429) quota error; live UI rendering and backend connectivity were verified via direct `uvicorn` + `vite` + `curl` + headless Chrome screenshot capture instead.
4. **Advisory & Standalone Scope:**
   - This system remains independent of Agni Purva, Agni Netra, and the main Agni Map website. All alerts are advisory only and require human operator review.
