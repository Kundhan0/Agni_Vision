# Agni Map Vision AI — Phase 5 Limitations Report

1. **Planar Ground-Plane Assumption (2D Homography):**
   - Perspective homography assumes tracked objects' bottom-center points lie on a flat factory floor plane (`Z = 0`). Elevated walkways, ramps, or tall occluded objects whose feet are hidden introduce projection error.
2. **Synthetic Blueprint & Reference Points:**
   - Real site blueprints and surveyed camera reference points are not yet available; current metrics reflect synthetic sample calibration (`60m x 40m` grid).
3. **Cross-Camera Association:**
   - Overlapping camera views flag spatially proximate detections as `UNCERTAIN_OVERLAP` while preserving camera-specific IDs; verified cross-camera re-identification is not implemented.
4. **Lens Distortion:**
   - Wide-angle fisheye CCTV lenses require intrinsic radial-distortion unwarping before homography calibration to avoid edge mapping drift.
