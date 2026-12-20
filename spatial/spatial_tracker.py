"""Multi-camera spatial tracker combining Phase 3/4 outputs into blueprint coordinates."""

from collections import deque
import math
from spatial.coordinate_mapper import CoordinateMapper


class SpatialTracker:
    """
    Maintains blueprint-space trajectories per camera-local track ID.
    Never merges two temporary camera-local track IDs into one verified identity;
    explicitly flags spatially proximate observations across overlapping cameras as UNCERTAIN_OVERLAP.
    """

    def __init__(self, coordinate_mapper: CoordinateMapper, max_trail: int = 40, overlap_radius_px: float = 45.0) -> None:
        self.coordinate_mapper = coordinate_mapper
        self.max_trail = max_trail
        self.overlap_radius_px = overlap_radius_px
        self._trails: dict[str, deque] = {}

    def update_from_tracks(self, camera_id: str, track_state: dict) -> dict:
        observations = []
        for tr in track_state.get("active_tracks", []):
            tid = tr["track_id"]
            mapped = self.coordinate_mapper.map_observation(
                camera_id=camera_id,
                track_id=tid,
                class_name=tr["class_name"],
                bbox=tr["bbox"],
                timestamp=track_state.get("timestamp"),
            )
            mapped["object_label"] = tr.get("object_label", f"{tr['class_name'].upper()}_{tid:03d}")
            mapped["detection_confidence"] = tr.get("confidence", 0.0)
            key = f"{camera_id}:{tid}"
            if mapped["blueprint_x"] is not None and mapped["blueprint_y"] is not None:
                buf = self._trails.setdefault(key, deque(maxlen=self.max_trail))
                buf.append([mapped["blueprint_x"], mapped["blueprint_y"]])
                mapped["blueprint_trajectory"] = list(buf)
            else:
                mapped["blueprint_trajectory"] = []
            observations.append(mapped)

        return {"camera_id": camera_id, "observations": observations}

    def aggregate_multi_camera(self, per_camera_obs: dict[str, list[dict]]) -> dict:
        """
        Aggregates observations across cameras while preserving camera-specific IDs
        and reporting uncertain spatial overlaps explicitly.
        """
        all_obs = []
        for cid, obs_list in per_camera_obs.items():
            all_obs.extend(obs_list)

        uncertain_overlaps = []
        valid_obs = [o for o in all_obs if o.get("blueprint_x") is not None]
        for i in range(len(valid_obs)):
            for j in range(i + 1, len(valid_obs)):
                a, b = valid_obs[i], valid_obs[j]
                if a["camera_id"] == b["camera_id"] or a["floor_id"] != b["floor_id"]:
                    continue
                if a["object_class"] != b["object_class"]:
                    continue
                dist = math.hypot(a["blueprint_x"] - b["blueprint_x"], a["blueprint_y"] - b["blueprint_y"])
                if dist <= self.overlap_radius_px:
                    uncertain_overlaps.append({
                        "status": "UNCERTAIN_OVERLAP",
                        "observation_a": f"{a['camera_id']}:{a['object_label']}",
                        "observation_b": f"{b['camera_id']}:{b['object_label']}",
                        "distance_px": round(dist, 2),
                        "note": "Overlapping camera observations within proximity radius; no cross-camera biometric identity asserted.",
                    })

        return {
            "observations": all_obs,
            "uncertain_cross_camera_overlaps": uncertain_overlaps,
        }
