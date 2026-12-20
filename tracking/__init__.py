"""
Agni Map Phase 3 Tracking Package.
Provides ByteTrack, BoT-SORT, persistent track lifecycle, trajectories,
structured event generation, and OpenCV visualization.
"""

from .botsort_tracker import BoTSORTTracker
from .bytetrack_tracker import ByteTrackTracker
from .event_generator import TrackingEventGenerator
from .track_manager import TrackManager
from .track_visualizer import TrackVisualizer
from .trajectory_manager import TrajectoryManager

__all__ = [
    "ByteTrackTracker",
    "BoTSORTTracker",
    "TrackManager",
    "TrajectoryManager",
    "TrackVisualizer",
    "TrackingEventGenerator",
]
