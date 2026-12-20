class OccupancyMonitor:
    """Tracks per-zone occupancy history and capacity thresholds."""

    def __init__(self):
        self.history: dict[str, list[int]] = {}

    def record(self, occupancy: dict[str, int]):
        for zone_id, count in occupancy.items():
            buf = self.history.setdefault(zone_id, [])
            buf.append(count)
            if len(buf) > 100:
                buf.pop(0)
