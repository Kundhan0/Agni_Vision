import math
from collections import deque


class MovementAnalyzer:
    @staticmethod
    def compute_motion(trail: deque) -> tuple[float, float | None]:
        if len(trail) < 2:
            return 0.0, None
        x1, y1 = trail[-2]
        x2, y2 = trail[-1]
        dx = x2 - x1
        dy = y2 - y1
        speed = math.hypot(dx, dy)
        angle = math.degrees(math.atan2(dy, dx)) if speed > 0.5 else None
        return round(speed, 2), (round(angle, 1) if angle is not None else None)
