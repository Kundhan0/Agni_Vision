"""Event storage, acknowledgment, retention, and JSON log export manager."""

from collections import deque
import json
from pathlib import Path


class EventManager:
    """Manages structured Phase 4 safety events with access-controlled export."""

    def __init__(self, max_events: int = 1000, authorized_roles: set[str] | None = None) -> None:
        self._events: deque[dict] = deque(maxlen=max_events)
        self.authorized_roles = authorized_roles or {"safety_supervisor", "admin"}

    def add_events(self, events: list[dict]) -> None:
        for ev in events:
            self._events.appendleft(ev)

    def list_events(self, limit: int = 100, event_type: str | None = None) -> list[dict]:
        items = list(self._events)
        if event_type:
            items = [e for e in items if e["event_type"] == event_type]
        return items[:limit]

    def acknowledge(self, event_id: str, reviewer_role: str = "safety_supervisor") -> bool:
        if reviewer_role not in self.authorized_roles:
            raise PermissionError(f"Role '{reviewer_role}' is not authorized to acknowledge events.")
        for ev in self._events:
            if ev["event_id"] == event_id:
                ev["status"] = "ACKNOWLEDGED"
                return True
        return False

    def export_json(self, out_path: str | Path, reviewer_role: str = "safety_supervisor") -> Path:
        if reviewer_role not in self.authorized_roles:
            raise PermissionError(f"Role '{reviewer_role}' is not authorized to export evidence logs.")
        p = Path(out_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(list(self._events), indent=2))
        return p
