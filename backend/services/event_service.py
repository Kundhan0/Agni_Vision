from collections import deque
from backend.schemas.events import SafetyEvent


class EventService:
    def __init__(self, max_events: int = 500, max_logs: int = 500):
        self._events: deque[SafetyEvent] = deque(maxlen=max_events)
        self._nl_logs: deque[str] = deque(maxlen=max_logs)

    def add_events(self, events: list[dict], nl_logs: list[str]):
        for e in events:
            self._events.appendleft(SafetyEvent(**e))
        for line in nl_logs:
            self._nl_logs.appendleft(line)

    def list_events(self, limit: int = 100) -> list[SafetyEvent]:
        return list(self._events)[:limit]

    def list_logs(self, limit: int = 100) -> list[str]:
        return list(self._nl_logs)[:limit]

    def acknowledge_event(self, event_id: str) -> bool:
        for ev in self._events:
            if ev.event_id == event_id:
                ev.acknowledged = True
                return True
        return False
