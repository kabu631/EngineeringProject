"""Per-client request limit, so one visitor cannot run up the language model bill.

In memory: with several server processes each keeps its own count. Put a shared limit in the
reverse proxy if you run more than one."""

import threading
import time
from collections import deque


class RateLimiter:
    def __init__(self, per_minute: int, clock=time.monotonic) -> None:
        self.per_minute = per_minute
        self._clock = clock
        self._lock = threading.Lock()
        self._seen: dict[str, deque[float]] = {}

    def retry_after(self, client: str) -> int:
        """0 if the request may go ahead (and counts it), else the seconds to wait."""
        if self.per_minute <= 0:
            return 0
        now = self._clock()
        with self._lock:
            if len(self._seen) > 10_000:
                self._seen = {c: q for c, q in self._seen.items() if q and q[-1] > now - 60}
            times = self._seen.setdefault(client, deque())
            while times and times[0] <= now - 60:
                times.popleft()
            if len(times) >= self.per_minute:
                return max(1, round(times[0] + 60 - now))
            times.append(now)
            return 0
