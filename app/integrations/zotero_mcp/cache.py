import threading
from copy import deepcopy
from time import monotonic
from typing import Any


class TTLCache:
    def __init__(self, ttl_seconds: float) -> None:
        self.ttl_seconds = ttl_seconds
        self._values: dict[Any, tuple[float, Any]] = {}
        self._lock = threading.Lock()

    def get(self, key: Any) -> Any | None:
        now = monotonic()
        with self._lock:
            cached = self._values.get(key)
            if cached is None:
                return None
            expires_at, value = cached
            if expires_at <= now:
                self._values.pop(key, None)
                return None
            return deepcopy(value)

    def set(self, key: Any, value: Any) -> None:
        with self._lock:
            self._values[key] = (
                monotonic() + self.ttl_seconds,
                deepcopy(value),
            )

    def clear(self) -> None:
        with self._lock:
            self._values.clear()


SEARCH_CACHE = TTLCache(ttl_seconds=5 * 60)
FALLBACK_FULLTEXT_CACHE = TTLCache(ttl_seconds=30 * 60)
