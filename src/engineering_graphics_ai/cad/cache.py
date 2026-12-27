"""SHA-256 content-addressed bounded LRU cache for CAD geometry analyses."""

from __future__ import annotations

import hashlib
import threading
from collections import OrderedDict
from typing import Any, Callable, TypeVar

T = TypeVar("T")


class ContentHashCache:
    """Thread-safe bounded LRU cache keyed by (namespace, sha256(bytes))."""

    def __init__(self, max_entries: int = 64) -> None:
        self.max_entries = max(1, max_entries)
        self._store: OrderedDict[tuple[str, str], Any] = OrderedDict()
        self._lock = threading.Lock()
        self.hits = 0
        self.misses = 0

    @staticmethod
    def digest(data: bytes) -> str:
        return hashlib.sha256(data).hexdigest()

    def get_or_compute(self, namespace: str, data: bytes, compute: Callable[[], T]) -> tuple[T, bool]:
        """Return (value, cache_hit)."""
        key = (namespace, self.digest(data))
        with self._lock:
            if key in self._store:
                self._store.move_to_end(key)
                self.hits += 1
                return self._store[key], True
            self.misses += 1
        value = compute()
        with self._lock:
            self._store[key] = value
            self._store.move_to_end(key)
            while len(self._store) > self.max_entries:
                self._store.popitem(last=False)
        return value, False

    def stats(self) -> dict[str, int]:
        with self._lock:
            return {
                "entries": len(self._store),
                "max_entries": self.max_entries,
                "hits": self.hits,
                "misses": self.misses,
            }


GLOBAL_CAD_CACHE = ContentHashCache(max_entries=64)
