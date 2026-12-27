"""Thread-safe SSE state broadcaster and bounded turn-pruning snapshot store."""

from __future__ import annotations

import queue
import threading
from dataclasses import dataclass
from typing import Any


class StateBroadcaster:
    """Pub/sub broadcaster for Server-Sent Events with bounded coalescing queues."""

    def __init__(
        self,
        shutdown_event: threading.Event | None = None,
        max_clients: int = 16,
        queue_size: int = 16,
    ) -> None:
        self._shutdown_event = shutdown_event if shutdown_event is not None else threading.Event()
        self._max_clients = max(1, int(max_clients))
        self._queue_size = max(1, int(queue_size))
        self._lock = threading.Lock()
        self._subscribers: list[queue.Queue[dict[str, Any] | None]] = []
        self._seq = 0

    @property
    def client_count(self) -> int:
        with self._lock:
            return len(self._subscribers)

    @property
    def seq(self) -> int:
        with self._lock:
            return self._seq

    def subscribe(self) -> queue.Queue[dict[str, Any] | None] | None:
        with self._lock:
            if self._shutdown_event.is_set() or len(self._subscribers) >= self._max_clients:
                return None
            q: queue.Queue[dict[str, Any] | None] = queue.Queue(maxsize=self._queue_size)
            self._subscribers.append(q)
            return q

    def unsubscribe(self, q: queue.Queue[dict[str, Any] | None]) -> None:
        with self._lock:
            try:
                self._subscribers.remove(q)
            except ValueError:
                pass

    def publish(self, event_type: str, payload: Any) -> int:
        if self._shutdown_event.is_set():
            return 0
        with self._lock:
            self._seq += 1
            msg = {"seq": self._seq, "type": str(event_type), "payload": payload}
            subs = list(self._subscribers)

        for q in subs:
            if self._shutdown_event.is_set():
                return 0
            try:
                q.put_nowait(msg)
            except queue.Full:
                try:
                    q.get_nowait()
                except queue.Empty:
                    pass
                try:
                    q.put_nowait(msg)
                except queue.Full:
                    pass
        return msg["seq"]

    def shutdown(self) -> None:
        self._shutdown_event.set()
        with self._lock:
            subs = list(self._subscribers)
        for q in subs:
            try:
                q.put_nowait(None)
            except queue.Full:
                try:
                    q.get_nowait()
                except queue.Empty:
                    pass
                try:
                    q.put_nowait(None)
                except queue.Full:
                    pass


@dataclass
class DartSnapshot:
    jpeg: bytes
    width: int
    height: int
    px: float
    py: float


class SnapshotStore:
    """Keeps dart snapshots for the active turn plus the 1 most recently committed turn."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._items: dict[int, DartSnapshot] = {}
        self._previous_turn_ids: set[int] = set()

    @property
    def size(self) -> int:
        with self._lock:
            return len(self._items)

    def put(
        self,
        dart_id: int,
        jpeg: bytes,
        width: int,
        height: int,
        px: float,
        py: float,
    ) -> None:
        with self._lock:
            self._items[int(dart_id)] = DartSnapshot(
                jpeg=bytes(jpeg),
                width=int(width),
                height=int(height),
                px=float(px),
                py=float(py),
            )

    def get(self, dart_id: int) -> DartSnapshot | None:
        with self._lock:
            return self._items.get(int(dart_id))

    def has(self, dart_id: int) -> bool:
        with self._lock:
            return int(dart_id) in self._items

    def update_point(self, dart_id: int, px: float, py: float) -> bool:
        with self._lock:
            snap = self._items.get(int(dart_id))
            if snap is None:
                return False
            snap.px = float(px)
            snap.py = float(py)
            return True

    def remove(self, dart_id: int) -> None:
        with self._lock:
            key = int(dart_id)
            self._items.pop(key, None)
            self._previous_turn_ids.discard(key)

    def on_turn_committed(self, turn_dart_ids: list[int]) -> None:
        """Retain the just-committed turn for 1-step undo and prune all older/orphaned IDs."""
        with self._lock:
            keep_ids = {int(did) for did in turn_dart_ids if did is not None}
            for old_id in list(self._items.keys()):
                if old_id not in keep_ids:
                    self._items.pop(old_id, None)
            self._previous_turn_ids = keep_ids

    def clear(self) -> None:
        with self._lock:
            self._items.clear()
            self._previous_turn_ids.clear()
