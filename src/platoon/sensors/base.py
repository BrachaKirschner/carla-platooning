"""Base sensor wrapper: synchronous-mode data retrieval."""

from __future__ import annotations

import threading
from collections import deque
from typing import Any, Deque, Generic, List, Optional, Tuple, TypeVar

from platoon.telemetry.console import get_logger

__all__ = ["SensorBase"]

_log = get_logger(__name__)

T = TypeVar("T")


class SensorBase(Generic[T]):
    """Wrap a CARLA sensor actor and convert its payload to a domain type."""

    #: Subclasses set the blueprint id they wrap.
    blueprint_id: str = ""

    def __init__(self, actor: Any, name: str, max_queue: int = 64) -> None:
        if max_queue < 1:
            raise ValueError("max_queue must be at least 1")
        self._actor = actor
        self._name = name
        self._max_queue = max_queue
        self._buffer: Deque[Any] = deque()
        self._lock = threading.Lock()
        self._latest: Optional[T] = None
        self._latest_frame: int = -1
        self._received = 0
        self._dropped = 0
        self._listening = False
        self.start()

    # lifecycle
    def start(self) -> None:
        with self._lock:
            if self._listening:
                return
            self._listening = True
        try:
            self._actor.listen(self._on_data)
        except Exception:
            with self._lock:
                self._listening = False
            raise

    def stop(self) -> None:
        with self._lock:
            if not self._listening:
                return
            self._listening = False
        try:
            self._actor.stop()
        except Exception as exc:  # pragma: no cover - teardown robustness
            _log.debug("could not stop sensor %s: %s", self._name, exc)

    def destroy(self) -> None:
        """Stop callbacks before destroying the sensor actor."""
        self.stop()
        try:
            if getattr(self._actor, "is_alive", True):
                self._actor.destroy()
        except Exception as exc:  # pragma: no cover
            _log.debug("could not destroy sensor %s: %s", self._name, exc)

    # data flow
    def _on_data(self, data: Any) -> None:
        """Store one payload from CARLA's sensor callback thread."""
        with self._lock:
            if not self._listening:
                return
            self._received += 1
            if len(self._buffer) == self._max_queue:
                # Keep the most recent payload; event loss remains visible in dropped.
                self._buffer.popleft()
                self._dropped += 1
            self._buffer.append(data)

    def _take_eligible(self, frame: int) -> List[Tuple[Any, int]]:
        """Remove buffered payloads no newer than ``frame``."""
        eligible: List[Tuple[Any, int]] = []
        future: Deque[Any] = deque()
        with self._lock:
            while self._buffer:
                data = self._buffer.popleft()
                data_frame = int(getattr(data, "frame", frame))
                if data_frame <= frame:
                    eligible.append((data, data_frame))
                else:
                    future.append(data)
            self._buffer.extend(future)
        return eligible

    def poll(self, frame: int) -> Optional[T]:
        """Update the cache from the newest eligible payload and return it.

        Only the newest payload up to ``frame`` is converted. If it cannot be
        converted, earlier payloads from the same batch are not retried and the
        existing cached measurement is returned. Before the first successful
        conversion, the result is ``None``.
        """
        newest_raw: Optional[Any] = None
        newest_frame = self._latest_frame
        for data, data_frame in self._take_eligible(frame):
            if data_frame >= newest_frame:
                newest_raw = data
                newest_frame = data_frame

        if newest_raw is None:
            return self._latest

        try:
            converted = self.convert(newest_raw)
        except Exception as exc:
            _log.warning("%s: could not convert sensor payload: %s", self._name, exc)
        else:
            self._latest = converted
            self._latest_frame = newest_frame
        return self._latest

    def drain_all(self, frame: int) -> List[T]:
        """Return every buffered measurement up to ``frame``.

        Event sensors use this method so multiple events in one frame are preserved.
        Events already evicted from the bounded buffer cannot be returned.
        """
        events: List[T] = []
        for data, _data_frame in self._take_eligible(frame):
            try:
                events.append(self.convert(data))
            except Exception as exc:  # pragma: no cover
                _log.warning("%s: could not convert sensor payload: %s", self._name, exc)
        return events

    def convert(self, data: Any) -> T:
        """Convert a CARLA payload into a domain measurement type."""
        raise NotImplementedError

    # introspection
    @property
    def name(self) -> str:
        return self._name

    @property
    def actor(self) -> Any:
        return self._actor

    def latest(self) -> Optional[T]:
        """Most recent successfully converted measurement, if one exists."""
        return self._latest

    def age(self, frame: int, dt: float) -> float:
        """Age of the cached measurement, or infinity before the first success."""
        if self._latest_frame < 0:
            return float("inf")
        return max(0, frame - self._latest_frame) * dt

    @property
    def received(self) -> int:
        """Number of payloads accepted from the callback while listening."""
        return self._received

    @property
    def dropped(self) -> int:
        """Number of payloads evicted because the buffer was full."""
        return self._dropped

    def __repr__(self) -> str:  # pragma: no cover - diagnosticn
        return f"{type(self).__name__}(name={self._name!r}, received={self._received})"
