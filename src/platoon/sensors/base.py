"""Base sensor wrapper: synchronous-mode data retrieval.

CARLA sensors are asynchronous. ``sensor.listen(callback)`` fires from a
background thread whenever the server produces data, which does not compose
with a synchronous tick loop: by the time the client reads a sensor attribute,
the data may be from the previous frame, or may not have arrived at all.

The standard fix is a queue per sensor, drained after each ``world.tick()``.
Two details decide whether it works:

**Never block on the queue.** The common example code calls ``queue.get()``
with a timeout, which is correct only when ``sensor_tick == 0`` and the sensor
therefore produces exactly one frame per tick. With a slower ``sensor_tick``
the sensor legitimately produces nothing on most ticks and a blocking get
stalls the whole simulation for the timeout duration, every tick. This wrapper
drains non-blocking and keeps the most recent frame.

**Track staleness explicitly.** A measurement from three ticks ago is not the
same as a fresh one. The wrapper reports the age of what it returns, so the
estimator can weight or reject it rather than silently treating stale data as
current -- which is exactly the failure that makes a fused estimate lag.
"""

from __future__ import annotations

import queue
from typing import Any, Callable, Generic, List, Optional, TypeVar

from platoon.telemetry.console import get_logger

__all__ = ["SensorBase"]

_log = get_logger(__name__)

T = TypeVar("T")


class SensorBase(Generic[T]):
    """Owns a CARLA sensor actor and converts its payload to a domain type."""

    #: Subclasses set the blueprint id they wrap.
    blueprint_id: str = ""

    def __init__(self, actor: Any, name: str, max_queue: int = 64) -> None:
        self._actor = actor
        self._name = name
        self._queue: "queue.Queue[Any]" = queue.Queue(maxsize=max_queue)
        self._latest: Optional[T] = None
        self._latest_frame: int = -1
        self._received = 0
        self._dropped = 0
        self._listening = False
        self.start()

    # -- lifecycle ---------------------------------------------------------- #
    def start(self) -> None:
        if self._listening:
            return
        self._actor.listen(self._on_data)
        self._listening = True

    def stop(self) -> None:
        if not self._listening:
            return
        try:
            self._actor.stop()
        except Exception as exc:  # pragma: no cover - teardown robustness
            _log.debug("could not stop sensor %s: %s", self._name, exc)
        self._listening = False

    def destroy(self) -> None:
        """Stop listening and destroy the actor.

        Stopping first is load-bearing: a callback firing against a freed actor
        crashes the client process, not just the run.
        """
        self.stop()
        try:
            if getattr(self._actor, "is_alive", True):
                self._actor.destroy()
        except Exception as exc:  # pragma: no cover
            _log.debug("could not destroy sensor %s: %s", self._name, exc)

    # -- data flow ---------------------------------------------------------- #
    def _on_data(self, data: Any) -> None:
        """CARLA callback. Runs on a background thread, so it stays trivial."""
        try:
            self._queue.put_nowait(data)
        except queue.Full:
            # Dropping the oldest keeps the freshest data, which is what a
            # controller needs. Counted so the loss is visible, not silent.
            self._dropped += 1
            try:
                self._queue.get_nowait()
                self._queue.put_nowait(data)
            except queue.Empty:  # pragma: no cover - race
                pass

    def poll(self, frame: int) -> Optional[T]:
        """Drain the queue and return the newest measurement at or before ``frame``.

        Returns ``None`` only if no measurement has ever been received.
        """
        newest_raw: Optional[Any] = None
        while True:
            try:
                data = self._queue.get_nowait()
            except queue.Empty:
                break
            self._received += 1
            data_frame = int(getattr(data, "frame", frame))
            if data_frame > frame:
                # Ahead of the current tick: keep it for the next poll rather
                # than reporting the future as the present.
                try:
                    self._queue.put_nowait(data)
                except queue.Full:  # pragma: no cover
                    pass
                break
            newest_raw = data
            self._latest_frame = data_frame

        if newest_raw is not None:
            try:
                self._latest = self.convert(newest_raw)
            except Exception as exc:  # pragma: no cover - malformed payload
                _log.warning("%s: could not convert sensor payload: %s", self._name, exc)
        return self._latest

    def drain_all(self, frame: int) -> List[T]:
        """Return every measurement up to ``frame``, not just the newest.

        Used by event-style sensors -- collisions -- where each measurement is
        an event that must not be overwritten by a later one.
        """
        events: List[T] = []
        while True:
            try:
                data = self._queue.get_nowait()
            except queue.Empty:
                break
            self._received += 1
            if int(getattr(data, "frame", frame)) > frame:
                try:
                    self._queue.put_nowait(data)
                except queue.Full:  # pragma: no cover
                    pass
                break
            try:
                events.append(self.convert(data))
            except Exception as exc:  # pragma: no cover
                _log.warning("%s: could not convert sensor payload: %s", self._name, exc)
        return events

    def convert(self, data: Any) -> T:
        """Convert a CARLA payload into a domain measurement type."""
        raise NotImplementedError

    # -- introspection ------------------------------------------------------ #
    @property
    def name(self) -> str:
        return self._name

    @property
    def actor(self) -> Any:
        return self._actor

    def latest(self) -> Optional[T]:
        return self._latest

    def age(self, frame: int, dt: float) -> float:
        """Age of the most recent measurement in seconds."""
        if self._latest_frame < 0:
            return float("inf")
        return max(0, frame - self._latest_frame) * dt

    @property
    def received(self) -> int:
        return self._received

    @property
    def dropped(self) -> int:
        return self._dropped

    def __repr__(self) -> str:  # pragma: no cover - diagnostic
        return f"{type(self).__name__}(name={self._name!r}, received={self._received})"
