"""Simulation clock and determinism enforcement.

Owns the authoritative notion of simulation time and, critically, *verifies*
it. In synchronous mode CARLA should advance by exactly the configured
timestep on every tick, but it will silently fail to when:

* the substep budget is misconfigured (validated in the config schema),
* a frame is dropped because the client stalled past the RPC timeout,
* another client is connected to the same server and also calling ``tick()``.

That last one is the nasty one: a stray ``manual_control.py`` in another
terminal will double-advance the world, and nothing in CARLA reports it. Every
time-derived KPI in this project -- jerk, reaction time, TTC -- would then be
wrong by a factor that varies through the run.

This class turns all three into a loud :class:`DeterminismError` rather than a
plausible-looking but invalid dataset.
"""

from __future__ import annotations

from typing import Optional

from platoon.core.exceptions import DeterminismError
from platoon.core.types import SimSnapshot
from platoon.telemetry.console import get_logger

__all__ = ["SimClock"]

_log = get_logger(__name__)


class SimClock:
    """Tracks tick count, simulation time and frame continuity."""

    def __init__(
        self,
        fixed_delta_seconds: float,
        strict: bool = True,
        tolerance: float = 1e-6,
        strict_frames: Optional[bool] = None,
    ) -> None:
        if fixed_delta_seconds <= 0:
            raise ValueError("fixed_delta_seconds must be positive")
        self._dt = fixed_delta_seconds
        self._strict = strict
        self._strict_frames = strict if strict_frames is None else strict_frames
        self._tolerance = tolerance

        self._tick = 0
        self._sim_time = 0.0
        self._last_frame: Optional[int] = None
        self._first_elapsed: Optional[float] = None
        self._violations = 0

    # -- advancing ---------------------------------------------------------- #
    def advance(
        self,
        frame: int,
        elapsed_seconds: float,
        server_delta: Optional[float],
        platform_time: float = 0.0,
    ) -> SimSnapshot:
        """Record one completed world tick and validate continuity.

        Args:
            frame: Server frame number from the world snapshot.
            elapsed_seconds: Server-reported elapsed simulation time.
            server_delta: Server-reported delta for this frame. ``None`` when
                unavailable (the first tick after settings are applied).
            platform_time: Server-side wall-clock stamp, for reference.
        """
        self._check_frame_continuity(frame)
        self._check_timestep(server_delta)

        self._tick += 1
        # Simulation time is derived from the tick count, not accumulated from
        # the server's float deltas: accumulation drifts over tens of thousands
        # of ticks, and an exact tick*dt makes every log row's time reproducible
        # to the bit.
        self._sim_time = self._tick * self._dt

        if self._first_elapsed is None:
            self._first_elapsed = elapsed_seconds
        self._last_frame = frame

        return SimSnapshot(
            tick=self._tick,
            frame=frame,
            sim_time=self._sim_time,
            dt=self._dt,
            platform_time=platform_time,
        )

    def _check_frame_continuity(self, frame: int) -> None:
        """Detect skipped frames, which indicate a competing tick source."""
        if self._last_frame is None:
            return
        delta = frame - self._last_frame
        if delta == 1:
            return
        message = (
            f"frame discontinuity at tick {self._tick}: expected frame "
            f"{self._last_frame + 1}, got {frame} (skipped {delta - 1}). "
            "Another client is probably ticking the same server, or the RPC "
            "timeout was exceeded."
        )
        self._violations += 1
        if self._strict_frames:
            raise DeterminismError(message)
        _log.warning(message)

    def _check_timestep(self, server_delta: Optional[float]) -> None:
        """Verify the server advanced by exactly the configured timestep."""
        if server_delta is None:
            return
        error = abs(server_delta - self._dt)
        if error <= self._tolerance:
            return
        message = (
            f"timestep divergence at tick {self._tick}: configured dt={self._dt}, "
            f"server reported {server_delta} (error {error:.3e}). Every "
            "time-derived metric would be invalid."
        )
        self._violations += 1
        if self._strict:
            raise DeterminismError(message)
        _log.warning(message)

    # -- state -------------------------------------------------------------- #
    @property
    def tick(self) -> int:
        return self._tick

    @property
    def sim_time(self) -> float:
        return self._sim_time

    @property
    def dt(self) -> float:
        return self._dt

    @property
    def rate_hz(self) -> float:
        return 1.0 / self._dt

    @property
    def frame(self) -> Optional[int]:
        return self._last_frame

    @property
    def violations(self) -> int:
        """Determinism violations observed (non-zero only in lenient mode)."""
        return self._violations

    def snapshot(self) -> SimSnapshot:
        """Current state without advancing."""
        return SimSnapshot(
            tick=self._tick,
            frame=self._last_frame or 0,
            sim_time=self._sim_time,
            dt=self._dt,
        )

    def reset(self) -> None:
        self._tick = 0
        self._sim_time = 0.0
        self._last_frame = None
        self._first_elapsed = None
        self._violations = 0

    def __repr__(self) -> str:  # pragma: no cover - diagnostic
        return f"SimClock(tick={self._tick}, t={self._sim_time:.3f}s, dt={self._dt})"
