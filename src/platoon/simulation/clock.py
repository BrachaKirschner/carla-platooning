"""Simulation clock and determinism enforcement."""

from __future__ import annotations

import math
from typing import Optional

from platoon.core.exceptions import DeterminismError
from platoon.core.types import SimSnapshot
from platoon.telemetry.console import get_logger

__all__ = ["SimClock"]

_log = get_logger(__name__)


class SimClock:
    """Tracks accepted ticks, nominal simulation time, and frame continuity.

    Lenient violations still advance nominal time by the configured timestep.
    When ``strict_frames`` is omitted, it follows ``strict``.
    """

    def __init__(
        self,
        fixed_delta_seconds: float,
        strict: bool = True,
        tolerance: float = 1e-6,
        strict_frames: Optional[bool] = None,
    ) -> None:
        if not math.isfinite(fixed_delta_seconds) or fixed_delta_seconds <= 0:
            raise ValueError("fixed_delta_seconds must be finite and positive")
        if not math.isfinite(tolerance) or tolerance < 0:
            raise ValueError("tolerance must be finite and non-negative")
        self._dt = fixed_delta_seconds
        self._strict = strict
        self._strict_frames = strict if strict_frames is None else strict_frames
        self._tolerance = tolerance

        self._tick = 0
        self._sim_time = 0.0
        self._last_frame: Optional[int] = None
        self._platform_time = 0.0
        self._violations = 0

    # advancing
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
            elapsed_seconds: Server elapsed time. Nominal run time is based on
                the accepted tick count instead.
            server_delta: Server-reported delta for this frame. ``None`` skips
                validation when unavailable or on the first post-settings tick.
            platform_time: Server-side wall-clock stamp, for reference.
        """
        self._check_frame_continuity(frame)
        self._check_timestep(server_delta)

        self._tick += 1
        # Use nominal time so lenient timestep violations do not distort the run clock.
        self._sim_time = self._tick * self._dt

        self._last_frame = frame
        self._platform_time = platform_time

        return SimSnapshot(
            tick=self._tick,
            frame=frame,
            sim_time=self._sim_time,
            dt=self._dt,
            platform_time=platform_time,
        )

    def _check_frame_continuity(self, frame: int) -> None:
        """Check that server frames advance consecutively."""
        if self._last_frame is None:
            return
        delta = frame - self._last_frame
        if delta == 1:
            return
        if delta == 0:
            detail = f"duplicate frame {frame}"
        elif delta < 0:
            detail = f"frame moved backwards from {self._last_frame} to {frame}"
        else:
            detail = f"skipped {delta - 1} frame(s)"
        message = (
            f"frame discontinuity on attempted tick {self._tick + 1}: expected "
            f"frame {self._last_frame + 1}, got {frame} ({detail}). Another "
            "client may be ticking the server."
        )
        self._report_violation(message, strict=self._strict_frames)

    def _check_timestep(self, server_delta: Optional[float]) -> None:
        """Check the reported timestep against the configured tolerance."""
        if server_delta is None:
            return
        if not math.isfinite(server_delta):
            self._report_violation(
                f"timestep divergence on attempted tick {self._tick + 1}: "
                f"server delta must be finite, got {server_delta!r}",
                strict=self._strict,
            )
            return
        error = abs(server_delta - self._dt)
        if error <= self._tolerance:
            return
        message = (
            f"timestep divergence on attempted tick {self._tick + 1}: configured "
            f"dt={self._dt}, server reported {server_delta} (error {error:.3e})"
        )
        self._report_violation(message, strict=self._strict)

    def _report_violation(self, message: str, *, strict: bool) -> None:
        self._violations += 1
        if strict:
            raise DeterminismError(message)
        _log.warning(message)

    # state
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
        """Number of determinism violations observed, including rejected ticks."""
        return self._violations

    def snapshot(self) -> SimSnapshot:
        """Current state without advancing."""
        return SimSnapshot(
            tick=self._tick,
            frame=self._last_frame or 0,
            sim_time=self._sim_time,
            dt=self._dt,
            platform_time=self._platform_time,
        )

    def reset(self) -> None:
        """Reset the clock and violation count."""
        self._tick = 0
        self._sim_time = 0.0
        self._last_frame = None
        self._platform_time = 0.0
        self._violations = 0

    def __repr__(self) -> str:  # pragma: no cover - diagnostic
        return f"SimClock(tick={self._tick}, t={self._sim_time:.3f}s, dt={self._dt})"
