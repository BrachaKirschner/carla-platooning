"""Wall-clock profiling of the control loop.

The architecture separates two things the brief conflates: the simulation runs
in *synchronous* mode (deterministic, not wall-clock real-time) so that the
KPIs are reproducible, while real-time *feasibility* is argued separately from
measured per-tick compute cost.

This module supplies that measurement. The headline number for the report is
the real-time factor: ``compute_time / fixed_delta_seconds``. A 95th-percentile
value below 1.0 is evidence the pipeline would hold its deadline on this
hardware.

``perf_counter`` is used rather than ``time``: it is monotonic and unaffected
by clock adjustments during a long batch run.
"""

from __future__ import annotations

import time
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Dict, List, Optional

__all__ = ["TickProfiler", "ScopedTimer", "TimingStats"]


@dataclass(frozen=True, slots=True)
class TimingStats:
    """Summary statistics for one profiled section, in milliseconds."""

    name: str
    count: int
    mean_ms: float
    median_ms: float
    p95_ms: float
    max_ms: float
    total_ms: float

    def real_time_factor(self, dt: float, percentile: str = "p95") -> float:
        """Ratio of compute time to the simulation timestep."""
        value = {"mean": self.mean_ms, "median": self.median_ms,
                 "p95": self.p95_ms, "max": self.max_ms}[percentile]
        return (value / 1000.0) / dt


class ScopedTimer:
    """Context manager recording one section's duration into a profiler."""

    __slots__ = ("_profiler", "_name", "_start")

    def __init__(self, profiler: "TickProfiler", name: str) -> None:
        self._profiler = profiler
        self._name = name
        self._start = 0.0

    def __enter__(self) -> "ScopedTimer":
        self._start = time.perf_counter()
        return self

    def __exit__(self, *exc_info: object) -> None:
        elapsed = time.perf_counter() - self._start
        self._profiler.record(self._name, elapsed)


class TickProfiler:
    """Collects per-section wall-clock timings across a run.

    Cheap enough to leave permanently enabled: one ``perf_counter`` pair and a
    list append per section per tick.
    """

    def __init__(self, enabled: bool = True, max_samples: int = 200_000) -> None:
        self._enabled = enabled
        self._max_samples = max_samples
        self._samples: Dict[str, List[float]] = defaultdict(list)
        self._tick_start: Optional[float] = None
        self._last_tick_s: float = 0.0

    @property
    def enabled(self) -> bool:
        return self._enabled

    def section(self, name: str) -> ScopedTimer:
        """``with profiler.section("control"): ...``"""
        return ScopedTimer(self, name)

    def record(self, name: str, seconds: float) -> None:
        if not self._enabled:
            return
        samples = self._samples[name]
        if len(samples) < self._max_samples:
            samples.append(seconds)

    # -- whole-tick timing -------------------------------------------------- #
    def begin_tick(self) -> None:
        if self._enabled:
            self._tick_start = time.perf_counter()

    def end_tick(self) -> float:
        """Close the current tick and return its duration in seconds."""
        if not self._enabled or self._tick_start is None:
            return 0.0
        elapsed = time.perf_counter() - self._tick_start
        self.record("tick_total", elapsed)
        self._tick_start = None
        self._last_tick_s = elapsed
        return elapsed

    @property
    def last_tick_seconds(self) -> float:
        """Duration of the most recently completed tick, for telemetry."""
        return self._last_tick_s

    # -- reporting ---------------------------------------------------------- #
    def stats(self, name: str) -> Optional[TimingStats]:
        samples = self._samples.get(name)
        if not samples:
            return None
        ordered = sorted(samples)
        n = len(ordered)
        # Nearest-rank percentile: unambiguous and standard for latency data.
        p95_index = min(n - 1, max(0, int(round(0.95 * n)) - 1))
        return TimingStats(
            name=name,
            count=n,
            mean_ms=1000.0 * sum(ordered) / n,
            median_ms=1000.0 * ordered[n // 2],
            p95_ms=1000.0 * ordered[p95_index],
            max_ms=1000.0 * ordered[-1],
            total_ms=1000.0 * sum(ordered),
        )

    def all_stats(self) -> Dict[str, TimingStats]:
        return {
            name: stats
            for name in sorted(self._samples)
            if (stats := self.stats(name)) is not None
        }

    def summary(self, dt: Optional[float] = None) -> Dict[str, object]:
        """Serialisable profiling summary for the run metadata."""
        out: Dict[str, object] = {}
        for name, stats in self.all_stats().items():
            entry: Dict[str, object] = {
                "count": stats.count,
                "mean_ms": round(stats.mean_ms, 4),
                "median_ms": round(stats.median_ms, 4),
                "p95_ms": round(stats.p95_ms, 4),
                "max_ms": round(stats.max_ms, 4),
            }
            if dt:
                entry["real_time_factor_p95"] = round(stats.real_time_factor(dt), 4)
            out[name] = entry
        return out

    def reset(self) -> None:
        self._samples.clear()
        self._tick_start = None
        self._last_tick_s = 0.0
