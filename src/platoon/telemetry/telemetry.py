"""Per-tick telemetry schema and streaming writer.

The schema is declared **in full now**, covering every signal the KPIs in
Phase 6 require, even though Phase 0 only populates a subset. This is a
deliberate cost paid up front: a schema that grows each phase would mean logs
from Phase 1 cannot be loaded by the same analysis code as logs from Phase 5,
and every plotting script would need version branches. Unpopulated fields are
simply empty.

Writing is *streaming and buffered*: rows are appended to an open CSV handle
and flushed every ``flush_every`` rows. A run that crashes at tick 4000 still
yields ~4000 usable rows, which matters because the interesting failures are
exactly the ones that crash.
"""

from __future__ import annotations

import csv
import dataclasses
import json
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Union

from platoon.core.enums import BehaviorMode, CommQuality, PlatoonRole
from platoon.core.exceptions import TelemetryError
from platoon.telemetry.console import get_logger

__all__ = ["TelemetryRecord", "DataLogger", "EventLogger", "TELEMETRY_FIELDS"]

_log = get_logger(__name__)


@dataclass(slots=True)
class TelemetryRecord:
    """One row of telemetry: one vehicle, one tick.

    Records are per *vehicle*, not per tick, so a 4-truck platoon writes 4
    rows per tick. This long format is what the string-stability analysis
    needs -- comparing the same signal across platoon indices is a groupby,
    not a column-name parse.
    """

    # -- identity and time (always populated) ------------------------------- #
    tick: int
    sim_time: float
    vehicle_id: int
    platoon_index: int                      # 0 = leader
    role: str = str(PlatoonRole.FOLLOWER)
    frame: int = 0
    dt: float = 0.0

    # -- ego state (Phase 1) ------------------------------------------------ #
    x: Optional[float] = None
    y: Optional[float] = None
    z: Optional[float] = None
    heading: Optional[float] = None
    speed: Optional[float] = None           # m/s
    accel: Optional[float] = None           # m/s^2, longitudinal
    jerk: Optional[float] = None            # m/s^3, raw one-tick difference
    #: Jerk of the comfort-band-limited acceleration, m/s^3. See
    #: ``_BaseAgent._update_jerk`` for why both are reported.
    jerk_comfort: Optional[float] = None
    yaw_rate: Optional[float] = None

    # -- spacing and relative state (Phase 1-2) ----------------------------- #
    predecessor_id: Optional[int] = None
    gap: Optional[float] = None             # bumper-to-bumper, m
    target_gap: Optional[float] = None
    gap_error: Optional[float] = None       # gap - target_gap
    range_rate: Optional[float] = None
    predecessor_speed: Optional[float] = None
    predecessor_accel: Optional[float] = None
    time_headway: Optional[float] = None
    ttc: Optional[float] = None
    lateral_offset: Optional[float] = None
    cross_track_error: Optional[float] = None
    #: Whether the lateral controller had a usable path this tick. A leader
    #: that leaves the road with path_available=0 has a failing lane query; one
    #: that leaves it with path_available=1 is being steered off deliberately,
    #: which are entirely different faults. Not logging this made a live
    #: diagnosis impossible.
    path_available: Optional[bool] = None
    lookahead_distance: Optional[float] = None

    # -- ground truth, for estimator error analysis (Phase 2-3) ------------- #
    gap_truth: Optional[float] = None
    speed_truth: Optional[float] = None
    gap_estimate_error: Optional[float] = None
    range_rate_truth: Optional[float] = None
    range_rate_estimate_error: Optional[float] = None
    #: Association diagnostics: how the scan was reduced to one target.
    radar_detections: Optional[int] = None
    radar_after_clutter: Optional[int] = None
    radar_after_gating: Optional[int] = None
    radar_clusters: Optional[int] = None
    target_associated: Optional[bool] = None
    association_misses: Optional[int] = None
    raw_gap: Optional[float] = None
    gap_std: Optional[float] = None

    # -- control (Phase 1, 4) ----------------------------------------------- #
    desired_accel: Optional[float] = None
    #: Feedforward contribution to the acceleration command, m/s^2, and the
    #: effective gain applied (ramped, so it differs from the configured kff
    #: during a link transition).
    #: Safety-critical deceleration demand; exempt from the jerk limiter and
    #: excluded from the comfort statistic.
    urgent: Optional[bool] = None
    feedforward_accel: Optional[float] = None
    feedforward_gain: Optional[float] = None
    throttle: Optional[float] = None
    brake: Optional[float] = None
    steer: Optional[float] = None
    safety_override: Optional[bool] = None

    # -- decision (Phase 5) ------------------------------------------------- #
    mode: Optional[str] = None
    emergency: Optional[bool] = None
    decision_reason: Optional[str] = None
    #: Cumulative FSM state changes, so mode churn is measurable.
    mode_transitions: Optional[int] = None
    #: Transitions out of a state that barely held -- the churn signal, as
    #: distinct from legitimate progression through a manoeuvre.
    rapid_transitions: Optional[int] = None

    # -- communication (Phase 3) -------------------------------------------- #
    v2v_quality: Optional[str] = None
    v2v_age: Optional[float] = None
    v2v_latency: Optional[float] = None
    v2v_received: Optional[int] = None
    v2v_dropped: Optional[int] = None
    source_mask: Optional[int] = None
    staleness: Optional[float] = None
    #: Whether the fused estimate actually used a V2V message this tick.
    v2v_used: Optional[bool] = None
    #: Interval the message was extrapolated over, seconds.
    v2v_extrapolation_s: Optional[float] = None
    #: Radar gap minus V2V-derived gap; large values flag mis-association.
    cross_check_residual: Optional[float] = None
    #: Headway the planner is currently commanding, seconds. Differs from the
    #: configured value during a DEGRADED transition.
    commanded_headway: Optional[float] = None
    degraded: Optional[bool] = None

    # -- diagnostics -------------------------------------------------------- #
    collision: Optional[bool] = None
    compute_ms: Optional[float] = None

    def to_row(self) -> Dict[str, Any]:
        """Flatten to a CSV-safe mapping."""
        row: Dict[str, Any] = {}
        for f in fields(self):
            value = getattr(self, f.name)
            if isinstance(value, bool):
                row[f.name] = int(value)
            elif isinstance(value, (BehaviorMode, CommQuality, PlatoonRole)):
                row[f.name] = str(value)
            elif isinstance(value, float):
                # Bound the CSV width without losing meaningful precision:
                # 1e-6 m is far below any sensor resolution in the system.
                row[f.name] = round(value, 6)
            else:
                row[f.name] = value
        return row


#: Canonical column order. Frozen so that logs from any phase concatenate.
TELEMETRY_FIELDS: tuple[str, ...] = tuple(f.name for f in fields(TelemetryRecord))


class DataLogger:
    """Buffered, streaming telemetry writer.

    Usage::

        with DataLogger(path, flush_every=100) as logger:
            logger.write(record)
    """

    def __init__(
        self,
        csv_path: Optional[Union[str, Path]] = None,
        parquet_path: Optional[Union[str, Path]] = None,
        flush_every: int = 100,
        log_every_n_ticks: int = 1,
    ) -> None:
        if flush_every < 1:
            raise ValueError("flush_every must be at least 1")
        if log_every_n_ticks < 1:
            raise ValueError("log_every_n_ticks must be at least 1")
        if csv_path is None and parquet_path is None:
            raise TelemetryError("at least one output path must be provided")

        self._csv_path = Path(csv_path) if csv_path else None
        self._parquet_path = Path(parquet_path) if parquet_path else None
        self._flush_every = flush_every
        self._log_every_n_ticks = log_every_n_ticks

        self._buffer: List[Dict[str, Any]] = []
        #: Retained only when a parquet output is requested, since parquet
        #: cannot be written incrementally without pyarrow's writer API.
        self._all_rows: List[Dict[str, Any]] = []
        self._handle = None
        self._writer: Optional[csv.DictWriter] = None
        self._row_count = 0
        self._closed = False

        if self._csv_path is not None:
            self._open_csv()

    # -- lifecycle ---------------------------------------------------------- #
    def _open_csv(self) -> None:
        assert self._csv_path is not None
        try:
            self._csv_path.parent.mkdir(parents=True, exist_ok=True)
            self._handle = self._csv_path.open("w", newline="", encoding="utf-8")
        except OSError as exc:
            raise TelemetryError(f"could not open telemetry file: {exc}") from exc
        self._writer = csv.DictWriter(
            self._handle, fieldnames=list(TELEMETRY_FIELDS), extrasaction="raise"
        )
        self._writer.writeheader()
        self._handle.flush()

    def __enter__(self) -> "DataLogger":
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    # -- writing ------------------------------------------------------------ #
    def write(self, record: TelemetryRecord) -> None:
        """Append one record, honouring the decimation setting."""
        if self._closed:
            raise TelemetryError("cannot write to a closed DataLogger")
        if self._log_every_n_ticks > 1 and record.tick % self._log_every_n_ticks:
            return
        row = record.to_row()
        self._buffer.append(row)
        if self._parquet_path is not None:
            self._all_rows.append(row)
        self._row_count += 1
        if len(self._buffer) >= self._flush_every:
            self.flush()

    def write_many(self, records: Iterable[TelemetryRecord]) -> None:
        for record in records:
            self.write(record)

    def flush(self) -> None:
        """Write buffered rows to disk."""
        if not self._buffer or self._writer is None or self._handle is None:
            self._buffer.clear()
            return
        try:
            self._writer.writerows(self._buffer)
            self._handle.flush()
        except (OSError, ValueError) as exc:
            raise TelemetryError(f"could not write telemetry rows: {exc}") from exc
        self._buffer.clear()

    def close(self) -> None:
        """Flush, write parquet if requested, and release the file handle."""
        if self._closed:
            return
        self.flush()
        if self._handle is not None:
            self._handle.close()
            self._handle = None
        if self._parquet_path is not None:
            self._write_parquet()
        self._closed = True

    def _write_parquet(self) -> None:
        """Write the parquet copy, degrading to a warning if unavailable.

        Parquet is an optimisation for large sweeps, never the sole record --
        the CSV is always written first, so a missing engine costs disk space
        and nothing else.
        """
        if not self._all_rows:
            return
        try:
            import pandas as pd
        except ImportError:
            _log.warning("pandas unavailable; skipping parquet output")
            return
        try:
            frame = pd.DataFrame(self._all_rows, columns=list(TELEMETRY_FIELDS))
            assert self._parquet_path is not None
            self._parquet_path.parent.mkdir(parents=True, exist_ok=True)
            frame.to_parquet(self._parquet_path, index=False)
        except Exception as exc:  # pragma: no cover - engine dependent
            _log.warning("parquet output failed (%s); CSV remains authoritative", exc)

    # -- introspection ------------------------------------------------------ #
    @property
    def row_count(self) -> int:
        return self._row_count

    @property
    def closed(self) -> bool:
        return self._closed


class EventLogger:
    """Append-only JSONL log of discrete events.

    Separate from telemetry because events are sparse and heterogeneous:
    scenario triggers, mode transitions, V2V dropouts, safety interventions,
    collisions. In the Phase 6 analysis they become the annotations overlaid
    on the time-series plots, and the ground truth for "did the emergency
    brake fire, and when".

    JSONL rather than JSON: each line is independently valid, so an
    interrupted run still produces a parseable file.
    """

    def __init__(self, path: Union[str, Path], flush_immediately: bool = True) -> None:
        self._path = Path(path)
        self._flush_immediately = flush_immediately
        self._count = 0
        self._closed = False
        try:
            self._path.parent.mkdir(parents=True, exist_ok=True)
            self._handle = self._path.open("w", encoding="utf-8")
        except OSError as exc:
            raise TelemetryError(f"could not open event log: {exc}") from exc

    def log(
        self,
        event_type: str,
        sim_time: float,
        tick: int = 0,
        vehicle_id: Optional[int] = None,
        **payload: Any,
    ) -> None:
        """Record one event."""
        if self._closed:
            raise TelemetryError("cannot write to a closed EventLogger")
        entry: Dict[str, Any] = {
            "event": event_type,
            "sim_time": round(sim_time, 6),
            "tick": tick,
        }
        if vehicle_id is not None:
            entry["vehicle_id"] = vehicle_id
        entry.update(payload)
        try:
            self._handle.write(json.dumps(entry, default=str) + "\n")
            if self._flush_immediately:
                self._handle.flush()
        except OSError as exc:
            raise TelemetryError(f"could not write event: {exc}") from exc
        self._count += 1

    def __enter__(self) -> "EventLogger":
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    def close(self) -> None:
        if self._closed:
            return
        try:
            self._handle.flush()
            self._handle.close()
        finally:
            self._closed = True

    @property
    def count(self) -> int:
        return self._count

    @property
    def closed(self) -> bool:
        return self._closed
