"""Platoon-level coordination."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence

from platoon.analysis.kpi import evaluate_original_criteria
from platoon.agents.platoon_agents import FollowerAgent, LeaderAgent
from platoon.config.schema import RootConfig
from platoon.core.exceptions import RunAbortedError
from platoon.core.types import SimSnapshot
from platoon.telemetry.console import get_logger
from platoon.telemetry.telemetry import TelemetryRecord
from platoon.vehicles.vehicle import Vehicle

__all__ = ["PlatoonPipeline", "PlatoonSummary"]

_log = get_logger(__name__)


def _variance(values: List[float]) -> float:
    """Population variance; 0.0 for fewer than two samples."""
    if len(values) < 2:
        return 0.0
    mean = sum(values) / len(values)
    return sum((v - mean) ** 2 for v in values) / len(values)


def _percentile(values: List[float], fraction: float) -> float:
    """Nearest-rank percentile; 0.0 for an empty sample."""
    if not values:
        return 0.0
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, math.ceil(fraction * len(ordered)) - 1))
    return ordered[index]


@dataclass
class PlatoonSummary:
    """Running KPI accumulators, finalized into the run metadata.

    Kept as streaming statistics rather than by retaining every sample: a
    5-truck, 300 s run is 30 000 samples per signal, and the batch runner in
    Evaluation executes hundreds of runs. The authoritative KPI computation is
    still done offline from the telemetry CSV -- these exist so a run reports
    its own headline numbers without a separate analysis pass.
    """

    ticks: int = 0
    window_start_s: float = 0.0
    window_ticks: int = 0
    gap_error_sum: Dict[int, float] = field(default_factory=dict)
    gap_error_abs_sum: Dict[int, float] = field(default_factory=dict)
    gap_error_peak: Dict[int, float] = field(default_factory=dict)
    gap_error_count: Dict[int, int] = field(default_factory=dict)
    min_gap: Dict[int, float] = field(default_factory=dict)
    min_ttc: Dict[int, float] = field(default_factory=dict)
    peak_accel: Dict[int, float] = field(default_factory=dict)
    peak_decel: Dict[int, float] = field(default_factory=dict)
    peak_jerk: Dict[int, float] = field(default_factory=dict)
    peak_jerk_comfort: Dict[int, float] = field(default_factory=dict)
    safety_interventions: int = 0
    #: Ticks on which a follower had no tracked target at all.
    no_target_ticks: Dict[int, int] = field(default_factory=dict)
    #: Ticks spent in the emergency state, excluded from the comfort KPI.
    emergency_ticks: Dict[int, int] = field(default_factory=dict)
    _emergency_filter_cooldown: Dict[int, int] = field(default_factory=dict)
    jerk_samples: Dict[int, List[float]] = field(default_factory=dict)
    #: Ticks below the comfort speed floor, measured but not judged.
    low_speed_ticks: Dict[int, int] = field(default_factory=dict)
    peak_low_speed_jerk: Dict[int, float] = field(default_factory=dict)
    comfort_min_speed: float = 0.0
    #: Optional scripted emergency interval. A follower is already responding
    #: to the leader's emergency before its own local urgent flag necessarily
    #: trips, so the whole known maneuver belongs outside the comfort sample.
    scripted_emergency_start_s: Optional[float] = None
    scripted_emergency_end_s: Optional[float] = None

    # required metrics: stability, energy proxy, computation
    #: Squared gap error, for RMSE. Reported alongside the mean absolute error
    #: because RMSE weights large excursions more heavily and the two together
    #: distinguish a consistently poor tracker from an occasionally poor one.
    gap_error_sq_sum: Dict[int, float] = field(default_factory=dict)
    #: Ticks inside the +/-10 m stability band, and the total judged, so the
    #: percentage is computed over the same window as the other KPIs.
    within_band_ticks: Dict[int, int] = field(default_factory=dict)
    stability_band_m: float = 10.0
    #: Consecutive-tick duration of each safety intervention, seconds. A count
    #: alone cannot distinguish one sustained intervention from many brief ones.
    intervention_durations: List[float] = field(default_factory=list)
    _intervention_run: Dict[int, int] = field(default_factory=dict)
    #: Energy proxy accumulators. CARLA has no validated fuel model, so these
    #: are control-effort surrogates: positive tractive effort integrated over
    #: time, throttle activity, and the variance of speed and acceleration.
    #: They support a relative comparison between configurations, not an
    #: absolute consumption figure.
    tractive_effort_sum: Dict[int, float] = field(default_factory=dict)
    throttle_sum: Dict[int, float] = field(default_factory=dict)
    throttle_count: Dict[int, int] = field(default_factory=dict)
    speed_samples: Dict[int, List[float]] = field(default_factory=dict)
    accel_samples: Dict[int, List[float]] = field(default_factory=dict)
    #: Per-tick controller computation time, seconds.
    compute_times: List[float] = field(default_factory=list)
    dt_nominal: float = 0.05
    #: Vehicles whose collision sensor has fired, by platoon index. A physical
    #: impact invalidates every KPI after it -- the acceleration impulse alone
    #: dominates the jerk statistics -- so it is recorded as an outcome in its
    #: own right rather than left to be inferred from a negative minimum gap.
    collided: Dict[int, bool] = field(default_factory=dict)
    follower_indices: List[int] = field(default_factory=list)

    def observe(self, record: TelemetryRecord) -> None:
        index = record.platoon_index
        gap_error = record.gap_error
        # A non-finite gap error denotes a lost target. It is a state rather
        # than a gap measurement, but the rest of the telemetry remains valid.
        if gap_error is not None and not math.isfinite(gap_error):
            self.no_target_ticks[index] = self.no_target_ticks.get(index, 0) + 1
        elif gap_error is not None:
            self.gap_error_sq_sum[index] = (
                    self.gap_error_sq_sum.get(index, 0.0) + gap_error ** 2
            )
            self.within_band_ticks[index] = self.within_band_ticks.get(index, 0) + (
                1 if abs(gap_error) <= self.stability_band_m else 0
            )
            self.gap_error_sum[index] = self.gap_error_sum.get(index, 0.0) + gap_error
            self.gap_error_abs_sum[index] = (
                    self.gap_error_abs_sum.get(index, 0.0) + abs(gap_error)
            )
            self.gap_error_peak[index] = max(
                self.gap_error_peak.get(index, 0.0), abs(gap_error)
            )
            self.gap_error_count[index] = self.gap_error_count.get(index, 0) + 1

        # Safety-intervention durations: count consecutive overridden ticks and
        # close the run when the override clears.
        if record.safety_override:
            self._intervention_run[index] = self._intervention_run.get(index, 0) + 1
        elif self._intervention_run.get(index, 0):
            self.intervention_durations.append(
                self._intervention_run[index] * self.dt_nominal
            )
            self._intervention_run[index] = 0

        if record.throttle is not None:
            self.throttle_sum[index] = self.throttle_sum.get(index, 0.0) + record.throttle
            self.throttle_count[index] = self.throttle_count.get(index, 0) + 1
        if record.speed is not None:
            self.speed_samples.setdefault(index, []).append(record.speed)
            # Positive tractive effort proxy: only accelerating work counts,
            # since braking dissipates rather than consumes.
            if record.accel is not None and record.accel > 0.0:
                self.tractive_effort_sum[index] = (
                        self.tractive_effort_sum.get(index, 0.0)
                        + record.accel * record.speed * self.dt_nominal
                )
        if record.accel is not None and abs(record.accel) < 15.0:
            self.accel_samples.setdefault(index, []).append(record.accel)

        if record.gap is not None and math.isfinite(record.gap):
            self.min_gap[index] = min(self.min_gap.get(index, float("inf")), record.gap)
        if record.ttc is not None and math.isfinite(record.ttc):
            self.min_ttc[index] = min(self.min_ttc.get(index, float("inf")), record.ttc)
        if record.accel is not None:
            # Acceleration and deceleration answer to different limits
            # (comfort versus braking authority), so they are tracked apart.
            # A valid trace that happens to contain only one sign still has a
            # well-defined peak of zero in the other direction.  ``None`` is
            # reserved for a trace with no acceleration samples at all.
            self.peak_accel.setdefault(index, 0.0)
            self.peak_decel.setdefault(index, 0.0)
            if record.accel >= 0.0:
                self.peak_accel[index] = max(self.peak_accel.get(index, 0.0), record.accel)
            else:
                self.peak_decel[index] = max(
                    self.peak_decel.get(index, 0.0), -record.accel
                )
        if record.jerk is not None:
            self.peak_jerk[index] = max(self.peak_jerk.get(index, 0.0), abs(record.jerk))
        # Comfort is not evaluated during an emergency stop.
        scripted_emergency = bool(
            self.scripted_emergency_start_s is not None
            and self.scripted_emergency_end_s is not None
            and self.scripted_emergency_start_s
            <= record.sim_time
            <= self.scripted_emergency_end_s
        )
        emergency_now = bool(
            record.emergency or record.safety_override or record.urgent
            or scripted_emergency
        )
        if emergency_now:
            # ``jerk_comfort`` is based on a 0.5 Hz first-order acceleration
            # filter.  Its output remains dominated by an emergency impulse
            # after the boolean override clears; one extra tick cannot remove
            # a state whose time constant is about 0.32 s.  Five time constants
            # (1.6 s) leave under 1% of that safety event in the comfort signal.
            self._emergency_filter_cooldown[index] = max(
                1, int(math.ceil(1.6 / max(self.dt_nominal, 1e-6)))
            )
        cooldown = self._emergency_filter_cooldown.get(index, 0)
        if emergency_now or cooldown > 0:
            self.emergency_ticks[index] = self.emergency_ticks.get(index, 0) + 1
            if not emergency_now:
                self._emergency_filter_cooldown[index] = cooldown - 1
        elif (
                record.jerk_comfort is not None
                and record.speed is not None
                and record.speed < self.comfort_min_speed
        ):
            # Below road speed the trace is dominated by stopping transients,
            # which the comfort KPI does not describe. Measured and reported,
            # not discarded.
            self.low_speed_ticks[index] = self.low_speed_ticks.get(index, 0) + 1
            self.peak_low_speed_jerk[index] = max(
                self.peak_low_speed_jerk.get(index, 0.0), abs(record.jerk_comfort)
            )
        elif record.jerk_comfort is not None:
            value = abs(record.jerk_comfort)
            self.peak_jerk_comfort[index] = max(
                self.peak_jerk_comfort.get(index, 0.0), value
            )
            self.jerk_samples.setdefault(index, []).append(value)

    def _intervention_durations(self) -> List[float]:
        """Return closed and currently active intervention durations."""
        return self.intervention_durations + [
            ticks * self.dt_nominal
            for ticks in self._intervention_run.values()
            if ticks
        ]

    def _follower_metrics(self, index: int) -> Dict[str, Any]:
        """Return unrounded metrics for one follower."""
        gap_count = self.gap_error_count.get(index, 0)
        throttle_count = self.throttle_count.get(index, 0)
        comfort_samples = self.jerk_samples.get(index, [])
        peak_accel = self.peak_accel.get(index)
        peak_decel = self.peak_decel.get(index)
        return {
            "valid_gap_samples": gap_count,
            "mean_gap_error_m": self.gap_error_sum[index] / gap_count if gap_count else None,
            "mean_abs_gap_error_m": (
                self.gap_error_abs_sum[index] / gap_count if gap_count else None
            ),
            "peak_abs_gap_error_m": self.gap_error_peak.get(index),
            "min_gap_m": self.min_gap.get(index),
            "min_ttc_s": self.min_ttc.get(index),
            "peak_accel_ms2": peak_accel,
            "peak_decel_ms2": peak_decel,
            "peak_abs_accel_ms2": (
                max(peak_accel or 0.0, peak_decel or 0.0)
                if peak_accel is not None or peak_decel is not None else None
            ),
            "peak_abs_jerk_ms3": self.peak_jerk.get(index),
            "peak_comfort_jerk_ms3": self.peak_jerk_comfort.get(index),
            "p99_comfort_jerk_ms3": (
                _percentile(comfort_samples, 0.99) if comfort_samples else None
            ),
            "comfort_jerk_samples": len(comfort_samples),
            "rmse_gap_error_m": (
                math.sqrt(self.gap_error_sq_sum[index] / gap_count) if gap_count else None
            ),
            "within_band_percent": (
                100.0 * self.within_band_ticks.get(index, 0) / gap_count
                if gap_count else None
            ),
            "tractive_effort_proxy_j_per_kg": self.tractive_effort_sum.get(index, 0.0),
            "mean_throttle": self.throttle_sum[index] / throttle_count if throttle_count else None,
            "speed_variance_m2s2": _variance(self.speed_samples.get(index, [])),
            "accel_variance_m2s4": _variance(self.accel_samples.get(index, [])),
        }

    def to_dict(self) -> Dict[str, Any]:
        """Return a serializable run summary with metrics for every follower."""
        durations = self._intervention_durations()
        result = {
            "ticks": self.ticks,
            "kpi_window_start_s": round(self.window_start_s, 3),
            "kpi_window_ticks": self.window_ticks,
            "safety_interventions": self.safety_interventions,
            "safety_override_ticks": self.safety_interventions,
            "collisions": sorted(i for i, hit in self.collided.items() if hit),
            "no_target_ticks": {str(k): v for k, v in sorted(self.no_target_ticks.items())},
            "low_speed_ticks": {str(k): v for k, v in sorted(self.low_speed_ticks.items())},
            "peak_low_speed_jerk_ms3": {
                str(k): round(v, 4) for k, v in sorted(self.peak_low_speed_jerk.items())
            },
            "emergency_ticks": {str(k): v for k, v in sorted(self.emergency_ticks.items())},
            "stability_band_m": self.stability_band_m,
            "intervention_count": len(durations),
            "intervention_total_s": round(sum(durations), 3),
            "intervention_max_s": round(
                max(durations, default=0.0), 3
            ),
            "compute_time_mean_ms": round(
                1000.0 * sum(self.compute_times) / len(self.compute_times), 4
            ) if self.compute_times else None,
            "compute_time_p95_ms": round(
                1000.0 * _percentile(self.compute_times, 0.95), 4
            ) if self.compute_times else None,
            "compute_time_p99_ms": round(
                1000.0 * _percentile(self.compute_times, 0.99), 4
            ) if self.compute_times else None,
            "compute_overruns": sum(
                1 for t in self.compute_times if t > self.dt_nominal
            ),
        }
        raw_followers = {
            str(index): self._follower_metrics(index)
            for index in sorted(set(self.follower_indices) | set(self.gap_error_count))
        }
        result["per_follower"] = {
            key: {
                metric: round(value, 4) if isinstance(value, float) else value
                for metric, value in metrics.items()
            }
            for key, metrics in raw_followers.items()
        }
        result["original_criteria"] = evaluate_original_criteria(
            {**result, "per_follower": raw_followers}
        )
        return result


class PlatoonPipeline:
    """Builds and advances the full set of per-vehicle agents."""

    def __init__(
            self,
            vehicles: Sequence[Vehicle],
            config: RootConfig,
            carla_map: Any,
            profile_start_time: float = 0.0,
            sensor_suites: Optional[Dict[int, Any]] = None,
            channel: Optional[Any] = None,
            cutin: Optional[Any] = None,
            traffic_manager: Optional[Any] = None,
    ) -> None:
        if len(vehicles) < 2:
            raise ValueError("a platoon needs at least two vehicles")
        sensor_suites = sensor_suites or {}

        self._config = config
        # KPIs are accumulated only after the spawn transient has decayed.
        self._kpi_start = profile_start_time + config.experiment.kpi_settle_s
        self._leader = LeaderAgent(
            vehicles[0], config, carla_map,
            profile_start_time=profile_start_time,
            channel=channel,
            sensors=sensor_suites.get(vehicles[0].id),
        )
        self._sensor_suites = sensor_suites
        self._channel = channel
        self._cutin = cutin
        self._topology: Dict[int, list] = {}
        self._followers: List[FollowerAgent] = [
            FollowerAgent(
                vehicles[i], vehicles[i - 1], config, carla_map,
                sensors=sensor_suites.get(vehicles[i].id),
                channel=channel,
            )
            for i in range(1, len(vehicles))
        ]
        self._summary = self._new_summary()

        if channel is not None:
            from platoon.comms.transmitter import build_topology

            self._topology = build_topology(
                [v.id for v in vehicles], config.v2v.topology
            )

        #: Watchdog: how long the leader has been stationary while commanded to
        #: cruise. A crashed leader invalidates everything downstream.
        self._leader_stalled_since: Optional[float] = None
        self._leader_fast_since: Optional[float] = None
        self._speed_mismatch_warned = False
        self._leader_slow_since: Optional[float] = None
        self._speed_shortfall_warned = False
        self._leader_reached_target = False

        _log.info(
            "pipeline built: leader profile=%s, %d followers, spacing=%s, "
            "controller=%s, governor=%s, KPI window opens at t=%.1f s",
            config.leader.profile, len(self._followers),
            self._followers[0].spacing, config.control.longitudinal.controller,
            config.control.safety_monitor, self._kpi_start,
        )

    def tick(self, snapshot: SimSnapshot) -> List[TelemetryRecord]:
        """Advance every agent one step and time the Python pipeline work."""
        started = time.perf_counter()
        records = self._tick(snapshot)
        # Excludes the simulator's world step, but includes polling, messaging,
        # agent updates, telemetry assembly and summary accumulation.
        # A synchronous simulation does not run in real time, so this is a
        # feasibility indicator, not a demonstration of real-time execution.
        self._summary.compute_times.append(time.perf_counter() - started)
        return records

    def _tick(self, snapshot: SimSnapshot) -> List[TelemetryRecord]:
        """Advance every agent and return this tick's telemetry rows."""
        # Poll sensor suites against the current simulation frame before agents update.
        for suite in self._sensor_suites.values():
            suite.poll(snapshot.frame)

        # Transmission happens for the whole platoon before any agent acts, so
        # a message sent this tick can only ever be delivered on a later one.
        # Interleaving send and receive per agent would let a message skip the
        # channel's latency entirely for vehicles later in the update order.
        if self._channel is not None:
            for agent in [self._leader] + self._followers:
                agent.transmit(
                    snapshot.sim_time, self._topology.get(agent.vehicle.id, [])
                )

        # Update the cut-in before the platoon applies its controls for this tick.
        if self._cutin is not None:
            self._cutin.tick(snapshot.sim_time)

        self._check_leader_alive(snapshot.sim_time)
        self._check_leader_speed(snapshot.sim_time)
        self._check_leader_tracks_its_profile(snapshot.sim_time)
        records = [self._leader.tick(snapshot)]
        # Front to back so follower updates can use predecessor state published this tick.
        for follower in self._followers:
            records.append(follower.tick(snapshot))

        self._summary.ticks += 1
        # Safety events include the settling period.
        for record in records:
            if record.safety_override:
                self._summary.safety_interventions += 1
            if record.collision:
                self._summary.collided[record.platoon_index] = True
        if snapshot.sim_time >= self._kpi_start:
            self._summary.window_ticks += 1
            for record in records:
                self._summary.observe(record)
        return records

    # accessors
    @property
    def leader(self) -> LeaderAgent:
        return self._leader

    @property
    def followers(self) -> List[FollowerAgent]:
        return list(self._followers)

    @property
    def summary(self) -> PlatoonSummary:
        return self._summary

    #: Commanded speed above which the leader is expected to be moving, m/s.
    _ALIVE_SPEED = 1.0
    #: Seconds of a stationary leader tolerated before the run is abandoned.
    _STALL_TIMEOUT_S = 4.0

    def _check_leader_speed(self, now: float) -> None:
        """Warn if the leader is outrunning the followers' speed cap.

        A leader faster than the followers' governor makes the platoon
        impossible by construction: the gap grows without bound however good
        the controller is. That is indistinguishable from a control failure in
        the KPIs, so it must be named explicitly.
        """
        if self._speed_mismatch_warned or now < self._kpi_start:
            return
        cap = self._config.platoon.follower_speed_limit_ms
        speed = self._leader.vehicle.speed
        if speed <= cap - 0.5:
            self._leader_fast_since = None
            return
        if self._leader_fast_since is None:
            self._leader_fast_since = now
        elif now - self._leader_fast_since > 5.0:
            self._speed_mismatch_warned = True
            _log.warning(
                "leader speed remained within 0.5 m/s of or above the followers' "
                "%.1f m/s cap for over 5 s (current %.1f m/s). Check that the "
                "leader's desired speed is being applied.",
                cap, speed,
            )

    #: Speed shortfall tolerated before the leader is reported as not tracking
    #: its commanded profile, m/s. Wide enough to ignore the normal tracking
    #: ripple of a 4600 kg vehicle, narrow enough to catch a leader held below
    #: its setpoint by something outside the controller.
    _SPEED_SHORTFALL_MS = 2.0
    #: Seconds the shortfall must persist. Longer than any step or brake
    #: transient the profiles command, so a legitimate maneuver cannot trip it.
    _SPEED_SHORTFALL_S = 6.0

    def _check_leader_tracks_its_profile(self, now: float) -> None:
        """Warn if the leader is persistently SLOWER than it was told to be."""
        if self._speed_shortfall_warned:
            return
        target = self._leader.profile.target_speed(now)
        if target is None or target < self._ALIVE_SPEED:
            self._leader_slow_since = None
            return
        speed = self._leader.vehicle.speed
        if speed >= target - self._SPEED_SHORTFALL_MS:
            self._leader_reached_target = True
            self._leader_slow_since = None
            return
        # Armed EITHER by the leader having reached its target once, or by the
        # KPI window opening. The two arm different faults and both are real.
        #
        # Reached-then-fell-back catches a leader dragged off its profile at
        # any point, including before the window. That is what the KPI-window
        # gate alone missed: the leader was pulled from 22 m/s to 10 m/s within
        # 2 s of the start and had recovered by the time the window opened, so
        # a run whose followers crashed into it reported nothing at all.
        #
        # The window arms the other case -- a leader that never gets up to
        # speed, from a mis-calibrated actuator model. Arming on that alone
        # would be wrong before the window, where a 4600 kg truck starting from
        # rest is legitimately below cruise; arming on it after the window is
        # exactly right, since finishing the spin-up is what the window is for.
        if not (self._leader_reached_target or now >= self._kpi_start):
            return
        if self._leader_slow_since is None:
            self._leader_slow_since = now
        elif now - self._leader_slow_since > self._SPEED_SHORTFALL_S:
            self._speed_shortfall_warned = True
            _log.warning(
                "the leader has been travelling at %.1f m/s for over %.0f s "
                "against a commanded %.1f m/s -- a %.1f m/s shortfall. Whatever "
                "the cause, the followers are regulating against a leader that "
                "is not executing the scenario's input, so the spacing KPIs "
                "below describe that and not the controller. Check the "
                "control.mapper calibration first (it reports separately when "
                "full throttle cannot meet demand), then whether the road "
                "carries platoon.target_cruise_kmh.",
                speed, self._SPEED_SHORTFALL_S, target, target - speed,
            )

    def _check_leader_alive(self, now: float) -> None:
        """Abort if the leader has stopped while it should be cruising.

        A crashed leader does not stop the simulation by itself, so a run can
        continue for a full duration logging a stationary vehicle -- and the
        impact impulses then dominate every KPI. This turns that into an early,
        explicit failure.
        """
        target = self._leader.profile.target_speed(now)
        if target is None or target < self._ALIVE_SPEED * 5:
            self._leader_stalled_since = None
            return
        # Ignore the launch transient: the leader is legitimately stationary
        # before it has accelerated.
        if now < self._kpi_start:
            return
        if self._leader.vehicle.speed >= self._ALIVE_SPEED:
            self._leader_stalled_since = None
            return
        if self._leader_stalled_since is None:
            self._leader_stalled_since = now
            return
        if now - self._leader_stalled_since >= self._STALL_TIMEOUT_S:
            raise RunAbortedError(
                f"Leader speed stayed below {self._ALIVE_SPEED:.0f} m/s for "
                f"{now - self._leader_stalled_since:.1f} s while the target was "
                f"{target:.1f} m/s."
            )

    @property
    def channel(self):
        return self._channel

    @property
    def cutin(self):
        return self._cutin

    @property
    def kpi_start_time(self) -> float:
        """Simulation time at which KPI accumulation begins."""
        return self._kpi_start

    def paths_ready(self) -> bool:
        """Whether every follower has enough predecessor trail to steer from."""
        return all(follower.path.ready for follower in self._followers)

    def reset(self) -> None:
        self._leader.reset()
        for follower in self._followers:
            follower.reset()
        self._summary = self._new_summary()
        self._leader_stalled_since = None
        self._leader_fast_since = None
        self._speed_mismatch_warned = False
        self._leader_slow_since = None
        self._speed_shortfall_warned = False
        self._leader_reached_target = False

    def _new_summary(self) -> PlatoonSummary:
        """Create a per-run summary using this pipeline's experiment settings."""
        summary = PlatoonSummary(
            window_start_s=self._kpi_start,
            comfort_min_speed=self._config.experiment.comfort_min_speed_ms,
            dt_nominal=self._config.simulation.fixed_delta_seconds,
            stability_band_m=self._config.experiment.stability_band_m,
            follower_indices=[index + 1 for index in range(len(self._followers))],
        )
        if self._config.leader.profile == "brake":
            summary.scripted_emergency_start_s = (
                    self._kpi_start - self._config.experiment.kpi_settle_s
                    + self._config.leader.event_time_s
            )
            summary.scripted_emergency_end_s = (
                    summary.scripted_emergency_start_s + self._config.leader.brake_duration_s
            )
        return summary
