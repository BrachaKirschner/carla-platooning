"""Platoon-level coordination.

Owns one agent per vehicle and advances them in a fixed order each tick:
**leader first, then followers front to back.**

The order matters. A follower's trail is extended from its predecessor's
current pose, so updating front to back means each follower reacts to the
freshest available line rather than to a one-tick-stale one. Reversing the
order would insert an artificial delay that grows with platoon position -- and
would then show up in the string-stability results as if it were a property of
the control law.

This class is also where per-tick KPI state is maintained, so that the run
script stays a thin loop and the same pipeline can be driven by the Phase 6
batch runner without duplication.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence

from platoon.agents.platoon_agents import FollowerAgent, LeaderAgent
from platoon.config.schema import RootConfig
from platoon.core.exceptions import RunAbortedError
from platoon.core.types import SimSnapshot
from platoon.telemetry.console import get_logger
from platoon.telemetry.telemetry import TelemetryRecord
from platoon.vehicles.vehicle import Vehicle

__all__ = ["PlatoonPipeline", "PlatoonSummary"]

_log = get_logger(__name__)


def _variance(values: list) -> float:
    """Population variance; 0.0 for fewer than two samples."""
    if len(values) < 2:
        return 0.0
    mean = sum(values) / len(values)
    return sum((v - mean) ** 2 for v in values) / len(values)


def _percentile(values: list, fraction: float) -> float:
    """Nearest-rank percentile; 0.0 for an empty sample."""
    if not values:
        return 0.0
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, int(round(fraction * len(ordered))) - 1))
    return ordered[index]


@dataclass
class PlatoonSummary:
    """Running KPI accumulators, finalised into the run metadata.

    Kept as streaming statistics rather than by retaining every sample: a
    5-truck, 300 s run is 30 000 samples per signal, and the batch runner in
    Phase 6 executes hundreds of runs. The authoritative KPI computation is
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
    _previous_emergency: Dict[int, bool] = field(default_factory=dict)
    jerk_samples: Dict[int, list] = field(default_factory=dict)
    #: Ticks below the comfort speed floor, measured but not judged.
    low_speed_ticks: Dict[int, int] = field(default_factory=dict)
    peak_low_speed_jerk: Dict[int, float] = field(default_factory=dict)
    comfort_min_speed: float = 0.0

    # -- required metrics: stability, energy proxy, computation ------------- #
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
    speed_samples: Dict[int, list] = field(default_factory=dict)
    accel_samples: Dict[int, list] = field(default_factory=dict)
    #: Per-tick controller computation time, seconds.
    compute_times: List[float] = field(default_factory=list)
    dt_nominal: float = 0.05
    #: Vehicles whose collision sensor has fired, by platoon index. A physical
    #: impact invalidates every KPI after it -- the acceleration impulse alone
    #: dominates the jerk statistics -- so it is recorded as an outcome in its
    #: own right rather than left to be inferred from a negative minimum gap.
    collided: Dict[int, bool] = field(default_factory=dict)

    def observe(self, record: TelemetryRecord) -> None:
        index = record.platoon_index
        # A follower with no tracked target reports an infinite gap, and hence
        # an infinite gap error. That is a meaningful STATE, not a measurement,
        # and letting it into a mean or a peak makes the whole KPI inf --
        # which is how a dropout silently destroyed the reported statistics.
        # The ticks are counted separately instead.
        if record.gap_error is not None and not math.isfinite(record.gap_error):
            self.no_target_ticks[index] = self.no_target_ticks.get(index, 0) + 1
            return
        # --- required metrics ------------------------------------------- #
        if record.gap_error is not None and math.isfinite(record.gap_error):
            self.gap_error_sq_sum[index] = (
                self.gap_error_sq_sum.get(index, 0.0) + record.gap_error ** 2
            )
            self.within_band_ticks[index] = self.within_band_ticks.get(index, 0) + (
                1 if abs(record.gap_error) <= self.stability_band_m else 0
            )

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

        if record.gap_error is not None:
            self.gap_error_sum[index] = self.gap_error_sum.get(index, 0.0) + record.gap_error
            self.gap_error_abs_sum[index] = (
                self.gap_error_abs_sum.get(index, 0.0) + abs(record.gap_error)
            )
            self.gap_error_peak[index] = max(
                self.gap_error_peak.get(index, 0.0), abs(record.gap_error)
            )
            self.gap_error_count[index] = self.gap_error_count.get(index, 0) + 1
        if record.gap is not None:
            self.min_gap[index] = min(self.min_gap.get(index, float("inf")), record.gap)
        if record.ttc is not None:
            self.min_ttc[index] = min(self.min_ttc.get(index, float("inf")), record.ttc)
        if record.accel is not None:
            # Acceleration and deceleration answer to different limits
            # (comfort versus braking authority), so they are tracked apart.
            if record.accel >= 0.0:
                self.peak_accel[index] = max(self.peak_accel.get(index, 0.0), record.accel)
            else:
                self.peak_decel[index] = max(
                    self.peak_decel.get(index, 0.0), -record.accel
                )
        if record.jerk is not None:
            self.peak_jerk[index] = max(self.peak_jerk.get(index, 0.0), abs(record.jerk))
        # Comfort is not evaluated during an emergency stop. Phase 1 already
        # exempted emergency braking from the jerk LIMITER on the grounds that
        # a comfort limit must never delay a safety response; measuring the
        # resulting jerk against that same limit would penalise the system for
        # obeying its own safety design. Emergency ticks are counted and
        # reported separately so the exemption is visible, not silent.
        # Jerk at tick N is the acceleration change between N-1 and N, so a
        # tick immediately FOLLOWING an override is caused by that override
        # even though it is not itself flagged. Excluding only the flagged
        # ticks charged the governor's action to the controller: measured, the
        # first unflagged tick after a release carried 77.8 m/s^3.
        emergency_now = bool(
            record.emergency or record.safety_override or record.urgent
        )
        was_emergency = self._previous_emergency.get(index, False)
        self._previous_emergency[index] = emergency_now
        if emergency_now or was_emergency:
            self.emergency_ticks[index] = self.emergency_ticks.get(index, 0) + 1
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
            # Retained for the percentile. Bounded so a long run cannot grow
            # memory without limit; reservoir-free because the tail is what
            # matters and the head is cheap to keep.
            samples = self.jerk_samples.setdefault(index, [])
            if len(samples) < 200_000:
                samples.append(value)

    def to_dict(self) -> Dict[str, Any]:
        """Serialisable summary keyed by platoon index."""
        followers = sorted(self.gap_error_count)
        return {
            "ticks": self.ticks,
            "kpi_window_start_s": round(self.window_start_s, 3),
            "kpi_window_ticks": self.window_ticks,
            "safety_interventions": self.safety_interventions,
            "collisions": sorted(i for i, hit in self.collided.items() if hit),
            "no_target_ticks": {str(k): v for k, v in sorted(self.no_target_ticks.items())},
            "low_speed_ticks": {str(k): v for k, v in sorted(self.low_speed_ticks.items())},
            "peak_low_speed_jerk_ms3": {
                str(k): round(v, 4) for k, v in sorted(self.peak_low_speed_jerk.items())
            },
            "emergency_ticks": {str(k): v for k, v in sorted(self.emergency_ticks.items())},
            "stability_band_m": self.stability_band_m,
            "intervention_count": len(self.intervention_durations),
            "intervention_total_s": round(sum(self.intervention_durations), 3),
            "intervention_max_s": round(
                max(self.intervention_durations, default=0.0), 3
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
            "per_follower": {
                str(i): {
                    "mean_gap_error_m": round(
                        self.gap_error_sum[i] / self.gap_error_count[i], 4
                    ),
                    "mean_abs_gap_error_m": round(
                        self.gap_error_abs_sum[i] / self.gap_error_count[i], 4
                    ),
                    "peak_abs_gap_error_m": round(self.gap_error_peak[i], 4),
                    "min_gap_m": round(self.min_gap.get(i, float("nan")), 4),
                    "min_ttc_s": (
                        None if self.min_ttc.get(i, float("inf")) == float("inf")
                        else round(self.min_ttc[i], 4)
                    ),
                    "peak_accel_ms2": round(self.peak_accel.get(i, 0.0), 4),
                    "peak_decel_ms2": round(self.peak_decel.get(i, 0.0), 4),
                    "peak_abs_accel_ms2": round(
                        max(self.peak_accel.get(i, 0.0), self.peak_decel.get(i, 0.0)), 4
                    ),
                    "peak_abs_jerk_ms3": round(self.peak_jerk.get(i, 0.0), 4),
                    "peak_comfort_jerk_ms3": round(
                        self.peak_jerk_comfort.get(i, 0.0), 4
                    ),
                    "p99_comfort_jerk_ms3": round(_percentile(
                        self.jerk_samples.get(i, []), 0.99), 4),
                    "rmse_gap_error_m": round(
                        math.sqrt(self.gap_error_sq_sum.get(i, 0.0)
                                  / max(1, self.gap_error_count[i])), 4
                    ),
                    "within_band_percent": round(
                        100.0 * self.within_band_ticks.get(i, 0)
                        / max(1, self.gap_error_count[i]), 2
                    ),
                    "tractive_effort_proxy_j_per_kg": round(
                        self.tractive_effort_sum.get(i, 0.0), 3
                    ),
                    "mean_throttle": round(
                        self.throttle_sum.get(i, 0.0) / max(1, self.gap_error_count[i]), 4
                    ),
                    "speed_variance_m2s2": round(_variance(
                        self.speed_samples.get(i, [])), 5),
                    "accel_variance_m2s4": round(_variance(
                        self.accel_samples.get(i, [])), 5),
                }
                for i in followers
            },
        }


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
            profile_start_time=profile_start_time, channel=channel,
        )
        self._sensor_suites = sensor_suites
        self._channel = channel
        self._cutin = cutin
        self._topology: Dict[int, list] = {}
        self._followers: List[FollowerAgent] = [
            FollowerAgent(
                vehicles[i], vehicles[i - 1], config,
                sensors=sensor_suites.get(vehicles[i].id),
                channel=channel,
            )
            for i in range(1, len(vehicles))
        ]
        self._summary = PlatoonSummary()

        if channel is not None:
            from platoon.comms.transmitter import build_topology

            self._topology = build_topology(
                [v.id for v in vehicles], config.v2v.topology
            )

        # The leader needs the Traffic Manager to impose its profile speed when
        # steering is delegated to it.
        if traffic_manager is not None:
            self._leader.attach_traffic_manager(traffic_manager)

        self._summary.window_start_s = self._kpi_start
        self._summary.comfort_min_speed = config.experiment.comfort_min_speed_ms
        self._summary.dt_nominal = config.simulation.fixed_delta_seconds
        self._summary.stability_band_m = config.experiment.stability_band_m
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
        """Advance every agent one step, timing the controller work."""
        started = time.perf_counter()
        records = self._tick(snapshot)
        # Controller computation time only: excludes the simulator's own step,
        # so this measures the cost of the control stack rather than of CARLA.
        # A synchronous simulation does not run in real time, so this is a
        # feasibility indicator, not a demonstration of real-time execution.
        self._summary.compute_times.append(time.perf_counter() - started)
        return records

    def _tick(self, snapshot: SimSnapshot) -> List[TelemetryRecord]:
        """Advance every agent and return this tick's telemetry rows."""
        # Drain all sensor queues first, so every agent in this tick sees the
        # same measurement set for the same frame.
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

        # The intruder is advanced BEFORE the platoon, so followers observe it
        # at its current pose rather than one tick stale -- the same ordering
        # argument as the front-to-back follower update.
        if self._cutin is not None:
            self._cutin.tick(snapshot.sim_time)

        self._check_leader_alive(snapshot.sim_time)
        self._check_leader_speed(snapshot.sim_time)
        self._check_leader_tracks_its_profile(snapshot.sim_time)
        records = [self._leader.tick(snapshot)]
        # Front to back: each follower sees its predecessor's freshest pose.
        for follower in self._followers:
            records.append(follower.tick(snapshot))

        self._summary.ticks += 1
        # Safety interventions are counted over the WHOLE run, not just the
        # analysis window: an intervention during the spawn transient is still
        # a real safety event and must not be filtered out of the record.
        for record in records:
            if record.safety_override:
                self._summary.safety_interventions += 1
            # Collisions likewise span the WHOLE run, and more emphatically:
            # a run whose platoon struck something during the settle window is
            # not a run whose later KPIs mean anything.
            if record.collision:
                self._summary.collided[record.platoon_index] = True
        if snapshot.sim_time >= self._kpi_start:
            self._summary.window_ticks += 1
            for record in records:
                self._summary.observe(record)
        return records

    # -- accessors ---------------------------------------------------------- #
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
                "the leader has been travelling at %.1f m/s for over 5 s, at or "
                "above the followers' cap of %.1f m/s. They cannot close the "
                "gap while this holds, and the spacing KPIs below measure that, "
                "not the controller. Check that the leader's desired speed is "
                "being applied (platoon.target_cruise_kmh vs the road limit).",
                speed, cap,
            )

    #: Speed shortfall tolerated before the leader is reported as not tracking
    #: its commanded profile, m/s. Wide enough to ignore the normal tracking
    #: ripple of a 4600 kg vehicle, narrow enough to catch a leader held below
    #: its setpoint by something outside the controller.
    _SPEED_SHORTFALL_MS = 2.0
    #: Seconds the shortfall must persist. Longer than any step or brake
    #: transient the profiles command, so a legitimate manoeuvre cannot trip it.
    _SPEED_SHORTFALL_S = 6.0

    def _check_leader_tracks_its_profile(self, now: float) -> None:
        """Warn if the leader is persistently SLOWER than it was told to be.

        The mirror of :meth:`_check_leader_speed`, and the reason it exists is
        the same: a leader that does not follow its commanded velocity makes
        every spacing KPI a measurement of the leader rather than of the
        followers. The causes are various -- an uncalibrated actuator model, a
        Traffic Manager speed cap, a road the vehicle cannot pull -- and this
        deliberately does not guess between them.

        It is a MEASUREMENT for exactly that reason. An earlier attempt warned
        about this from the Traffic Manager's configured speed margin instead,
        and was wrong: under the split-control design the TM steers while the
        leader's own profile drives the pedals, so the margin does not decide
        the leader's speed. Comparing commanded against achieved needs no
        theory about which knob binds.
        """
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
                f"the leader has been stationary for "
                f"{now - self._leader_stalled_since:.1f} s while commanded to "
                f"{target:.1f} m/s -- it has almost certainly left the road or "
                f"collided.\n"
                f"Everything measured after this point is impact response, not "
                f"control. Run 'python scripts/diagnose_run.py' for the leader's "
                f"trajectory, steering and cross-track error."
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
        self._summary = PlatoonSummary()
