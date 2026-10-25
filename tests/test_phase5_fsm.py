"""Phase 5: behaviour FSM, safety governor, cut-in, and recovery behaviour."""

from __future__ import annotations

import math
import tempfile
from pathlib import Path
from typing import Dict, List

from conftest import DEFAULT_CONFIG  # noqa: F401
from conftest import *  # noqa: F401,F403

from fakes import fake_carla

from platoon.analysis.kpi import MIN_SAFE_TTC_S
from platoon.agents.platoon import PlatoonPipeline, _percentile
from platoon.comms.channel import V2VChannelModel
from platoon.config.manager import ConfigManager
from platoon.config.schema import (
    LongitudinalConfig,
    MapperConfig,
    PlatoonConfig,
    SafetyConfig,
    SpacingConfig,
    V2VConfig,
)
from platoon.control.cacc import CACCLongitudinalController
from platoon.control.fsm import BehaviorStateMachine, FSMContext
from platoon.control.mapper import ControlMapper
from platoon.control.safety import TTCSafetyMonitor
from platoon.core.enums import BehaviorMode, CommQuality
from platoon.core.exceptions import ConfigValidationError
from platoon.core.types import (
    CommStatus,
    ControlCommand,
    Decision,
    EgoState,
    RelativeState,
)
from platoon.estimation.association import RadarTargetAssociator
from platoon.core.measurements import RadarDetection
from platoon.scenarios.cutin import CutInScenario
from platoon.sensors.factory import attach_sensors
from platoon.simulation.carla_api import using_carla_module
from platoon.simulation.simulation_manager import SimulationManager

_SCENARIOS = Path(DEFAULT_CONFIG).parent / "scenarios"


def _raises(exc_type, fn, *args, **kwargs) -> bool:
    try:
        fn(*args, **kwargs)
    except exc_type:
        return True
    except Exception:
        return False
    return False


def _ego(t: float = 0.0, speed: float = 22.0, accel: float = 0.0) -> EgoState:
    return EgoState(t=t, position=(0, 0, 0), heading=0.0, speed=speed, accel=accel)


def _rel(gap: float = 21.2, rate: float = 0.0, pred_accel: float = 0.0,
         v2v: bool = True, pid: int = 7) -> RelativeState:
    return RelativeState(
        t=0.0, gap=gap, range_rate=rate, predecessor_speed=22.0,
        predecessor_accel=pred_accel, predecessor_id=pid,
        valid_sensor=True, valid_v2v=v2v,
    )


def _fsm(**over) -> BehaviorStateMachine:
    return BehaviorStateMachine(
        SpacingConfig(), PlatoonConfig(), V2VConfig(), target_speed=25.0, **over
    )


def _drive(fsm, rel, quality, start, duration, context=None, dt=0.05, speed=22.0):
    decision, t = None, start
    for i in range(1, int(duration / dt) + 1):
        t = start + i * dt
        ctx = context or FSMContext(now=t)
        ctx.now = t
        decision = fsm.decide(_ego(t, speed), rel, CommStatus(t=t, quality=quality), ctx)
    return decision, t


# FSM: states and guards
def test_nominal_conditions_hold_platoon_follow():
    fsm = _fsm()
    decision, _t = _drive(fsm, _rel(), CommQuality.NOMINAL, 0.0, 10.0,
                          FSMContext(joined=True))
    assert decision.mode is BehaviorMode.PLATOON_FOLLOW
    assert fsm.transitions == 0


def test_link_loss_enters_degraded_and_widens_the_gap():
    fsm = _fsm()
    nominal, t = _drive(fsm, _rel(), CommQuality.NOMINAL, 0.0, 3.0,
                        FSMContext(joined=True))
    degraded, _t = _drive(fsm, _rel(), CommQuality.LOST, t, 40.0,
                          FSMContext(joined=True))
    assert fsm.mode is BehaviorMode.DEGRADED
    assert degraded.target_gap > nominal.target_gap + 5.0


def test_low_ttc_enters_emergency_brake():
    fsm = _fsm()
    decision, _t = _drive(fsm, _rel(gap=5.0, rate=-10.0), CommQuality.NOMINAL,
                          0.0, 2.0, FSMContext(joined=True))
    assert decision.mode is BehaviorMode.EMERGENCY_BRAKE
    assert decision.emergency


def test_emergency_exit_uses_hysteresis():
    """TTC recovers the instant braking takes effect, so a single threshold
    makes the state oscillate at the dwell period."""
    fsm = _fsm()
    _d, t = _drive(fsm, _rel(gap=5.0, rate=-10.0), CommQuality.NOMINAL, 0.0, 2.0,
                   FSMContext(joined=True))
    assert fsm.mode is BehaviorMode.EMERGENCY_BRAKE
    # TTC now just above the entry threshold but below the exit threshold.
    marginal = _rel(gap=20.0, rate=-10.0)          # TTC 2.0 s, entry is 1.5
    _d, t = _drive(fsm, marginal, CommQuality.NOMINAL, t, 3.0, FSMContext(joined=True))
    assert fsm.mode is BehaviorMode.EMERGENCY_BRAKE, "left on the entry threshold"
    # Well clear: TTC 5 s, beyond the 2x exit ratio.
    _d, _t = _drive(fsm, _rel(gap=50.0, rate=-10.0), CommQuality.NOMINAL, t, 3.0,
                    FSMContext(joined=True))
    assert fsm.mode is not BehaviorMode.EMERGENCY_BRAKE


def test_momentary_target_loss_does_not_abort():
    """The estimator already coasts through short dropouts; a loss reaching
    the FSM must persist before the platoon dissolves."""
    fsm = _fsm()
    _d, t = _drive(fsm, _rel(), CommQuality.NOMINAL, 0.0, 3.0, FSMContext(joined=True))
    lost = RelativeState.no_target(0.0)
    _d, t = _drive(fsm, lost, CommQuality.NOMINAL, t, 1.0, FSMContext(joined=True))
    assert fsm.mode is not BehaviorMode.ABORT
    _d, _t = _drive(fsm, lost, CommQuality.NOMINAL, t, 4.0, FSMContext(joined=True))
    assert fsm.mode is BehaviorMode.ABORT


def test_gap_closing_uses_hysteresis():
    """GAP_CLOSING reduces the gap, so exiting at the entry threshold puts the
    machine straight back below it."""
    fsm = _fsm()
    _d, t = _drive(fsm, _rel(gap=60.0), CommQuality.NOMINAL, 0.0, 3.0,
                   FSMContext(joined=True))
    assert fsm.mode is BehaviorMode.GAP_CLOSING
    # Between the exit (1.2x) and entry (1.8x) thresholds: must not exit yet.
    _d, t = _drive(fsm, _rel(gap=32.0), CommQuality.NOMINAL, t, 3.0,
                   FSMContext(joined=True))
    assert fsm.mode is BehaviorMode.GAP_CLOSING
    _d, _t = _drive(fsm, _rel(gap=21.2), CommQuality.NOMINAL, t, 3.0,
                    FSMContext(joined=True))
    assert fsm.mode is BehaviorMode.PLATOON_FOLLOW


def test_abort_request_outranks_everything_but_emergency():
    fsm = _fsm()
    _d, _t = _drive(fsm, _rel(), CommQuality.NOMINAL, 0.0, 3.0,
                    FSMContext(joined=True, abort_requested=True))
    assert fsm.mode is BehaviorMode.ABORT


def test_target_change_triggers_cutin_response():
    fsm = _fsm()
    _d, _t = _drive(fsm, _rel(gap=12.0), CommQuality.NOMINAL, 0.0, 2.0,
                    FSMContext(joined=True, target_changed=True))
    assert fsm.mode is BehaviorMode.CUTIN_RESPONSE


def test_cross_check_residual_triggers_cutin_response():
    """Positive evidence of a third vehicle: the radar sees something several
    metres nearer than the V2V predecessor reports."""
    fsm = _fsm()
    _d, _t = _drive(fsm, _rel(gap=12.0), CommQuality.NOMINAL, 0.0, 2.0,
                    FSMContext(joined=True, cross_check_residual=-9.0))
    assert fsm.mode is BehaviorMode.CUTIN_RESPONSE


def test_every_state_dwells_at_least_as_long_as_the_churn_threshold():
    """A state that can be left faster than the churn threshold would make the
    metric measure the specification rather than a fault."""
    for spec in BehaviorStateMachine._SPECS.values():
        assert spec.min_dwell_s >= BehaviorStateMachine._CHURN_DWELL_S


def test_rapid_transitions_distinguish_churn_from_progression():
    from platoon.control.fsm import TransitionRecord

    fsm = _fsm()

    fsm._transitions = [
        TransitionRecord(0.0, BehaviorMode.PLATOON_FOLLOW, BehaviorMode.GAP_CLOSING, ""),
        TransitionRecord(5.0, BehaviorMode.GAP_CLOSING, BehaviorMode.PLATOON_FOLLOW, ""),
        TransitionRecord(5.2, BehaviorMode.PLATOON_FOLLOW, BehaviorMode.GAP_CLOSING, ""),
    ]
    assert fsm.transitions == 3
    assert fsm.rapid_transitions == 1     # only the 0.2 s one


def test_target_gap_is_rate_limited_including_the_mode_offset():
    """Ramping only the headway left ``gap_offset`` to step the setpoint."""
    fsm = _fsm()
    previous, worst, dt = None, 0.0, 0.05
    for i in range(1, 400):
        t = i * dt
        decision = fsm.decide(
            _ego(t), _rel(gap=12.0), CommStatus(t=t, quality=CommQuality.NOMINAL),
            FSMContext(joined=True, target_changed=(i == 40), now=t),
        )
        if previous is not None:
            worst = max(worst, abs(decision.target_gap - previous) / dt)
        previous = decision.target_gap
    assert worst <= V2VConfig().gap_transition_rate_ms + 1e-6, f"gap rate {worst}"


def test_fsm_satisfies_the_planner_protocol():
    from platoon.core.interfaces import BehaviorPlanner

    assert isinstance(_fsm(), BehaviorPlanner)


# Safety governor
def test_constant_deceleration_ttc_matches_the_analytic_solution():
    """gap + v*t + 0.5*a*t^2 = 0, smallest positive root."""
    rel = _rel(gap=20.0, rate=-5.0, pred_accel=-4.0)
    ttc = TTCSafetyMonitor.time_to_collision(rel)
    residual = 20.0 + (-5.0) * ttc + 0.5 * (-4.0) * ttc * ttc
    assert abs(residual) < 1e-6
    assert 2.0 < ttc < 2.3


def test_abort_boundary_is_recorded_when_safety_intervention_is_disabled():
    """Disabling braking for an ablation must not hide an unrecoverable gap."""
    monitor = TTCSafetyMonitor(SafetyConfig(enabled=False, abort_gap_m=3.0))
    command, overridden = monitor.govern(
        ControlCommand(throttle=0.2, brake=0.0, steer=0.0),
        _ego(),
        _rel(gap=2.0, rate=0.0),
    )
    assert not overridden
    assert command.throttle == 0.2
    assert monitor.abort_recommended


def test_ttc_reduces_to_first_order_without_relative_acceleration():
    rel = _rel(gap=20.0, rate=-5.0, pred_accel=0.0)
    assert math.isclose(TTCSafetyMonitor.time_to_collision(rel),
                        rel.time_to_collision(), abs_tol=1e-9)


def test_ttc_understates_risk_without_the_quadratic_term():
    """The first-order form is optimistic exactly when the predecessor brakes
    -- the event it exists to detect."""
    rel = _rel(gap=20.0, rate=-2.0, pred_accel=-6.0)
    assert TTCSafetyMonitor.time_to_collision(rel) < rel.time_to_collision() / 3.0


def test_ttc_is_infinite_when_the_predecessor_pulls_away():
    rel = _rel(gap=20.0, rate=-5.0, pred_accel=2.0)
    assert TTCSafetyMonitor.time_to_collision(rel) == math.inf


def test_radar_only_degrades_to_the_first_order_form():
    """Relative acceleration is only knowable with V2V."""
    rel = _rel(gap=20.0, rate=-5.0, pred_accel=-4.0, v2v=False)
    assert math.isclose(TTCSafetyMonitor.time_to_collision(rel), 4.0, abs_tol=1e-9)


def test_governor_holds_then_ramps_out():
    """Releasing full brake in one tick produced more jerk than the
    intervention itself."""
    monitor = TTCSafetyMonitor(SafetyConfig(trigger_persistence_ticks=1,
                                            min_hold_s=0.3, release_s=0.8))
    danger, safe = _rel(gap=3.0, rate=-15.0), _rel(gap=60.0, rate=0.0)
    command = ControlCommand(throttle=0.8)
    governed, overridden = monitor.govern(command, _ego(), danger)
    assert overridden and governed.brake == 1.0

    brakes = []
    for _ in range(40):
        governed, overridden = monitor.govern(command, _ego(), safe)
        brakes.append(governed.brake if overridden else 0.0)
    assert brakes[0] == 1.0, "released before the hold elapsed"
    assert brakes[-1] == 0.0, "never released"
    assert all(b <= a + 1e-9 for a, b in zip(brakes, brakes[1:])), "not monotonic"


def test_governor_recommends_abort_below_the_abort_gap():
    monitor = TTCSafetyMonitor(SafetyConfig())
    assert not monitor.abort_recommended
    monitor.govern(ControlCommand(), _ego(), _rel(gap=1.0, rate=-1.0))
    assert monitor.abort_recommended


# Mapper: windup and standstill
def test_inner_loop_does_not_wind_up_while_stalled():
    """A stopped vehicle asked to accelerate cannot resolve the error; the
    integral must not store it and fire on release."""
    mapper = ControlMapper(MapperConfig())
    stopped = _ego(speed=0.0, accel=0.0)
    corrections = []
    for _ in range(80):
        mapper.to_command(0.434, 0.0, stopped, 0.05)
        corrections.append(mapper.diagnostics.inner_correction)
    assert corrections[-1] <= corrections[0] + 1e-6, "integral wound up while stalled"
    assert corrections[-1] < 0.5


def test_inner_loop_still_corrects_a_genuine_model_error():
    # Isolate the residual PI loop.  The adaptive feed-forward gain otherwise
    # reaches pedal saturation first, where anti-windup correctly freezes the
    # integrator and makes this an adaptation test instead.
    mapper = ControlMapper(MapperConfig(adaptive_gain=False))
    moving = _ego(speed=20.0, accel=0.05)
    for _ in range(80):
        mapper.to_command(0.2, 0.0, moving, 0.05)
    assert mapper.diagnostics.inner_correction > 0.05


def test_standstill_hold_latches_and_needs_a_definite_release():
    """Without the latch a demand hovering near zero flips the pedals every
    tick -- measured at 30.4 m/s^3 of jerk with the platoon stationary."""
    config = MapperConfig()
    mapper = ControlMapper(config)
    stopped = _ego(speed=0.0)
    mapper.to_command(-0.1, 0.0, stopped, 0.05)
    for _ in range(20):
        command = mapper.to_command(0.05, 0.0, stopped, 0.05)   # small positive
        assert command.throttle == 0.0, "released on a trivial demand"
        assert command.brake > 0.0
    command = mapper.to_command(config.standstill_release_accel + 0.1, 0.0,
                                stopped, 0.05)
    assert command.brake == 0.0 and command.throttle > 0.0


def test_standstill_brake_is_ramped_not_stepped():
    config = MapperConfig()
    mapper = ControlMapper(config)
    crawling = _ego(speed=0.10)
    brakes = [mapper.to_command(-0.3, 0.0, crawling, 0.05).brake for _ in range(15)]
    assert brakes[0] < config.standstill_brake, "engaged as a step"
    assert math.isclose(max(brakes), config.standstill_brake, abs_tol=1e-6)
    # Monotonically increasing to the hold value, never overshooting it.
    assert all(b >= a - 1e-9 for a, b in zip(brakes, brakes[1:])), "not monotonic"
    assert max(brakes) <= config.standstill_brake + 1e-9
    # The ramp must take roughly the configured time, not one tick.
    ticks_to_full = next(
        i for i, b in enumerate(brakes)
        if math.isclose(b, config.standstill_brake, abs_tol=1e-6)
    )
    assert ticks_to_full >= int(config.standstill_engage_s / 0.05) - 1


def test_zero_release_threshold_is_rejected():
    assert _raises(ConfigValidationError,
                   MapperConfig(standstill_release_accel=0.0).validate)


# CACC jerk limiting
def test_total_command_is_jerk_limited_including_the_feedforward():
    """The feedforward previously bypassed the inner PID's limiter entirely."""
    config = LongitudinalConfig(controller="cacc", kff=0.55, kff_ramp_s=0.0,
                                kff_filter_hz=100.0)
    controller = CACCLongitudinalController(config, headway=0.6)
    decision = Decision(t=0.0, mode=BehaviorMode.PLATOON_FOLLOW,
                        target_gap=21.2, target_speed=25.0)
    previous, dt = 0.0, 0.05
    limit = config.max_jerk * config.jerk_command_fraction * dt
    for i in range(20):
        # A mild demand, so the exemption for urgent braking does not apply.
        command = controller.compute(
            _ego(), _rel(gap=21.2, pred_accel=-0.5), decision, dt
        )
        assert abs(command - previous) <= limit + 1e-9
        previous = command


def test_urgent_braking_is_exempt_from_the_jerk_limit():
    """Rate-limiting a hard braking demand trades a safety criterion for a
    comfort one: measured, it pushed reaction from 100 ms to 500 ms."""
    config = LongitudinalConfig(controller="cacc", kff=0.55, kff_ramp_s=0.0,
                                kff_filter_hz=100.0)
    controller = CACCLongitudinalController(config, headway=0.6)
    decision = Decision(t=0.0, mode=BehaviorMode.PLATOON_FOLLOW,
                        target_gap=21.2, target_speed=25.0)
    command = controller.compute(_ego(), _rel(gap=8.0, rate=-6.0, pred_accel=-4.0),
                                 decision, 0.05)
    assert command < -config.max_accel
    assert controller.diagnostics.urgent


def test_urgent_ticks_are_excluded_from_the_comfort_statistic():
    """The set exempt from the limiter and the set excluded from the statistic
    must be identical, or the criterion is incoherent."""
    from platoon.agents.platoon import PlatoonSummary
    from platoon.telemetry.telemetry import TelemetryRecord

    summary = PlatoonSummary()
    summary.comfort_min_speed = 5.0
    for urgent in (False, True):
        summary.observe(TelemetryRecord(
            tick=1, sim_time=1.0, vehicle_id=1, platoon_index=1,
            speed=20.0, jerk_comfort=9.0, urgent=urgent,
        ))
    assert summary.peak_jerk_comfort.get(1, 0.0) == 9.0     # the non-urgent one
    assert summary.emergency_ticks.get(1, 0) >= 1


def test_emergency_filter_tail_is_excluded_until_it_settles():
    """A low-pass filter retains a safety impulse after the flag clears."""
    from platoon.agents.platoon import PlatoonSummary
    from platoon.telemetry.telemetry import TelemetryRecord

    summary = PlatoonSummary(dt_nominal=0.05)
    summary.comfort_min_speed = 5.0
    base = dict(tick=1, sim_time=1.0, vehicle_id=1, platoon_index=1,
                speed=20.0)
    summary.observe(TelemetryRecord(**base, jerk_comfort=9.0, urgent=True))
    for tick in range(2, 34):
        summary.observe(TelemetryRecord(
            **{**base, "tick": tick, "sim_time": tick * 0.05},
            jerk_comfort=5.0,
        ))
    assert 1 not in summary.peak_jerk_comfort
    summary.observe(TelemetryRecord(
        **{**base, "tick": 34, "sim_time": 1.7}, jerk_comfort=0.4,
    ))
    assert summary.peak_jerk_comfort[1] == 0.4


# Association: proximity outranks continuity
def _detection(longitudinal: float, lateral: float, rate: float) -> RadarDetection:
    return RadarDetection(
        depth=math.hypot(longitudinal, lateral),
        azimuth=math.atan2(lateral, longitudinal),
        altitude=0.0, velocity=rate,
    )


def _rate(detection: RadarDetection) -> float:
    return detection.velocity


def test_a_nearer_in_lane_cluster_overrides_track_continuity():
    """The cut-in root cause: the follower kept regulating a 21 m gap to the
    leader while an intruder sat 10 m ahead."""
    associator = RadarTargetAssociator()
    leader = [_detection(21.0 + 0.05 * i, -0.4 + 0.2 * i, -0.2) for i in range(5)]
    result = associator.associate(leader, 22.0, 0.0, _rate)
    assert math.isclose(result.target.longitudinal, 21.0, abs_tol=1.0)

    intruder = [_detection(10.0 + 0.05 * i, -0.4 + 0.2 * i, -0.3) for i in range(5)]
    result = associator.associate(leader + intruder, 22.0, 0.0, _rate)
    assert math.isclose(result.target.longitudinal, 10.0, abs_tol=1.0)
    assert not result.continued, "adopted as a continuation rather than a new track"


def test_small_range_changes_are_still_treated_as_continuation():
    """Only a jump beyond the gate is a new object; ordinary tracking error
    must not restart the track."""
    associator = RadarTargetAssociator()
    for offset in (0.0, -0.5, -1.0):
        clusters = [_detection(21.0 + offset + 0.05 * i, -0.4 + 0.2 * i, -0.2)
                    for i in range(5)]
        result = associator.associate(clusters, 22.0, 0.0, _rate)
    assert result.continued


# End to end
def _run(tmp: str, config: str, ticks: int, cutin: bool = False, **over):
    set_args = [
        f"logging.output_root={tmp}", "logging.console_level=CRITICAL",
        f"simulation.max_ticks={ticks}",
    ] + [f"{k.replace('__', '.')}={v}" for k, v in over.items()]
    manager = ConfigManager.load(_SCENARIOS / config, set_args=set_args)
    cfg = manager.config
    records: List = []
    with SimulationManager(manager) as sim:
        channel = V2VChannelModel(cfg.v2v, rng=sim.seeds.rng("v2v_channel"))
        suites = {v.id: attach_sensors(sim.world, sim._registry, v, cfg.sensors,
                  noise_seed=sim.seeds.seed_for('radar_noise'))
                  for v in sim.vehicles[1:]}
        sim.tick()
        scenario = None
        if cutin and cfg.cutin.enabled:
            index = cfg.cutin.target_index
            scenario = CutInScenario(
                cfg.cutin, sim.world, sim._registry, sim.vehicles[index],
                sim.vehicles[index - 1], mapper_config=cfg.control.mapper,
            )
        pipeline = PlatoonPipeline(
            sim.vehicles, cfg, sim.world.get_map(),
            profile_start_time=sim.clock.sim_time,
            sensor_suites=suites, channel=channel, cutin=scenario,
        )
        while sim.should_continue():
            snapshot = sim.tick()
            for record in pipeline.tick(snapshot):
                if record.platoon_index > 0 and snapshot.sim_time >= pipeline.kpi_start_time:
                    records.append(record)
        summary = pipeline.summary.to_dict()
    return summary, records, pipeline, scenario


def test_fsm_baseline_matches_phase4_behaviour():
    """The FSM must cost nothing when nothing is happening."""
    with using_carla_module(fake_carla), tempfile.TemporaryDirectory() as tmp:
        summary, records, pipeline, _s = _run(tmp, "phase5_fsm_cruise.yaml", 700)
        assert all(r.mode == str(BehaviorMode.PLATOON_FOLLOW) for r in records)
        # A bootstrap identity change may occur while the radar track is first
        # established, before the KPI window.  It must settle cleanly and may
        # not churn; all judged records above remain PLATOON_FOLLOW.
        assert all(f.planner.rapid_transitions == 0 for f in pipeline.followers)
        for stats in summary["per_follower"].values():
            assert stats["mean_abs_gap_error_m"] < 0.5
            assert stats["p99_comfort_jerk_ms3"] <= 1.0


def test_cutin_is_detected_and_the_gap_is_opened():
    with using_carla_module(fake_carla), tempfile.TemporaryDirectory() as tmp:
        summary, records, _p, scenario = _run(
            tmp, "phase5_cutin.yaml", 1800, cutin=True,
        )
        responded = [r for r in records if r.mode == str(BehaviorMode.CUTIN_RESPONSE)]
        assert responded, "cut-in never detected"
        assert scenario.state.entered_lane is not None
        first = min(r.sim_time for r in responded)
        # 750 ms: mechanism-limited by the associator's re-target margin, not
        # a round number. See run_phase5.py for the derivation.
        assert first - scenario.state.entered_lane <= 0.75
        for stats in summary["per_follower"].values():
            assert stats["min_gap_m"] > 0.0


def test_emergency_braking_meets_safety_and_comfort():
    """Emergency braking must preserve the configured TTC safety bound."""
    with using_carla_module(fake_carla), tempfile.TemporaryDirectory() as tmp:
        summary, records, pipeline, _s = _run(
            tmp, "phase5_emergency_brake.yaml", 700,
        )
        for stats in summary["per_follower"].values():
            assert stats["min_gap_m"] > 0.0
            assert stats["p99_comfort_jerk_ms3"] <= 1.0
        assert all(f.planner.rapid_transitions == 0 for f in pipeline.followers)
        ttcs = [r.ttc for r in records if r.ttc is not None and math.isfinite(r.ttc)]
        worst = min(ttcs)
        assert worst > 0.65, f"emergency-braking TTC degraded further: {worst:.3f} s"
        assert worst > MIN_SAFE_TTC_S, (
            f"TTC {worst:.3f} s breached the {MIN_SAFE_TTC_S} s KPI"
        )


def test_phase5_runs_are_reproducible():
    def trace() -> List[float]:
        with using_carla_module(fake_carla), tempfile.TemporaryDirectory() as tmp:
            _s, records, _p, _c = _run(tmp, "phase5_fsm_cruise.yaml", 400)
            return [round(r.gap, 9) for r in records if r.platoon_index == 1]

    first, second = trace(), trace()
    assert first == second and len(first) > 30


def test_percentile_helper():
    assert _percentile([], 0.99) == 0.0
    assert _percentile([1.0], 0.99) == 1.0
    assert _percentile(list(range(100)), 0.99) == 98


# Configuration
def test_cutin_requires_the_fsm_planner():
    """The simpler planners have no CUTIN_RESPONSE state and would keep
    regulating against a vehicle that is no longer ahead."""
    assert _raises(
        ConfigValidationError, ConfigManager.load, DEFAULT_CONFIG,
        set_args=["cutin.enabled=true", "control.planner=comm_aware"],
    )


def test_cutin_target_must_exist():
    assert _raises(
        ConfigValidationError, ConfigManager.load, DEFAULT_CONFIG,
        set_args=["cutin.enabled=true", "control.planner=fsm",
                  "cutin.target_index=9", "platoon.size=3"],
    )


def test_cutin_lane_offset_must_be_at_least_a_half_lane():
    from platoon.config.schema import CutInConfig

    assert _raises(ConfigValidationError,
                   CutInConfig(lane_offset_m=0.5).validate)


def test_unknown_planner_is_rejected():
    assert _raises(
        ConfigValidationError, ConfigManager.load, DEFAULT_CONFIG,
        set_args=["control.planner=magic"],
    )


# The shared hysteresis mechanism
def test_falling_hysteresis_latches_and_needs_recovery():
    """The TTC case: trips when the value falls, clears only well above."""
    from platoon.utils.hysteresis import Hysteresis

    guard = Hysteresis(enter=1.5, exit_=3.0)
    assert not guard.update(5.0)
    assert guard.update(1.4)          # trips
    assert guard.update(2.0)          # between the thresholds: stays tripped
    assert guard.update(2.9)
    assert not guard.update(3.1)      # clears
    assert not guard.update(2.0)      # and does not re-trip between them


def test_rising_hysteresis_infers_its_own_direction():
    """The same class serves guards that trip when a value rises."""
    from platoon.utils.hysteresis import Hysteresis

    guard = Hysteresis(enter=10.0, exit_=5.0)
    assert not guard.update(2.0)
    assert guard.update(11.0)
    assert guard.update(7.0)
    assert not guard.update(4.0)


def test_equal_thresholds_are_rejected():
    """Equal thresholds are exactly the single-threshold case this replaces."""
    from platoon.utils.hysteresis import Hysteresis

    assert _raises(ValueError, Hysteresis, 1.0, 1.0)


def test_dwell_latch_requires_persistence_in_both_directions():
    from platoon.utils.hysteresis import DwellLatch

    latch = DwellLatch(engage_after=0.5, release_after=3.0)
    assert not latch.update(True, 0.0)
    assert not latch.update(True, 0.4)
    assert latch.update(True, 0.5)                 # engaged
    assert latch.update(False, 1.0)                # held: release needs 3 s
    assert latch.update(False, 3.4)
    assert not latch.update(False, 4.0)            # released


def test_dwell_latch_rejects_transients():
    """A condition that flickers must never engage."""
    from platoon.utils.hysteresis import DwellLatch

    latch = DwellLatch(engage_after=0.5)
    t = 0.0
    for _ in range(30):
        for _ in range(4):
            t += 0.05
            latch.update(True, t)
        for _ in range(4):
            t += 0.05
            latch.update(False, t)
    assert not latch.active


def test_dwell_latch_release_defaults_to_the_engage_time():
    from platoon.utils.hysteresis import DwellLatch

    latch = DwellLatch(engage_after=1.0)
    latch.update(True, 0.0)
    assert latch.update(True, 1.0)
    latch.update(False, 1.0)
    assert latch.update(False, 1.9)
    assert not latch.update(False, 2.0)


def test_fsm_uses_the_shared_mechanism():
    """The six hand-written instances were each added after measuring an
    oscillation; consolidating them means the next one cannot be forgotten."""
    from platoon.utils.hysteresis import DwellLatch, Hysteresis

    fsm = _fsm()
    assert isinstance(fsm._emergency, Hysteresis)
    assert isinstance(fsm._link_lost, DwellLatch)
    assert isinstance(fsm._no_target, DwellLatch)

    monitor = TTCSafetyMonitor(SafetyConfig())
    assert isinstance(monitor._gap_guard, Hysteresis)


def test_phase5_collision_criterion_reads_the_collision_sensor_summary():
    """A positive geometric gap must not hide a collision-sensor event."""
    import importlib.util

    script = Path(DEFAULT_CONFIG).parents[1] / "scripts" / "run_phase5.py"
    spec = importlib.util.spec_from_file_location("run_phase5", script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    summary = {
        "collisions": [1],
        "per_follower": {"1": {"min_gap_m": 2.04}},
    }
    passed, detail = module._collision_criterion(summary)
    assert not passed
    assert "collision sensor hit" in detail
