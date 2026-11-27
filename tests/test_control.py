"""Tests for spacing, longitudinal control, mapping, path, and steering."""

from __future__ import annotations

import math
import tempfile
from pathlib import Path

from conftest import *  # noqa: F401,F403
from fakes import fake_carla

from platoon.simulation.carla_api import using_carla_module

from platoon.config.schema import (
    LateralConfig,
    LongitudinalConfig,
    MapperConfig,
    SafetyConfig,
    SpacingConfig,
)
from platoon.control.lateral import PurePursuitController
from platoon.control.longitudinal import PIDLongitudinalController
from platoon.control.mapper import ControlMapper, LongitudinalModel
from platoon.control.path import CooperativePath, PredecessorTrailPath
from platoon.core.types import V2VMessage
from platoon.control.planner import FixedModePlanner
from platoon.control.safety import TTCSafetyMonitor, build_safety_monitor
from platoon.control.spacing import (
    ConstantDistancePolicy,
    ConstantTimeHeadwayPolicy,
    build_spacing_policy,
)
from platoon.core.enums import BehaviorMode
from platoon.core.types import CommStatus, Decision, EgoState, RelativeState


def _raises(exc_type, fn, *args, **kwargs) -> bool:
    try:
        fn(*args, **kwargs)
    except exc_type:
        return True
    except Exception:
        return False
    return False


def _ego(speed: float = 22.0, accel: float = 0.0, heading: float = 0.0,
         x: float = 0.0, y: float = 0.0) -> EgoState:
    return EgoState(t=0.0, position=(x, y, 0.0), heading=heading,
                    speed=speed, accel=accel)


def _rel(gap: float, range_rate: float = 0.0, pred_accel: float = 0.0) -> RelativeState:
    return RelativeState(t=0.0, gap=gap, range_rate=range_rate,
                         predecessor_speed=22.0, predecessor_accel=pred_accel,
                         valid_sensor=True)


def _decision(target_gap: float, target_speed: float = 25.0,
              emergency: bool = False) -> Decision:
    return Decision(t=0.0, mode=BehaviorMode.PLATOON_FOLLOW, target_gap=target_gap,
                    target_speed=target_speed, emergency=emergency)


# Spacing policy
def test_constant_time_headway_formula():
    policy = ConstantTimeHeadwayPolicy(standstill_gap=8.0, time_headway=0.6)
    assert math.isclose(policy.desired_gap(0.0), 8.0)
    assert math.isclose(policy.desired_gap(22.222), 8.0 + 0.6 * 22.222)
    assert math.isclose(policy.headway, 0.6)


def test_degraded_policy_widens_the_headway():
    """Losing the V2V feedforward requires MORE headway, not less."""
    config = SpacingConfig(time_headway_s=0.6, degraded_time_headway_s=1.4)
    nominal = build_spacing_policy(config, degraded=False)
    degraded = build_spacing_policy(config, degraded=True)
    assert degraded.headway > nominal.headway
    assert degraded.desired_gap(22.0) > nominal.desired_gap(22.0)


def test_build_spacing_policy_honours_the_configured_type():
    cth = build_spacing_policy(SpacingConfig(policy="constant_time_headway"))
    fixed = build_spacing_policy(SpacingConfig(policy="constant_distance"))
    assert isinstance(cth, ConstantTimeHeadwayPolicy)
    assert isinstance(fixed, ConstantDistancePolicy)


def test_gap_too_large_accelerates_and_too_small_decelerates():
    config = LongitudinalConfig()
    opening = PIDLongitudinalController(config, headway=0.6)
    closing = PIDLongitudinalController(config, headway=0.6)
    assert opening.compute(_ego(22.0), _rel(26.0), _decision(21.2), 0.05) > 0.0
    assert closing.compute(_ego(22.0), _rel(16.0), _decision(21.2), 0.05) < 0.0


def test_target_loss_never_commands_blind_acceleration():
    controller = PIDLongitudinalController(LongitudinalConfig(), headway=0.6)
    accel = controller.compute(
        _ego(0.0), RelativeState.no_target(t=1.0),
        _decision(21.2, target_speed=25.0), 0.05,
    )
    assert accel <= 0.0
    assert controller.diagnostics.speed_governed


def test_output_is_saturated_to_the_configured_limits():
    config = LongitudinalConfig(max_accel=1.5, max_decel=4.0, max_jerk=1e6)
    controller = PIDLongitudinalController(config, headway=0.6)
    for _ in range(50):
        accel = controller.compute(_ego(10.0), _rel(200.0), _decision(21.2, 30.0), 0.05)
    assert accel <= config.max_accel + 1e-9

    controller.reset()
    for _ in range(50):
        accel = controller.compute(_ego(22.0), _rel(1.0), _decision(21.2), 0.05)
    assert accel >= -config.max_decel - 1e-9


def test_jerk_limiting_bounds_the_command_rate_in_formation():
    """The comfort limit applies while the platoon is holding station."""
    config = LongitudinalConfig(max_jerk=1.0)
    controller = PIDLongitudinalController(config, headway=0.6)
    dt, previous = 0.05, 0.0
    # A small gap error: in formation, so the comfort limit is in force.
    for _ in range(10):
        accel = controller.compute(_ego(22.0), _rel(23.0), _decision(21.2, 30.0), dt)
        assert abs(accel - previous) <= config.max_jerk * dt + 1e-9
        previous = accel


def test_emergency_bypasses_the_jerk_limit():
    """A comfort limit must never delay a safety response."""
    controller = PIDLongitudinalController(LongitudinalConfig(), headway=0.6)
    controller.compute(_ego(22.0), _rel(21.2), _decision(21.2), 0.05)
    accel = controller.compute(_ego(22.0), _rel(21.2), _decision(21.2, emergency=True), 0.05)
    assert math.isclose(accel, -LongitudinalConfig().emergency_decel)


def test_anti_windup_stops_the_integral_growing_while_saturated():
    """Integrating through saturation stores demand paid back as overshoot."""
    config = LongitudinalConfig(ki=0.5, integral_limit=100.0, max_accel=1.5)
    controller = PIDLongitudinalController(config, headway=0.6)
    for _ in range(200):
        controller.compute(_ego(10.0), _rel(300.0), _decision(21.2, 30.0), 0.05)
    # 200 ticks x 279 m of error would be ~2800 without conditional integration.
    assert abs(controller.integral) < 5.0


def test_reset_clears_controller_state_between_repetitions():
    controller = PIDLongitudinalController(LongitudinalConfig(ki=0.5), headway=0.6)
    for _ in range(20):
        controller.compute(_ego(22.0), _rel(22.0), _decision(21.2), 0.05)
    assert controller.integral != 0.0
    controller.reset()
    assert controller.integral == 0.0


def test_model_inverse_round_trips():
    """throttle_for(accel_for(u, v), v) must return u."""
    model = LongitudinalModel()
    for speed in (0.5, 5.0, 12.0, 22.0):
        for throttle in (0.0, 0.25, 0.6, 1.0):
            accel = model.accel_for(throttle, 0.0, speed)
            assert math.isclose(model.throttle_for(accel, speed), throttle, abs_tol=1e-9)
        for brake in (0.0, 0.3, 1.0):
            accel = model.accel_for(0.0, brake, speed)
            assert math.isclose(model.brake_for(accel, speed), brake, abs_tol=1e-9)


def test_available_acceleration_falls_with_speed():
    """The power limit is why a constant throttle-to-accel gain cannot work."""
    model = LongitudinalModel()
    assert model.tractive_max(1.0) > model.tractive_max(22.0) * 2.0


def test_mapper_selects_the_correct_pedal():
    mapper = ControlMapper(MapperConfig(use_inner_loop=False))
    ego = _ego(20.0)
    accelerating = mapper.to_command(1.0, 0.0, ego, 0.05)
    braking = mapper.to_command(-3.0, 0.0, ego, 0.05)
    assert accelerating.throttle > 0.0 and accelerating.brake == 0.0
    assert braking.brake > 0.0 and braking.throttle == 0.0


def test_mapper_detects_underperformance_on_an_achievable_demand():
    mapper = ControlMapper(MapperConfig(use_inner_loop=True, adaptive_gain=False))
    for _ in range(120):
        mapper.to_command(0.2, 0.0, _ego(20.0, accel=-1.0), 0.05)
    assert mapper._starved > 100


def test_mapper_prefers_a_calibration_file_over_schema_defaults():
    model = LongitudinalModel(a_max_0=3.9, specific_power=40.0)
    with tempfile.TemporaryDirectory() as tmp:
        path = model.save(Path(tmp) / "calib.json")
        mapper = ControlMapper(MapperConfig(calibration_path=str(path)))
    assert math.isclose(mapper.model.a_max_0, 3.9)


# Path provider
def test_cooperative_path_rebuilds_trail_after_an_outage():
    path = CooperativePath(
        object(), LateralConfig(path_resolution_m=1.0), predecessor_id=7,
        timeout_s=0.5,
    )

    def message(seq, timestamp, position):
        return V2VMessage(
            sender_id=7, platoon_id=1, seq=seq, t_send=timestamp,
            position=position, velocity=(0.0, 0.0, 0.0), speed=0.0,
            accel=0.0, heading=0.0,
        )

    path.update([
        message(0, 0.0, (0.0, 0.0, 0.0)),
        message(1, 0.1, (2.0, 0.0, 0.0)),
    ])
    assert path.length == 2

    # The vehicle travelled around a bend while packets were absent. The first
    # recovered fix must start a new trail, not form a diagonal to the old one.
    path.update([message(2, 2.0, (10.0, 10.0, 0.0))])
    assert path.length == 1
    path.update([message(3, 2.1, (10.0, 12.0, 0.0))])
    assert path.length == 2


def test_lookahead_interpolates_within_the_straddling_segment():
    """Snapping to the nearest vertex would quantise the target and inject a
    steering disturbance at the path sampling frequency."""
    path = PredecessorTrailPath(LateralConfig(path_resolution_m=1.0))
    for i in range(60):
        path.record((float(i), 0.0))
    point = path.lookahead_point(_ego(x=0.0, y=0.0), lookahead_distance=10.5)
    assert point is not None
    assert math.isclose(point[0], 10.5, abs_tol=0.05)
    assert math.isclose(point[1], 0.0, abs_tol=1e-6)


class _StubPath:
    """Analytic path, so Pure Pursuit is tested without a simulator."""

    def __init__(self, point):
        self._point = point
        self.cross_track_error = 0.0

    def lookahead_point(self, ego, lookahead_distance):
        return self._point


def test_pure_pursuit_matches_the_analytic_steering_angle():
    """delta = atan(2*L_wb*sin(alpha)/L_d), referenced to the rear axle."""
    config = LateralConfig(wheelbase_m=4.0, max_steer_rad=0.7, max_steer_rate=100.0)
    controller = PurePursuitController(config)
    # Rear axle sits wheelbase/2 behind the centre, so a target at (20, 5)
    # from a centre at the origin is at (22, 5) from the rear axle.
    target = (20.0, 5.0)
    rear = (-2.0, 0.0)
    dx, dy = target[0] - rear[0], target[1] - rear[1]
    distance = math.hypot(dx, dy)
    alpha = math.atan2(dy, dx)
    expected = math.atan2(2.0 * config.wheelbase_m * math.sin(alpha), distance)
    steer = controller.compute(_ego(20.0), _StubPath(target), 0.05)
    assert math.isclose(steer * config.max_steer_rad, expected, abs_tol=1e-9)


def test_steering_rate_is_limited():
    config = LateralConfig(max_steer_rate=2.0)
    controller = PurePursuitController(config)
    dt, previous = 0.05, 0.0
    for _ in range(5):
        steer = controller.compute(_ego(20.0), _StubPath((10.0, 20.0)), dt)
        assert abs(steer - previous) <= config.max_steer_rate * dt + 1e-9
        previous = steer


def test_missing_path_decays_steering_rather_than_inventing_a_target():
    controller = PurePursuitController(LateralConfig(max_steer_rate=100.0))
    controller.compute(_ego(20.0), _StubPath((20.0, 8.0)), 0.05)
    first = controller.diagnostics.steer_normalised
    decayed = controller.compute(_ego(20.0), _StubPath(None), 0.05)
    assert 0.0 < abs(decayed) < abs(first)
    assert not controller.diagnostics.path_available


# Planner and safety governor
def test_planner_evaluates_the_gap_at_the_ego_speed():
    """The policy must be a function of this vehicle's own state, which is
    what makes it analysable for string stability."""
    policy = ConstantTimeHeadwayPolicy(8.0, 0.6)
    planner = FixedModePlanner(policy, target_speed=25.0)
    decision = planner.decide(_ego(20.0), _rel(21.0), CommStatus(t=0.0))
    assert math.isclose(decision.target_gap, 8.0 + 0.6 * 20.0)
    assert decision.mode is BehaviorMode.PLATOON_FOLLOW


def test_ttc_governor_requires_persistence_before_intervening():
    """A single-tick estimator transient must not command an emergency stop."""
    from platoon.core.types import ControlCommand

    monitor = TTCSafetyMonitor(SafetyConfig(trigger_persistence_ticks=3))
    command = ControlCommand(throttle=0.8)
    dangerous = _rel(5.0, range_rate=-20.0)
    for expected in (False, False, True):
        _governed, overridden = monitor.govern(command, _ego(22.0), dangerous)
        assert overridden is expected


def test_ttc_governor_applies_full_braking_and_keeps_steering():
    from platoon.core.types import ControlCommand

    monitor = TTCSafetyMonitor(SafetyConfig(trigger_persistence_ticks=1))
    command = ControlCommand(throttle=0.8, steer=0.3)
    governed, overridden = monitor.govern(command, _ego(22.0), _rel(3.0, -15.0))
    assert overridden
    assert governed.brake == 1.0 and governed.throttle == 0.0
    assert governed.steer == 0.3  # braking straight, not abandoning the lane


def test_lane_centre_path_projects_onto_the_map():
    """The leader's path must actually be produced, not merely constructed."""
    from platoon.control.path import LaneCentrePath

    with using_carla_module(fake_carla):
        carla_map = fake_carla.Map()
        path = LaneCentrePath(carla_map, LateralConfig())
        ego = EgoState(t=0.0, position=(20.0, 0.0, 0.0), heading=0.0, speed=20.0)

        target = path.lookahead_point(ego, 12.0)

        assert target is not None, "no lookahead point produced"
        assert path.ready, "path reports itself unavailable"
        # The target must be ahead of the vehicle, not behind or on top of it.
        forward = ((target[0] - ego.xy[0]) * math.cos(ego.heading)
                   + (target[1] - ego.xy[1]) * math.sin(ego.heading))
        assert forward > 1.0, f"lookahead point is not ahead: {forward:.2f} m"
        assert abs(path.cross_track_error) < 1.0


def _drive_mapper(mapper, demand: float, achieved: float, speed: float,
                  ticks: int = 20) -> None:
    """Feed the mapper a demand the vehicle answers with ``achieved``."""
    for _ in range(ticks):
        mapper.to_command(demand, 0.0, _ego(speed=speed, accel=achieved), 0.05)


def test_a_brake_model_that_over_delivers_is_reported(caplog_mapper=None):
    """The mirror of the throttle-starvation check, which did not exist."""
    import logging

    records = []

    class _Capture(logging.Handler):
        def emit(self, record):
            records.append(record.getMessage())

    logger = logging.getLogger("platoon.control.mapper")
    handler = _Capture()
    old_level = logger.level
    logger.setLevel(logging.WARNING)
    logger.addHandler(handler)
    try:
        mapper = ControlMapper(MapperConfig(use_inner_loop=False))
        _drive_mapper(mapper, demand=-4.0, achieved=-12.5, speed=8.0)
    finally:
        logger.removeHandler(handler)
        logger.setLevel(old_level)

    assert any("under-predicts" in m for m in records), (
        f"a 3x brake over-delivery was not reported; captured: {records}"
    )


def test_the_governors_braking_is_not_charged_to_the_actuator_model():
    """The safety governor replaces the mapper's pedals downstream, so the deceleration
    measured afterwards is the governor's, not the model's.
    """
    import logging

    records = []

    class _Capture(logging.Handler):
        def emit(self, record):
            records.append(record.getMessage())

    logger = logging.getLogger("platoon.control.mapper")
    handler = _Capture()
    logger.addHandler(handler)
    try:
        mapper = ControlMapper(MapperConfig(use_inner_loop=False))
        for _ in range(40):
            mapper.note_external_override(True)  # governor active
            mapper.to_command(-1.9, 0.0, _ego(speed=16.0, accel=-7.4), 0.05)
    finally:
        logger.removeHandler(handler)

    assert not any("under-predicts" in m for m in records), (
        f"the governor's braking was blamed on the actuator model: {records}"
    )

