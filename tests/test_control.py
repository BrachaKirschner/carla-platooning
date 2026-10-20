"""Phase 1 control stack: spacing, longitudinal, mapper, path, lateral."""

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
from platoon.control.path import PredecessorTrailPath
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


# --------------------------------------------------------------------------- #
# Spacing policy
# --------------------------------------------------------------------------- #
def test_constant_time_headway_formula():
    policy = ConstantTimeHeadwayPolicy(standstill_gap=8.0, time_headway=0.6)
    assert math.isclose(policy.desired_gap(0.0), 8.0)
    assert math.isclose(policy.desired_gap(22.222), 8.0 + 0.6 * 22.222)
    assert math.isclose(policy.headway, 0.6)


def test_constant_time_headway_clamps_to_limits():
    policy = ConstantTimeHeadwayPolicy(8.0, 0.6, min_gap=10.0, max_gap=20.0)
    assert policy.desired_gap(0.0) == 10.0     # below the floor
    assert policy.desired_gap(50.0) == 20.0    # above the ceiling


def test_degraded_policy_widens_the_headway():
    """Losing the V2V feedforward requires MORE headway, not less."""
    config = SpacingConfig(time_headway_s=0.6, degraded_time_headway_s=1.4)
    nominal = build_spacing_policy(config, degraded=False)
    degraded = build_spacing_policy(config, degraded=True)
    assert degraded.headway > nominal.headway
    assert degraded.desired_gap(22.0) > nominal.desired_gap(22.0)


def test_constant_distance_is_speed_independent_with_zero_headway():
    """Zero headway is what makes the error derivative reduce to range rate."""
    policy = ConstantDistancePolicy(30.0)
    assert policy.desired_gap(0.0) == policy.desired_gap(30.0) == 30.0
    assert policy.headway == 0.0


def test_build_spacing_policy_honours_the_configured_type():
    cth = build_spacing_policy(SpacingConfig(policy="constant_time_headway"))
    fixed = build_spacing_policy(SpacingConfig(policy="constant_distance"))
    assert isinstance(cth, ConstantTimeHeadwayPolicy)
    assert isinstance(fixed, ConstantDistancePolicy)


def test_spacing_policy_rejects_invalid_parameters():
    assert _raises(ValueError, ConstantTimeHeadwayPolicy, 8.0, -0.5)
    assert _raises(ValueError, ConstantDistancePolicy, 0.0)


# --------------------------------------------------------------------------- #
# Longitudinal controller
# --------------------------------------------------------------------------- #
def test_zero_error_gives_near_zero_acceleration():
    controller = PIDLongitudinalController(LongitudinalConfig(), headway=0.6)
    accel = controller.compute(_ego(22.0), _rel(21.2), _decision(21.2), 0.05)
    assert abs(accel) < 0.05


def test_gap_too_large_accelerates_and_too_small_decelerates():
    config = LongitudinalConfig()
    opening = PIDLongitudinalController(config, headway=0.6)
    closing = PIDLongitudinalController(config, headway=0.6)
    assert opening.compute(_ego(22.0), _rel(26.0), _decision(21.2), 0.05) > 0.0
    assert closing.compute(_ego(22.0), _rel(16.0), _decision(21.2), 0.05) < 0.0


def test_headway_correction_uses_the_exact_error_derivative():
    """de/dt = range_rate - h*a_ego. Dropping the second term removes the
    damping the headway policy is supposed to provide."""
    config = LongitudinalConfig(kp=0.6, ki=0.0, kd=1.4)
    with_correction = PIDLongitudinalController(config, headway=0.6)
    without = PIDLongitudinalController(
        LongitudinalConfig(kp=0.6, ki=0.0, kd=1.4, use_headway_rate_correction=False),
        headway=0.6,
    )
    ego = _ego(speed=22.0, accel=1.0)      # accelerating
    rel = _rel(21.2, range_rate=0.0)
    a = with_correction.compute(ego, rel, _decision(21.2), 0.05)
    b = without.compute(ego, rel, _decision(21.2), 0.05)
    # -h*a_ego is negative while accelerating, so the corrected law damps more.
    assert a < b


def test_speed_governor_caps_the_gap_demand():
    """An ACC takes min(gap-control, speed-control)."""
    controller = PIDLongitudinalController(LongitudinalConfig(), headway=0.6)
    # Huge gap would demand hard acceleration, but the vehicle is already at
    # the set speed.
    accel = controller.compute(_ego(25.0), _rel(80.0), _decision(21.2, target_speed=25.0), 0.05)
    assert accel <= 0.01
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


def test_jerk_limit_is_relaxed_while_recovering_but_still_bounded():
    """A follower far out of formation must be able to recover.

    At 1 m/s^3 the command can rise only 0.05 m/s^2 per tick, so from a
    standstill it takes 1.5 s of ramping to reach the acceleration limit.
    Measured live, a follower stopped 39 m behind an 8 m target -- with the
    vehicle ahead pulling away at 9 m/s -- was still ramping while the gap grew
    past 200 m. The gap loop was demanding +31 m/s^2 and the limiter passed
    +0.05.

    Comfort is a ride criterion for a vehicle holding station. Recovery is a
    transient the KPI window does not measure, and refusing to recover is worse
    than being briefly uncomfortable. The limit is relaxed, not removed.
    """
    config = LongitudinalConfig(max_jerk=1.0)
    controller = PIDLongitudinalController(config, headway=0.6)
    dt, previous = 0.05, 0.0
    relaxed = config.max_jerk * config.recovery_jerk_multiplier * dt
    rates = []
    for _ in range(10):
        # 60 m gap AND falling behind: the predecessor helper travels at
        # 22 m/s, so an ego at 15 m/s is 7 m/s down -- a genuine divergence,
        # not a commanded manoeuvre.
        accel = controller.compute(_ego(15.0), _rel(60.0), _decision(21.2, 30.0), dt)
        rates.append(abs(accel - previous))
        previous = accel

    assert max(rates) > config.max_jerk * dt, "the limit was not relaxed"
    assert max(rates) <= relaxed + 1e-9, "the limit was removed, not relaxed"


def test_a_commanded_gap_change_is_not_treated_as_a_recovery():
    """Opening a gap deliberately must stay within the comfort limit.

    CUTIN_RESPONSE and the degraded headway move the setpoint by tens of
    metres. Without a speed-deficit condition those look identical to an
    unplanned divergence, and the comfort limit would be relaxed during exactly
    the manoeuvres that ought to be smooth -- measured, this pushed the cut-in
    scenario's p99 jerk to 1.26 m/s^3.
    """
    config = LongitudinalConfig(max_jerk=1.0)
    controller = PIDLongitudinalController(config, headway=0.6)
    dt, previous = 0.05, 0.0
    for _ in range(10):
        # Large gap error, but keeping pace with the vehicle ahead.
        accel = controller.compute(_ego(22.0), _rel(60.0), _decision(21.2, 30.0), dt)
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


def test_integral_accumulates_only_while_the_gap_loop_has_authority():
    """The integral must not wind up while the speed governor is in charge:
    that demand is not the gap loop's to store."""
    controller = PIDLongitudinalController(LongitudinalConfig(ki=0.5), headway=0.6)
    # Small error: the gap demand stays below the speed demand.
    for _ in range(20):
        controller.compute(_ego(22.0), _rel(22.0), _decision(21.2), 0.05)
    assert controller.integral != 0.0

    governed = PIDLongitudinalController(LongitudinalConfig(ki=0.5), headway=0.6)
    for _ in range(20):
        governed.compute(_ego(22.0), _rel(60.0), _decision(21.2), 0.05)
    assert governed.diagnostics.speed_governed
    assert governed.integral == 0.0


def test_reset_clears_controller_state_between_repetitions():
    controller = PIDLongitudinalController(LongitudinalConfig(ki=0.5), headway=0.6)
    for _ in range(20):
        controller.compute(_ego(22.0), _rel(22.0), _decision(21.2), 0.05)
    assert controller.integral != 0.0
    controller.reset()
    assert controller.integral == 0.0


def test_controller_rejects_non_positive_dt():
    controller = PIDLongitudinalController(LongitudinalConfig(), headway=0.6)
    assert _raises(ValueError, controller.compute, _ego(), _rel(20.0), _decision(20.0), 0.0)


# --------------------------------------------------------------------------- #
# Longitudinal model and mapper
# --------------------------------------------------------------------------- #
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


def test_model_has_a_finite_top_speed():
    """Resistance must be subtracted, or full throttle accelerates forever."""
    model = LongitudinalModel()
    top = model.top_speed()
    assert 15.0 < top < 60.0
    assert model.accel_open(top - 1.0) > 0.0
    assert model.accel_open(top + 1.0) < 0.0


def test_inverse_map_is_continuous_at_the_coast_point():
    """Both pedals pass through zero, so no dead-band is needed -- and a
    non-zero one would inject a jerk step exactly here."""
    model = LongitudinalModel()
    for speed in (5.0, 15.0, 25.0):
        coast = model.accel_coast(speed)
        assert math.isclose(model.throttle_for(coast, speed), 0.0, abs_tol=1e-9)
        assert math.isclose(model.brake_for(coast, speed), 0.0, abs_tol=1e-9)


def test_mapper_produces_no_pedal_discontinuity_across_the_crossover():
    config = MapperConfig(use_inner_loop=False)
    mapper = ControlMapper(config)
    model = mapper.model
    speed = 20.0
    coast = model.accel_coast(speed)
    below = mapper.to_command(coast - 1e-4, 0.0, _ego(speed), 0.05)
    above = mapper.to_command(coast + 1e-4, 0.0, _ego(speed), 0.05)
    # Net pedal effort must not jump across the boundary.
    assert abs((above.throttle - above.brake) - (below.throttle - below.brake)) < 1e-3


def test_mapper_selects_the_correct_pedal():
    mapper = ControlMapper(MapperConfig(use_inner_loop=False))
    ego = _ego(20.0)
    accelerating = mapper.to_command(1.0, 0.0, ego, 0.05)
    braking = mapper.to_command(-3.0, 0.0, ego, 0.05)
    assert accelerating.throttle > 0.0 and accelerating.brake == 0.0
    assert braking.brake > 0.0 and braking.throttle == 0.0


def test_mapper_saturates_pedals_to_valid_range():
    mapper = ControlMapper(MapperConfig(use_inner_loop=False))
    assert mapper.to_command(50.0, 0.0, _ego(20.0), 0.05).throttle == 1.0
    assert mapper.to_command(-50.0, 0.0, _ego(20.0), 0.05).brake == 1.0


def test_inner_loop_corrects_a_persistent_model_error():
    """The residual loop is what absorbs grade, load and model mismatch."""
    mapper = ControlMapper(MapperConfig(use_inner_loop=True))
    # Chosen inside the model's available authority at this speed: at 20 m/s
    # the default model offers only ~0.49 m/s^2 net at full throttle, so a
    # larger demand would saturate the pedal and leave the correction nowhere
    # to act.
    desired = 0.2
    baseline = mapper.model.throttle_for(desired, 20.0)
    assert baseline < 0.95, "test demand must not saturate the pedal"
    # The plant persistently delivers less than asked.
    for _ in range(80):
        command = mapper.to_command(desired, 0.0, _ego(20.0, accel=0.05), 0.05)
    assert mapper.diagnostics.inner_correction > 0.05
    assert command.throttle > baseline


def test_calibration_file_round_trips():
    model = LongitudinalModel(a_max_0=2.81, specific_power=24.2, roll_c0=0.2,
                              drag_c2=0.0008, brake_authority=7.01)
    with tempfile.TemporaryDirectory() as tmp:
        path = model.save(Path(tmp) / "calib.json", metadata={"offline": True})
        loaded = LongitudinalModel.load(path)
    assert loaded == model


def test_mapper_prefers_a_calibration_file_over_schema_defaults():
    model = LongitudinalModel(a_max_0=3.9, specific_power=40.0)
    with tempfile.TemporaryDirectory() as tmp:
        path = model.save(Path(tmp) / "calib.json")
        mapper = ControlMapper(MapperConfig(calibration_path=str(path)))
    assert math.isclose(mapper.model.a_max_0, 3.9)


# --------------------------------------------------------------------------- #
# Path provider
# --------------------------------------------------------------------------- #
def test_trail_samples_spatially_not_temporally():
    """Time sampling would cluster points at low speed and scatter them at
    cruise, making the lookahead behave differently at different speeds."""
    path = PredecessorTrailPath(LateralConfig(path_resolution_m=1.0))
    assert path.record((0.0, 0.0))
    assert not path.record((0.3, 0.0))    # too close
    assert path.record((1.5, 0.0))
    assert path.length == 2


def test_trail_buffer_is_bounded():
    path = PredecessorTrailPath(LateralConfig(path_resolution_m=1.0,
                                              path_buffer_length=50))
    for i in range(500):
        path.record((float(i), 0.0))
    assert path.length == 50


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


def test_short_trail_yields_no_lookahead_point():
    path = PredecessorTrailPath(LateralConfig())
    assert not path.ready
    assert path.lookahead_point(_ego(), 10.0) is None


def test_cross_track_error_sign_follows_carla_handedness():
    """+y is the vehicle's right in CARLA's left-handed frame."""
    path = PredecessorTrailPath(LateralConfig(path_resolution_m=1.0))
    for i in range(40):
        path.record((float(i), 3.0))          # trail offset to the right
    path.lookahead_point(_ego(x=0.0, y=0.0), 10.0)
    assert path.cross_track_error > 0.0


# --------------------------------------------------------------------------- #
# Lateral controller
# --------------------------------------------------------------------------- #
class _StubPath:
    """Analytic path, so Pure Pursuit is tested without a simulator."""

    def __init__(self, point):
        self._point = point
        self.cross_track_error = 0.0

    def lookahead_point(self, ego, lookahead_distance):
        return self._point


def test_straight_ahead_target_gives_zero_steer():
    controller = PurePursuitController(LateralConfig())
    steer = controller.compute(_ego(20.0), _StubPath((100.0, 0.0)), 0.05)
    assert abs(steer) < 1e-6


def test_target_to_the_right_steers_right():
    """CARLA: +y is right, positive steer turns right. A sign error here looks
    like an unstable controller rather than a sign bug."""
    controller = PurePursuitController(LateralConfig(max_steer_rate=100.0))
    right = controller.compute(_ego(20.0), _StubPath((20.0, 5.0)), 0.05)
    controller.reset()
    left = controller.compute(_ego(20.0), _StubPath((20.0, -5.0)), 0.05)
    assert right > 0.0 and left < 0.0
    assert math.isclose(right, -left, abs_tol=1e-9)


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


def test_lookahead_scales_with_speed_and_clamps():
    config = LateralConfig(lookahead_gain=0.6, lookahead_min_m=6.0, lookahead_max_m=30.0)
    controller = PurePursuitController(config)
    assert controller.lookahead_distance(0.0) == 6.0
    assert math.isclose(controller.lookahead_distance(20.0), 18.0)
    assert controller.lookahead_distance(100.0) == 30.0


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


# --------------------------------------------------------------------------- #
# Planner and safety governor
# --------------------------------------------------------------------------- #
def test_planner_evaluates_the_gap_at_the_ego_speed():
    """The policy must be a function of this vehicle's own state, which is
    what makes it analysable for string stability."""
    policy = ConstantTimeHeadwayPolicy(8.0, 0.6)
    planner = FixedModePlanner(policy, target_speed=25.0)
    decision = planner.decide(_ego(20.0), _rel(21.0), CommStatus(t=0.0))
    assert math.isclose(decision.target_gap, 8.0 + 0.6 * 20.0)
    assert decision.mode is BehaviorMode.PLATOON_FOLLOW


def test_passthrough_governor_never_intervenes():
    """The Phase 6 'no governor' control condition."""
    monitor = build_safety_monitor("passthrough", SafetyConfig())
    from platoon.core.types import ControlCommand

    command = ControlCommand(throttle=1.0)
    governed, overridden = monitor.govern(command, _ego(22.0), _rel(1.0, -10.0))
    assert governed is command and not overridden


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
    assert governed.steer == 0.3    # braking straight, not abandoning the lane


def test_ttc_governor_ignores_a_safe_state():
    from platoon.core.types import ControlCommand

    monitor = TTCSafetyMonitor(SafetyConfig())
    command = ControlCommand(throttle=0.5)
    _governed, overridden = monitor.govern(command, _ego(22.0), _rel(40.0, 0.0))
    assert not overridden


# --------------------------------------------------------------------------- #
# Trail path: the bounded-buffer index bug
# --------------------------------------------------------------------------- #
def test_trail_path_survives_buffer_overflow():
    """The search hint must be valid after the deque starts evicting.

    `_points` is bounded, so once full every append shifts local indices down by
    one. A hint stored as a local index drifts forward by one per append, and
    because the search only moves forward it can never recover: the follower
    targets a point ever further along the trail and the cross-track error grows
    without bound. Measured live on Town04 it reached 101 m, growing ~5 m per
    tick -- 100 m/s of apparent lateral motion.

    Offline runs were short enough that the buffer never filled, which is why no
    test caught it.
    """
    from platoon.control.path import PredecessorTrailPath

    config = LateralConfig(path_buffer_length=50, path_resolution_m=1.0)
    path = PredecessorTrailPath(config)
    worst = 0.0
    for i in range(600):                       # 12x the buffer length
        path.record((float(i) + 25.0, 0.0))
        ego = EgoState(t=i * 0.05, position=(float(i), 0.0, 0.0),
                       heading=0.0, speed=20.0)
        path.lookahead_point(ego, 12.0)
        worst = max(worst, abs(path.cross_track_error))
    assert worst < 0.5, f"cross-track error diverged to {worst} m after eviction"


def test_trail_path_reanchor_recovers_a_bad_match():
    """The forward-only search cannot recover on its own, so there must be an
    escape hatch. Without it a wrong match is permanent."""
    from platoon.control.path import PredecessorTrailPath

    path = PredecessorTrailPath(LateralConfig(path_buffer_length=50))
    for i in range(200):
        path.record((float(i) + 25.0, 0.0))
    path._global_hint = 10 ** 6                # corrupt it
    ego = EgoState(t=0.0, position=(150.0, 0.0, 0.0), heading=0.0, speed=20.0)
    path.reanchor(ego.xy)
    path.lookahead_point(ego, 12.0)
    assert abs(path.cross_track_error) < 0.5


def test_large_cross_track_error_does_not_latch_steering_off():
    """Refusing to steer guarantees the error keeps growing, so the condition
    never clears -- the guard becomes the cause of the divergence."""
    from platoon.control.lateral import PurePursuitController

    class WanderingPath:
        cross_track_error = 40.0
        ready = True

        def lookahead_point(self, ego, distance):
            return (ego.position[0] + distance, ego.position[1] + 3.0)

        def reanchor(self, position):
            WanderingPath.cross_track_error = 0.0

    controller = PurePursuitController(LateralConfig())
    ego = EgoState(t=0.0, position=(0.0, 0.0, 0.0), heading=0.0, speed=20.0)
    path = WanderingPath()
    controller.compute(ego, path, 0.05)
    assert path.cross_track_error == 0.0, "the guard did not request a re-anchor"

    steer = controller.compute(ego, path, 0.05)
    assert abs(steer) > 1e-6, "steering stayed latched off after recovery"


def test_recovery_is_a_speed_condition_not_a_gap_error_condition():
    """A stopped follower behind a moving predecessor must be able to recover.

    Under constant time headway the target is `d0 + h*v`, so as the follower
    slows the target shrinks with it and the gap error stays small. Measured
    live: a follower at 0.94 m/s behind a predecessor at 7.50 m/s had a gap
    error of +0.16 m -- nominally in formation, actually diverging. A guard
    keyed on gap error therefore never fired, and the comfort jerk limit held
    the recovery command ramping for 3.2 s while the gap grew past 50 m.
    """
    config = LongitudinalConfig(max_jerk=1.0)
    controller = PIDLongitudinalController(config, headway=0.6)
    dt, previous, worst = 0.05, 0.0, 0.0
    for i in range(12):
        accel = controller.compute(
            _ego(0.94),
            RelativeState(t=i * dt, gap=8.72, range_rate=6.56,
                          predecessor_speed=7.50, valid_sensor=True),
            _decision(8.56), dt,
        )
        worst = max(worst, abs(accel - previous))
        previous = accel
    assert worst > config.max_jerk * dt * 2, (
        "the comfort limit still bound while the follower was diverging"
    )


def test_a_commanded_gap_change_keeps_the_comfort_limit():
    """Modes that deliberately move the setpoint must stay smooth.

    During a cut-in response the gap eventually reaches its raised target while
    the follower is still slower than the vehicle ahead, which is
    indistinguishable from divergence by measurement alone. The planner knows it
    commanded the change, so the mode is the authority.
    """
    from platoon.core.enums import BehaviorMode

    config = LongitudinalConfig(max_jerk=1.0)
    controller = PIDLongitudinalController(config, headway=0.6)
    dt, previous = 0.05, 0.0
    for i in range(12):
        accel = controller.compute(
            _ego(15.0),
            RelativeState(t=i * dt, gap=35.0, range_rate=6.0,
                          predecessor_speed=21.0, valid_sensor=True),
            Decision(t=i * dt, mode=BehaviorMode.CUTIN_RESPONSE,
                     target_gap=35.0, target_speed=25.0), dt,
        )
        assert abs(accel - previous) <= config.max_jerk * dt + 1e-9
        previous = accel


# --------------------------------------------------------------------------- #
# LaneCentrePath: the leader's path, exercised against a map
# --------------------------------------------------------------------------- #
def test_lane_centre_path_projects_onto_the_map():
    """The leader's path must actually be produced, not merely constructed.

    This class had no test that called `lookahead_point`. It contained a call
    to an undefined helper, which the module's broad `except Exception` caught
    and reported as "could not project onto the lane graph" -- so the leader ran
    with no path for an entire live run, drifted off the road, and the message
    blamed the map rather than the code. Every offline test still passed,
    because none of them executed this method.
    """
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


def test_lane_centre_path_does_not_hide_programming_errors():
    """A defect in this module must propagate, not be reported as a map fault.

    The broad exception handler previously converted a NameError into a warning
    about the lane graph. Only genuine query failures are caught now.
    """
    from platoon.control.path import LaneCentrePath

    class BrokenMap:
        def get_waypoint(self, location, project_to_road=True):
            raise ValueError("a defect in this module, not a map failure")

    with using_carla_module(fake_carla):
        path = LaneCentrePath(BrokenMap(), LateralConfig())
        ego = EgoState(t=0.0, position=(0.0, 0.0, 0.0), heading=0.0, speed=20.0)
        try:
            path.lookahead_point(ego, 12.0)
            raise AssertionError("the error was swallowed")
        except ValueError:
            pass


def test_lane_centre_path_reports_a_genuine_query_failure():
    """A real map/RPC failure is still handled gracefully."""
    from platoon.control.path import LaneCentrePath

    class UnavailableMap:
        def get_waypoint(self, location, project_to_road=True):
            raise RuntimeError("RPC timeout")

    with using_carla_module(fake_carla):
        path = LaneCentrePath(UnavailableMap(), LateralConfig())
        ego = EgoState(t=0.0, position=(0.0, 0.0, 0.0), heading=0.0, speed=20.0)
        assert path.lookahead_point(ego, 12.0) is None
        assert not path.ready


# --------------------------------------------------------------------------- #
# Brake-side calibration faults
# --------------------------------------------------------------------------- #
def _drive_mapper(mapper, demand: float, achieved: float, speed: float,
                  ticks: int = 20) -> None:
    """Feed the mapper a demand the vehicle answers with ``achieved``."""
    for _ in range(ticks):
        mapper.to_command(demand, 0.0, _ego(speed=speed, accel=achieved), 0.05)


def test_a_brake_model_that_over_delivers_is_reported(caplog_mapper=None):
    """The mirror of the throttle-starvation check, which did not exist.

    Measured on Town04/0.9.16 in phase5_emergency_brake: the leader tracked its
    commanded -4.0 m/s^2 faithfully from 22 m/s to 11 m/s, then below ~7 m/s
    the same model produced -12 to -13.6 m/s^2 from a SMALLER pedal and stopped
    the vehicle dead 0.65 s early, instead of levelling off at the 2.2 m/s its
    profile specified. The leader's deceleration is the scenario's input, and
    distorting it 3x in the final second of an emergency stop went unreported.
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
        _drive_mapper(mapper, demand=-4.0, achieved=-12.5, speed=8.0)
    finally:
        logger.removeHandler(handler)

    assert any("under-predicts" in m for m in records), (
        f"a 3x brake over-delivery was not reported; captured: {records}"
    )


def test_brake_tracking_within_tolerance_is_not_reported():
    """Healthy tracking measured at 1.00-1.05x must stay silent, or the
    warning is noise on every run that brakes at all."""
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
        _drive_mapper(mapper, demand=-4.0, achieved=-4.2, speed=15.0, ticks=200)
    finally:
        logger.removeHandler(handler)

    assert not any("under-predicts" in m for m in records), (
        f"healthy brake tracking was reported as a fault: {records}"
    )


def test_the_standstill_region_is_exempt_from_the_brake_check():
    """Below walking pace the standstill latch over-brakes deliberately, so
    flagging it would report the design as a defect."""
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
        _drive_mapper(mapper, demand=-1.0, achieved=-9.0, speed=0.4, ticks=100)
    finally:
        logger.removeHandler(handler)

    assert not any("under-predicts" in m for m in records), (
        f"the standstill region was reported as a calibration fault: {records}"
    )


def test_the_governors_braking_is_not_charged_to_the_actuator_model():
    """The safety governor replaces the mapper's pedals downstream, so the
    deceleration measured afterwards is the governor's, not the model's.

    Measured offline before this guard existed: the brake-calibration warning
    fired on two scenarios whose only fault was that the governor worked --
    "-7.41 m/s^2 against a demanded -1.91 m/s^2" on a vehicle that was never
    given the mapper's pedal at all.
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
            mapper.note_external_override(True)      # governor active
            mapper.to_command(-1.9, 0.0, _ego(speed=16.0, accel=-7.4), 0.05)
    finally:
        logger.removeHandler(handler)

    assert not any("under-predicts" in m for m in records), (
        f"the governor's braking was blamed on the actuator model: {records}"
    )


def test_the_governor_holds_its_intervention_in_seconds_not_in_assumed_ticks():
    """``min_hold_s`` and ``release_s`` are seconds, so the governor needs the
    real timestep.

    It used to compute one as ``trigger_persistence_ticks and 0.05 or 0.05``,
    which evaluates to 0.05 for every possible input -- a hard-coded 20 Hz in
    the shape of a configurable expression. ``simulation.fixed_delta_seconds``
    is documented as a knob to tighten, and at 100 Hz that released a safety
    intervention five times too early.
    """
    from platoon.control.safety import TTCSafetyMonitor
    from platoon.core.types import ControlCommand

    cfg = SafetyConfig(min_hold_s=0.5, release_s=0.8, trigger_persistence_ticks=1)
    threat = RelativeState(
        t=0.0, gap=2.0, range_rate=-8.0, predecessor_speed=0.0,
        predecessor_accel=0.0, valid_sensor=True,
    )
    clear = RelativeState(
        t=0.0, gap=80.0, range_rate=0.0, predecessor_speed=25.0,
        predecessor_accel=0.0, valid_sensor=True,
    )
    command = ControlCommand(throttle=0.6)

    held = {}
    for dt in (0.05, 0.01):
        monitor = TTCSafetyMonitor(cfg, dt)
        for _ in range(4):                      # engage
            monitor.govern(command, _ego(speed=25.0), threat)
        ticks = 0
        while ticks < 10_000:                   # count ticks until released
            _out, overridden = monitor.govern(command, _ego(speed=25.0), clear)
            if not overridden:
                break
            ticks += 1
        held[dt] = ticks * dt

    # The hold is a DURATION: it must be the same number of seconds at either
    # rate, not the same number of ticks.
    assert math.isclose(held[0.05], held[0.01], rel_tol=0.25), (
        f"hold lasted {held[0.05]:.2f} s at 20 Hz but {held[0.01]:.2f} s at 100 Hz"
    )
    assert held[0.05] >= 0.5, f"released before min_hold_s: {held[0.05]:.2f} s"
