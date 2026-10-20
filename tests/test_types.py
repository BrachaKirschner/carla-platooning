"""Core domain type behaviour and validation."""

from __future__ import annotations

import math

from conftest import *  # noqa: F401,F403  - ensures sys.path setup

from platoon.core.enums import BehaviorMode, CommQuality, DataSource, PlatoonRole
from platoon.core.types import (
    CommStatus,
    ControlCommand,
    Decision,
    EgoState,
    RelativeState,
    V2VMessage,
)


def _raises(exc_type, fn, *args, **kwargs) -> bool:
    try:
        fn(*args, **kwargs)
    except exc_type:
        return True
    except Exception:
        return False
    return False


# --------------------------------------------------------------------------- #
# ControlCommand
# --------------------------------------------------------------------------- #
def test_control_command_rejects_out_of_range_values():
    assert _raises(ValueError, ControlCommand, throttle=1.5)
    assert _raises(ValueError, ControlCommand, brake=-0.1)
    assert _raises(ValueError, ControlCommand, steer=2.0)


def test_control_command_rejects_non_finite_values():
    """NaN must fail at the producing module, not steer a truck."""
    assert _raises(ValueError, ControlCommand, throttle=float("nan"))
    assert _raises(ValueError, ControlCommand, steer=float("inf"))


def test_control_command_clamped_saturates_instead_of_raising():
    command = ControlCommand.clamped(throttle=3.0, brake=-1.0, steer=-9.0)
    assert command.throttle == 1.0
    assert command.brake == 0.0
    assert command.steer == -1.0


def test_control_command_is_immutable():
    command = ControlCommand(throttle=0.5)
    assert _raises(Exception, setattr, command, "throttle", 0.9)


def test_control_command_factories():
    assert ControlCommand.neutral().throttle == 0.0
    assert ControlCommand.full_stop().brake == 1.0
    assert ControlCommand(throttle=0.4).with_steer(0.2).throttle == 0.4


# --------------------------------------------------------------------------- #
# EgoState
# --------------------------------------------------------------------------- #
def test_ego_state_rejects_negative_speed():
    assert _raises(
        ValueError, EgoState, t=0.0, position=(0, 0, 0), heading=0.0, speed=-1.0
    )


def test_ego_state_speed_conversion():
    state = EgoState(t=0.0, position=(0, 0, 0), heading=0.0, speed=20.0)
    assert math.isclose(state.speed_kmh, 72.0)
    assert state.xy == (0, 0)


# --------------------------------------------------------------------------- #
# RelativeState
# --------------------------------------------------------------------------- #
def test_time_to_collision_when_closing():
    """20 m gap closing at 5 m/s gives a 4 s TTC."""
    rel = RelativeState(t=0.0, gap=20.0, range_rate=-5.0, predecessor_speed=15.0)
    assert math.isclose(rel.time_to_collision(), 4.0)


def test_time_to_collision_is_infinite_when_opening():
    rel = RelativeState(t=0.0, gap=20.0, range_rate=+2.0, predecessor_speed=22.0)
    assert rel.time_to_collision() == math.inf


def test_time_headway_and_standstill():
    rel = RelativeState(t=0.0, gap=22.0, range_rate=0.0, predecessor_speed=22.0)
    assert math.isclose(rel.time_headway(22.0), 1.0)
    # Stopped: headway is undefined rather than a division by zero.
    assert rel.time_headway(0.0) == math.inf


def test_infinite_gap_is_a_valid_no_target_sentinel():
    """The leader has no predecessor, and from Phase 2 a follower's target can
    leave sensor range. +inf is meaningful and behaves correctly in every
    comparison; NaN and -inf never are."""
    none = RelativeState.no_target(t=1.0)
    assert none.gap == math.inf
    assert not none.has_target
    assert none.time_to_collision() == math.inf

    tracked = RelativeState(t=1.0, gap=20.0, range_rate=0.0, predecessor_speed=20.0)
    assert tracked.has_target


def test_relative_state_still_rejects_nan_and_negative_infinity():
    assert _raises(ValueError, RelativeState, t=0.0, gap=float("nan"),
                   range_rate=0.0, predecessor_speed=0.0)
    assert _raises(ValueError, RelativeState, t=0.0, gap=float("-inf"),
                   range_rate=0.0, predecessor_speed=0.0)
    assert _raises(ValueError, RelativeState, t=0.0, gap=20.0,
                   range_rate=float("nan"), predecessor_speed=0.0)


def test_relative_state_validity_reflects_sources():
    assert not RelativeState(
        t=0.0, gap=20.0, range_rate=0.0, predecessor_speed=20.0
    ).is_valid
    assert RelativeState(
        t=0.0, gap=20.0, range_rate=0.0, predecessor_speed=20.0, valid_sensor=True
    ).is_valid


# --------------------------------------------------------------------------- #
# CommStatus and V2V
# --------------------------------------------------------------------------- #
def test_comm_status_availability_and_dropout_rate():
    lost = CommStatus(t=1.0, quality=CommQuality.LOST)
    assert not lost.available

    degraded = CommStatus(
        t=1.0, quality=CommQuality.DEGRADED, messages_received=80, messages_dropped=20
    )
    assert degraded.available
    assert math.isclose(degraded.dropout_rate, 0.2)
    assert CommStatus(t=0.0).dropout_rate == 0.0


def test_v2v_message_age_and_latency():
    msg = V2VMessage(
        sender_id=1, platoon_id=1, seq=0, t_send=10.0,
        position=(0, 0, 0), velocity=(20, 0, 0), speed=20.0,
        accel=-1.5, heading=0.0, role=PlatoonRole.LEADER,
    )
    assert math.isclose(msg.age(10.25), 0.25)
    assert msg.latency == 0.0  # not yet delivered

    delivered = V2VMessage(
        sender_id=1, platoon_id=1, seq=1, t_send=10.0, position=(0, 0, 0),
        velocity=(20, 0, 0), speed=20.0, accel=0.0, heading=0.0, t_recv=10.05,
    )
    assert math.isclose(delivered.latency, 0.05)


def test_v2v_message_rejects_negative_sequence():
    assert _raises(
        ValueError, V2VMessage, sender_id=1, platoon_id=1, seq=-1, t_send=0.0,
        position=(0, 0, 0), velocity=(0, 0, 0), speed=0.0, accel=0.0, heading=0.0,
    )


# --------------------------------------------------------------------------- #
# Decision and enums
# --------------------------------------------------------------------------- #
def test_decision_rejects_negative_setpoints():
    assert _raises(
        ValueError, Decision, t=0.0, mode=BehaviorMode.PLATOON_FOLLOW,
        target_gap=-5.0, target_speed=20.0,
    )


def test_data_source_bitmask_describes_all_contributors():
    mask = int(DataSource.SENSOR) | int(DataSource.V2V)
    described = DataSource.describe(mask)
    assert "sensor" in described and "v2v" in described
    assert DataSource.describe(int(DataSource.NONE)) == "none"


def test_enums_serialise_as_stable_strings():
    """Telemetry columns must not depend on Python's enum repr."""
    assert str(BehaviorMode.EMERGENCY_BRAKE) == "emergency_brake"
    assert str(PlatoonRole.LEADER) == "leader"
    assert str(CommQuality.DEGRADED) == "degraded"
