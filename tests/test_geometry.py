"""Geometry helpers -- the gap definition every KPI depends on."""

from __future__ import annotations

import math

from conftest import *  # noqa: F401,F403

from platoon.utils.geometry import (
    bumper_to_bumper_gap,
    longitudinal_projection,
    normalise_angle,
    planar_distance,
    signed_lateral_offset,
    world_to_body,
)


def test_normalise_angle_wraps_to_half_open_interval():
    assert math.isclose(normalise_angle(0.0), 0.0)
    assert math.isclose(normalise_angle(math.pi), math.pi)
    # -pi maps to +pi, keeping the interval (-pi, pi].
    assert math.isclose(normalise_angle(-math.pi), math.pi)
    assert math.isclose(normalise_angle(3 * math.pi / 2), -math.pi / 2)
    assert math.isclose(normalise_angle(4 * math.pi + 0.3), 0.3, abs_tol=1e-9)


def test_bumper_to_bumper_removes_both_vehicle_extents():
    """Two 5 m trucks 20 m apart centre-to-centre have a 15 m gap.

    Reporting centre distance instead would inflate every gap in the project
    by a full vehicle length -- larger than the entire 2 m error budget.
    """
    gap = bumper_to_bumper_gap(
        follower_position=(0.0, 0.0), follower_heading=0.0, follower_extent_x=2.5,
        leader_position=(20.0, 0.0), leader_extent_x=2.5,
    )
    assert math.isclose(gap, 15.0)


def test_bumper_to_bumper_does_not_collapse_with_bearing():
    """The gap must not shrink just because the leader is off-boresight."""
    separation = 20.0
    for bearing_deg in (0.0, 10.0, 30.0, 60.0, 85.0):
        bearing = math.radians(bearing_deg)
        gap = bumper_to_bumper_gap(
            follower_position=(0.0, 0.0), follower_heading=0.0,
            follower_extent_x=2.5,
            leader_position=(separation * math.cos(bearing),
                             separation * math.sin(bearing)),
            leader_extent_x=2.5,
        )
        assert math.isclose(gap, separation - 5.0, abs_tol=1e-6), (
            f"gap collapsed to {gap:.2f} m at {bearing_deg} deg of bearing"
        )


def test_bumper_to_bumper_uses_lane_arc_when_both_headings_are_known():
    """Ground-truth spacing follows the lane rather than its shorter chord."""
    radius = 30.0
    angle = math.radians(45.0)
    follower = (radius, 0.0)
    leader = (radius * math.cos(angle), radius * math.sin(angle))

    gap = bumper_to_bumper_gap(
        follower_position=follower,
        follower_heading=math.pi / 2.0,
        follower_extent_x=2.5,
        leader_position=leader,
        leader_extent_x=2.5,
        leader_heading=math.pi / 2.0 + angle,
    )

    assert math.isclose(gap, radius * angle - 5.0, abs_tol=1e-9)


def test_bumper_to_bumper_reports_a_vehicle_behind_as_negative():
    """An overtake or an overlap must still read negative, or a collision
    would be indistinguishable from a large gap."""
    gap = bumper_to_bumper_gap(
        follower_position=(0.0, 0.0), follower_heading=0.0, follower_extent_x=2.5,
        leader_position=(-10.0, 0.0), leader_extent_x=2.5,
    )
    assert gap < 0.0


def test_bumper_to_bumper_handles_rotated_headings():
    """A platoon heading north must measure the same gap as one heading east."""
    gap = bumper_to_bumper_gap(
        follower_position=(0.0, 0.0), follower_heading=math.pi / 2,
        follower_extent_x=2.5, leader_position=(0.0, 20.0), leader_extent_x=2.5,
    )
    assert math.isclose(gap, 15.0, abs_tol=1e-9)


def test_bumper_to_bumper_reports_negative_gap_on_overlap():
    """Overlap is preserved, not clamped: clamping would hide a collision."""
    gap = bumper_to_bumper_gap(
        follower_position=(0.0, 0.0), follower_heading=0.0, follower_extent_x=2.5,
        leader_position=(4.0, 0.0), leader_extent_x=2.5,
    )
    assert gap < 0.0


def test_planar_distance_ignores_altitude():
    """Highway grade must not leak into the spacing measurement."""
    assert math.isclose(planar_distance((0, 0, 0), (3, 4, 100)), 5.0)


def test_longitudinal_projection_of_world_vector():
    assert math.isclose(longitudinal_projection((10.0, 0.0), 0.0), 10.0)
    assert math.isclose(longitudinal_projection((0.0, 10.0), math.pi / 2), 10.0)
    assert math.isclose(longitudinal_projection((10.0, 0.0), math.pi), -10.0)


def test_world_to_body_rotation():
    forward, lateral = world_to_body((0.0, 5.0), math.pi / 2)
    assert math.isclose(forward, 5.0, abs_tol=1e-9)
    assert math.isclose(lateral, 0.0, abs_tol=1e-9)


def test_signed_lateral_offset_sign_convention():
    """Positive is to the ego's RIGHT: CARLA's frame is left-handed (+y right).

    Getting this backwards inverts the Pure Pursuit steering sign, which is a
    failure that looks like an unstable controller rather than a sign bug.
    """
    right = signed_lateral_offset((0.0, 0.0), 0.0, (10.0, 3.0))
    left = signed_lateral_offset((0.0, 0.0), 0.0, (10.0, -3.0))
    assert math.isclose(right, 3.0)
    assert math.isclose(left, -3.0)


def test_body_frame_lateral_matches_steering_sign():
    """A point to the right must give a positive lateral component, so the
    lateral controller can map it directly to a positive (right) steer."""
    forward, lateral = world_to_body((10.0, 3.0), 0.0)
    assert math.isclose(forward, 10.0) and lateral > 0.0
