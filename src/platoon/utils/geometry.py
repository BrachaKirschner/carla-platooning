"""Geometry helpers.

The important one is :func:`bumper_to_bumper_gap`. Every KPI in the project is
defined on bumper-to-bumper clearance, but CARLA reports actor *centre*
transforms. With 8-12 m vehicles, using centre distance instead would inflate
every reported gap by roughly a vehicle length -- larger than the entire
2 m gap-error budget. Centralising the conversion here means the mistake can
be made in exactly one place, and it is tested.
"""

from __future__ import annotations

import math
from typing import Sequence, Tuple

__all__ = [
    "normalise_angle",
    "planar_distance",
    "bumper_to_bumper_gap",
    "longitudinal_projection",
    "world_to_body",
    "signed_lateral_offset",
]

Vec2 = Tuple[float, float]
Vec3 = Tuple[float, float, float]


def normalise_angle(angle: float) -> float:
    """Wrap an angle to (-pi, pi].

    Heading errors must be wrapped before entering any controller; an
    unwrapped 2*pi discontinuity produces a full-lock steering transient.
    """
    wrapped = math.fmod(angle + math.pi, 2.0 * math.pi)
    if wrapped <= 0.0:
        wrapped += 2.0 * math.pi
    return wrapped - math.pi


def planar_distance(a: Sequence[float], b: Sequence[float]) -> float:
    """Euclidean distance in the ground plane, ignoring altitude.

    Highway grades introduce a z-difference that is irrelevant to spacing but
    would otherwise leak into the gap measurement.
    """
    return math.hypot(b[0] - a[0], b[1] - a[1])


def bumper_to_bumper_gap(
    follower_position: Sequence[float],
    follower_heading: float,
    follower_extent_x: float,
    leader_position: Sequence[float],
    leader_extent_x: float,
) -> float:
    """Clearance between the follower's front bumper and the leader's rear.

    ``extent_x`` is the CARLA bounding-box half-length along the vehicle's
    longitudinal axis, so a full vehicle length is ``2 * extent_x``.

    The centre-to-centre distance is projected onto the *follower's* heading
    before the extents are removed. On a curve the vehicles are not collinear,
    and projecting keeps the result a true longitudinal clearance rather than
    a chord length that shrinks as the curve tightens.

    The result may be negative, which denotes overlap; that is deliberate,
    since clamping would hide a collision from the safety metrics.
    """
    dx = leader_position[0] - follower_position[0]
    dy = leader_position[1] - follower_position[1]
    longitudinal = dx * math.cos(follower_heading) + dy * math.sin(follower_heading)
    lateral = -dx * math.sin(follower_heading) + dy * math.cos(follower_heading)

    # Correct the projection for the bearing to the leader.
    #
    # The pure projection is a straight-line measure and collapses on a bend:
    # it under-reads by cos(bearing), so the controller believes it is closer
    # than it is and drops back -- which increases the bearing, which
    # under-reads further. That positive feedback is what drove a follower
    # 112 m behind its target on Town04 while its instantaneous minimum gap was
    # 5 m. Beyond 90 degrees the projection even goes negative and the leader
    # reads as being BEHIND the follower.
    #
    # Using the true separation whenever the leader is genuinely ahead removes
    # the collapse. The straight-line distance still slightly under-reads the
    # arc a vehicle must travel, but by centimetres at highway radii (0.006 m
    # at R=500 m, 21 m gap) rather than by tens of metres.
    if longitudinal > 0.0:
        separation = math.hypot(dx, dy)
    else:
        # Leader is behind: keep the signed projection so an overlap or an
        # overtake is still reported as negative rather than as a positive
        # distance.
        separation = longitudinal
    return separation - follower_extent_x - leader_extent_x


def longitudinal_projection(
    vector: Sequence[float], heading: float
) -> float:
    """Project a planar vector onto a heading direction (body-x component)."""
    return vector[0] * math.cos(heading) + vector[1] * math.sin(heading)


def world_to_body(
    vector: Sequence[float], heading: float
) -> Vec2:
    """Rotate a world-frame planar vector into the body frame.

    Returns ``(forward, lateral)``. CARLA uses a **left-handed** frame in which
    +y is the vehicle's *right*, so a positive lateral component means the
    point lies to the right of the vehicle's axis. Yaw likewise increases
    clockwise viewed from above, and a positive ``VehicleControl.steer`` turns
    right -- so this sign convention is consistent end to end, and a Pure
    Pursuit law can map a positive lateral error straight to positive steer.
    """
    cos_h, sin_h = math.cos(heading), math.sin(heading)
    return (
        vector[0] * cos_h + vector[1] * sin_h,
        -vector[0] * sin_h + vector[1] * cos_h,
    )


def signed_lateral_offset(
    ego_position: Sequence[float],
    ego_heading: float,
    target_position: Sequence[float],
) -> float:
    """Lateral displacement of ``target`` from the ego's longitudinal axis.

    Positive is to the ego's **right**, following CARLA's left-handed frame
    (+y is right of a vehicle at yaw 0). Used for cut-in detection, cross-track
    error and lane-keeping diagnostics.
    """
    dx = target_position[0] - ego_position[0]
    dy = target_position[1] - ego_position[1]
    return -dx * math.sin(ego_heading) + dy * math.cos(ego_heading)
