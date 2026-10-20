"""Pure Pursuit lateral control.

Given a lookahead point at distance ``L_d`` and a heading offset ``alpha``, the
bicycle-model steering angle that puts the rear axle on a circular arc through
that point is

    delta = atan( 2 * L_wb * sin(alpha) / L_d )

Three implementation details decide whether this tracks cleanly or weaves.

**Geometry is referenced to the rear axle.** Pure Pursuit is derived for the
rear axle, but CARLA's actor transform sits at the vehicle origin near its
centre. Using the centre pose directly introduces a lateral offset proportional
to steering angle, which shows up as steady-state cross-track error on curves
and is easily mistaken for a gain problem. The controller shifts the reference
back by half the wheelbase.

**Lookahead scales with speed.** A fixed lookahead is unstable at high speed
(the correction arrives too late) and sluggish at low speed (the arc is too
flat to correct anything). ``L_d = clamp(k*v + L_min, L_min, L_max)``.

**Steering rate is limited.** A truck's steering actuator cannot slew instantly,
and an unlimited command produces a lateral acceleration spike that no comfort
KPI survives.

Sign convention follows CARLA's left-handed frame throughout: +y is the
vehicle's right, yaw increases clockwise from above, and positive
``VehicleControl.steer`` turns right. A lookahead point to the right therefore
yields a positive ``alpha`` and a positive steer, with no sign flips anywhere.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Tuple

from platoon.config.schema import LateralConfig
from platoon.core.types import EgoState
from platoon.telemetry.console import get_logger
from platoon.utils.geometry import normalise_angle, world_to_body

__all__ = ["PurePursuitController", "LateralDiagnostics"]

_log = get_logger(__name__)


@dataclass(frozen=True, slots=True)
class LateralDiagnostics:
    """Internal terms of the last steering computation."""

    lookahead_distance: float = 0.0
    alpha: float = 0.0
    steer_angle: float = 0.0
    steer_normalised: float = 0.0
    cross_track_error: float = 0.0
    rate_limited: bool = False
    path_available: bool = False


class PurePursuitController:
    """Pure Pursuit steering.

    Satisfies :class:`platoon.core.interfaces.LateralController`.
    """

    def __init__(self, config: LateralConfig) -> None:
        self._cfg = config
        self._last_steer = 0.0
        self._recovering = False
        self._diagnostics = LateralDiagnostics()

    # -- interface ---------------------------------------------------------- #
    def compute(self, ego: EgoState, path, dt: float) -> float:
        """Normalised steering command in [-1, 1]. Positive turns right."""
        if dt <= 0.0:
            raise ValueError(f"dt must be positive, got {dt}")

        cfg = self._cfg
        lookahead = self.lookahead_distance(ego.speed)
        rear_axle = self._rear_axle(ego)

        target = path.lookahead_point(
            EgoState(
                t=ego.t,
                position=(rear_axle[0], rear_axle[1], ego.position[2]),
                heading=ego.heading,
                speed=ego.speed,
            ),
            lookahead,
        )

        if target is None:
            # No path yet (the trail is still filling, or the lane query
            # failed). Holding the previous steer and decaying it towards
            # straight is the only safe response; inventing a target is not.
            steer = self._last_steer * 0.9
            self._last_steer = steer
            self._diagnostics = LateralDiagnostics(
                lookahead_distance=lookahead,
                steer_normalised=steer,
                cross_track_error=getattr(path, "cross_track_error", 0.0),
                path_available=False,
            )
            return steer

        # Heading offset to the target, in the body frame.
        forward, lateral = world_to_body(
            (target[0] - rear_axle[0], target[1] - rear_axle[1]), ego.heading
        )
        distance = math.hypot(forward, lateral)
        if distance < 1e-3:  # pragma: no cover - degenerate
            return self._last_steer

        # Sanity-check the path before following it.
        #
        # A cross-track error of several lane widths is not a tracking error --
        # it means the path belongs to a different lane. Measured on Town04, a
        # 14.9 m cross-track error drove the steering to full lock for 71% of the
        # run and the leader off the road. Steering hard towards a path in
        # another carriageway is worse than holding the current heading, which is
        # recoverable.
        cross_track = getattr(path, "cross_track_error", 0.0)
        if abs(cross_track) > cfg.max_cross_track_m:
            # Ask the path to re-anchor, then keep steering.
            #
            # The previous behaviour -- stop steering and hold heading -- was a
            # LATCH: refusing to steer guarantees the error keeps growing, so
            # the condition never clears and the vehicle diverges permanently.
            # Measured on Town04, a follower drifted to 101 m of cross-track
            # error precisely because the guard had switched its steering off.
            #
            # A large error means the path's match is wrong, not that the path
            # is unusable, so the correct response is to re-anchor and continue.
            # Steering is still bounded by the rate limit below, so a re-anchor
            # cannot produce a sudden lurch.
            if not self._recovering:
                _log.warning(
                    "cross-track error %.1f m exceeds %.1f m: re-anchoring the "
                    "path match and continuing to steer.",
                    cross_track, cfg.max_cross_track_m,
                )
            self._recovering = True
            reanchor = getattr(path, "reanchor", None)
            if callable(reanchor):
                reanchor(ego.xy)
        else:
            self._recovering = False

        alpha = normalise_angle(math.atan2(lateral, forward))

        # The Pure Pursuit law. Using the *actual* distance to the target
        # rather than the nominal lookahead keeps the geometry exact when the
        # path is shorter than the requested horizon.
        steer_angle = math.atan2(2.0 * cfg.wheelbase_m * math.sin(alpha), distance)
        steer_angle = max(-cfg.max_steer_rad, min(cfg.max_steer_rad, steer_angle))

        steer = steer_angle / cfg.max_steer_rad
        steer = max(-1.0, min(1.0, steer))

        # Actuator rate limit.
        rate_limited = False
        max_delta = cfg.max_steer_rate * dt
        delta = steer - self._last_steer
        if abs(delta) > max_delta:
            steer = self._last_steer + math.copysign(max_delta, delta)
            rate_limited = True

        self._last_steer = steer
        self._diagnostics = LateralDiagnostics(
            lookahead_distance=lookahead,
            alpha=alpha,
            steer_angle=steer_angle,
            steer_normalised=steer,
            cross_track_error=getattr(path, "cross_track_error", 0.0),
            rate_limited=rate_limited,
            path_available=True,
        )
        return steer

    # -- internals ---------------------------------------------------------- #
    def lookahead_distance(self, speed: float) -> float:
        """Speed-scaled lookahead, metres."""
        cfg = self._cfg
        raw = cfg.lookahead_gain * max(speed, 0.0) + cfg.lookahead_min_m
        return min(max(raw, cfg.lookahead_min_m), cfg.lookahead_max_m)

    def _rear_axle(self, ego: EgoState) -> Tuple[float, float]:
        """Shift the reference point from the vehicle centre to the rear axle."""
        offset = self._cfg.wheelbase_m / 2.0
        return (
            ego.position[0] - offset * math.cos(ego.heading),
            ego.position[1] - offset * math.sin(ego.heading),
        )

    # -- lifecycle ---------------------------------------------------------- #
    def reset(self) -> None:
        self._last_steer = 0.0
        self._diagnostics = LateralDiagnostics()

    @property
    def diagnostics(self) -> LateralDiagnostics:
        return self._diagnostics

    def __repr__(self) -> str:  # pragma: no cover - diagnostic
        return (
            f"PurePursuit(wheelbase={self._cfg.wheelbase_m} m, "
            f"lookahead={self._cfg.lookahead_min_m}-{self._cfg.lookahead_max_m} m)"
        )
