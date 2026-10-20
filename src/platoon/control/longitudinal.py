"""Longitudinal gap regulation.

Returns a **desired acceleration in m/s^2**, never a pedal position. The
separation is deliberate: expressed in physical units the control law is
comparable across vehicles, analysable for string stability, and independent
of CARLA's actuator nonlinearity, which lives entirely in
:mod:`platoon.control.mapper`.

Phase 1 provides the PID baseline. Phase 4 adds the CACC variant, which is
this law plus the V2V feedforward term ``kff * a_predecessor``; the ablation
between them is a config string.

Three details that separate a controller that works from one that oscillates:

**The error derivative under constant time headway.** With
``e = d - (d0 + h*v_ego)`` the exact derivative is
``de/dt = range_rate - h*a_ego``. Dropping the second term -- which almost
every tutorial implementation does -- removes the damping that the headway
policy is supposed to provide, and produces a controller that hunts.

**The speed governor.** Gap control alone accelerates without limit when the
gap is large. A real ACC takes ``min(gap-control, speed-control)``, so the
follower converges to cruise speed rather than chasing an unbounded setpoint.

**Anti-windup.** The output saturates constantly (every gap-closing manoeuvre
hits ``max_accel``). Integrating through saturation stores demand that must be
paid back as overshoot on the far side.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

from platoon.config.schema import LongitudinalConfig
from platoon.core.enums import BehaviorMode
from platoon.core.types import Decision, EgoState, RelativeState
from platoon.telemetry.console import get_logger

#: Behaviour modes in which the planner deliberately moves the gap setpoint.
#: The comfort jerk limit applies normally in these, because the manoeuvre is
#: intended and should be smooth; it is relaxed only for unplanned divergence.
_SETPOINT_CHANGING_MODES = frozenset({
    BehaviorMode.CUTIN_RESPONSE,
    BehaviorMode.DEGRADED,
    BehaviorMode.GAP_OPENING,
    BehaviorMode.GAP_CLOSING,
    BehaviorMode.JOIN,
})

__all__ = ["PIDLongitudinalController", "LongitudinalDiagnostics"]

_log = get_logger(__name__)


@dataclass(frozen=True, slots=True)
class LongitudinalDiagnostics:
    """Internal terms of the last computation, for telemetry and tuning.

    Exposing the split between proportional, integral, derivative and
    feedforward contributions is what makes gain tuning an inspection rather
    than a guess, and it is what the Phase 6 report needs to explain *why* a
    condition behaved as it did.
    """

    gap_error: float = 0.0
    error_rate: float = 0.0
    p_term: float = 0.0
    i_term: float = 0.0
    d_term: float = 0.0
    ff_term: float = 0.0
    accel_gap: float = 0.0
    accel_speed: float = 0.0
    accel_raw: float = 0.0
    accel_command: float = 0.0
    #: Safety-critical demand: exempt from the jerk limiter, and therefore
    #: also excluded from the comfort statistic. The two sets must match.
    urgent: bool = False
    speed_governed: bool = False
    saturated: bool = False
    jerk_limited: bool = False


class PIDLongitudinalController:
    """PID gap regulation with a speed governor and rate/jerk limiting.

    Satisfies :class:`platoon.core.interfaces.LongitudinalController`.
    """

    def __init__(
        self,
        config: LongitudinalConfig,
        headway: float = 0.0,
        feedforward_gain: float = 0.0,
    ) -> None:
        """
        Args:
            config: Gains and actuator limits.
            headway: Spacing-policy time headway, used for the exact error
                derivative. Zero for a constant-distance policy.
            feedforward_gain: Predecessor-acceleration feedforward. Zero in
                Phase 1 -- the term requires V2V, which does not exist yet, so
                using ground-truth predecessor acceleration here would make the
                baseline unachievable in practice and flatter the comparison.
        """
        self._cfg = config
        self._headway = headway
        self._kff = feedforward_gain

        self._integral = 0.0
        self._last_accel_cmd = 0.0
        self._filtered_accel: Optional[float] = None
        self._diagnostics = LongitudinalDiagnostics()

    # -- interface ---------------------------------------------------------- #
    def compute(
        self,
        ego: EgoState,
        rel: RelativeState,
        decision: Decision,
        dt: float,
    ) -> float:
        """Desired longitudinal acceleration, m/s^2."""
        if dt <= 0.0:
            raise ValueError(f"dt must be positive, got {dt}")

        cfg = self._cfg

        # --- gap control ---------------------------------------------------
        gap_error = rel.gap - decision.target_gap

        # Exact CTH error derivative. ``a_ego`` is the *measured* acceleration
        # from the previous step, so this is output feedback, not an algebraic
        # loop.
        error_rate = rel.range_rate
        if cfg.use_headway_rate_correction and self._headway > 0.0:
            error_rate -= self._headway * ego.accel

        p_term = cfg.kp * gap_error
        d_term = cfg.kd * error_rate
        ff_term = self._kff * rel.predecessor_accel

        # Conditional integration: the integral is advanced provisionally and
        # rolled back below if the output saturates in the same direction.
        integral_candidate = self._integral + gap_error * dt
        integral_candidate = max(
            -cfg.integral_limit, min(cfg.integral_limit, integral_candidate)
        )
        i_term = cfg.ki * integral_candidate

        accel_gap = p_term + i_term + d_term + ff_term

        # --- speed governor -------------------------------------------------
        accel_speed = cfg.speed_kp * (decision.target_speed - ego.speed)

        # ACC arbitration: whichever demand is more conservative wins.
        speed_governed = accel_speed < accel_gap
        accel_raw = min(accel_gap, accel_speed)

        # --- emergency override --------------------------------------------
        if decision.emergency:
            accel_raw = -cfg.emergency_decel

        # --- saturation, with anti-windup ----------------------------------
        upper, lower = cfg.max_accel, -cfg.max_decel
        if decision.emergency:
            lower = -cfg.emergency_decel
        accel_sat = max(lower, min(upper, accel_raw))
        saturated = accel_sat != accel_raw

        # Commit the integral only when it is not driving further into
        # saturation, and never while the speed governor or an emergency has
        # taken authority away from the gap loop.
        winding_up = saturated and (
            (accel_raw > upper and gap_error > 0.0)
            or (accel_raw < lower and gap_error < 0.0)
        )
        if not (winding_up or speed_governed or decision.emergency):
            self._integral = integral_candidate
        else:
            i_term = cfg.ki * self._integral

        # --- jerk limiting --------------------------------------------------
        # Comfort KPI is jerk < 1 m/s^3. Emergency braking is exempt: a comfort
        # limit must never delay a safety response.
        jerk_limited = False
        # The limit is relaxed when the platoon is far out of formation.
        #
        # A jerk limit of 1 m/s^3 lets the command rise only 0.05 m/s^2 per
        # tick, so from a standstill it takes 1.5 s of pure ramping to reach
        # the acceleration limit. That is right for comfort at station-keeping
        # and wrong for recovery: measured live, a follower stopped 39 m behind
        # an 8 m target, with the vehicle ahead pulling away at 9 m/s, was
        # still ramping while the gap grew past 200 m. The gap loop was
        # correctly demanding +31 m/s^2; the limiter passed +0.05.
        #
        # Comfort is a passenger-ride criterion and only meaningful when the
        # vehicle is in formation. Recovery from a large error is a transient
        # the KPI window is not measuring, and refusing to recover is worse
        # than being briefly uncomfortable.
        # A COMMANDED gap change is not a recovery.
        #
        # CUTIN_RESPONSE and the degraded-headway widening deliberately move
        # the setpoint by tens of metres, which would otherwise look identical
        # to an unplanned divergence and relax the comfort limit exactly when
        # the manoeuvre should be comfortable. Recovery is for errors the
        # controller did not ask for, so a large error while the vehicle is
        # still moving in formation does not qualify -- only one paired with a
        # speed far below the vehicle ahead does.
        # Divergence is a SPEED condition, not a gap-error condition.
        #
        # Testing gap error alone fails at the moment it matters. Under a
        # constant-time-headway policy the target is `d0 + h*v`, so as the
        # follower slows the target shrinks with it and the error stays small.
        # Measured live: a follower stopped at 0.94 m/s behind a predecessor
        # doing 7.50 m/s had a gap error of +0.16 m -- nominally in formation,
        # actually diverging, and the comfort jerk limit kept the recovery
        # command ramping for 3.2 s while the gap grew past 50 m.
        #
        # The discriminator is whether the gap has ALREADY reached its target
        # while the follower is still much slower than the vehicle ahead. That
        # combination can only diverge further. Deliberately opening a gap
        # (cut-in response, degraded headway) is the opposite case: the target
        # jumps up and the gap is BELOW it, so the comfort limit correctly
        # continues to apply to the manoeuvre.
        # Modes that deliberately move the setpoint are excluded outright.
        #
        # Inferring this from geometry alone is fragile: during a cut-in
        # response the gap eventually reaches its raised target while the
        # follower is still slower than the vehicle ahead, which is
        # indistinguishable from divergence by measurement. The planner already
        # knows it commanded the change, so it is the authority. This keeps the
        # comfort limit binding through exactly the manoeuvres that should be
        # smooth, and is auditable from the telemetry's mode column.
        commanded_manoeuvre = decision.mode in _SETPOINT_CHANGING_MODES
        recovering = (
            rel.has_target
            and not commanded_manoeuvre
            and rel.predecessor_speed - ego.speed > cfg.recovery_speed_deficit_ms
            and gap_error > -cfg.recovery_gap_margin_m
        )
        if not decision.emergency and not recovering:
            max_delta = cfg.max_jerk * cfg.jerk_command_fraction * dt
            delta = accel_sat - self._last_accel_cmd
            if abs(delta) > max_delta:
                accel_sat = self._last_accel_cmd + math.copysign(max_delta, delta)
                jerk_limited = True
        elif recovering:
            # Still bounded, just far more permissively, so recovery cannot
            # become a step change either.
            max_delta = cfg.max_jerk * cfg.recovery_jerk_multiplier * dt
            delta = accel_sat - self._last_accel_cmd
            if abs(delta) > max_delta:
                accel_sat = self._last_accel_cmd + math.copysign(max_delta, delta)
                jerk_limited = True

        # --- output filtering ----------------------------------------------
        accel_cmd = self._low_pass(accel_sat, dt) if not decision.emergency else accel_sat
        self._last_accel_cmd = accel_cmd

        self._diagnostics = LongitudinalDiagnostics(
            gap_error=gap_error,
            error_rate=error_rate,
            p_term=p_term,
            i_term=i_term,
            d_term=d_term,
            ff_term=ff_term,
            accel_gap=accel_gap,
            accel_speed=accel_speed,
            accel_raw=accel_raw,
            accel_command=accel_cmd,
            speed_governed=speed_governed,
            saturated=saturated,
            jerk_limited=jerk_limited,
        )
        return accel_cmd

    # -- internals ---------------------------------------------------------- #
    def _low_pass(self, value: float, dt: float) -> float:
        """First-order low-pass on the acceleration command.

        Suppresses the high-frequency content that would otherwise reach the
        pedals as chatter. The corner sits well above the closed-loop
        bandwidth, so it does not affect tracking.
        """
        if self._filtered_accel is None:
            self._filtered_accel = value
            return value
        tau = 1.0 / (2.0 * math.pi * self._cfg.accel_filter_hz)
        alpha = dt / (tau + dt)
        self._filtered_accel += alpha * (value - self._filtered_accel)
        return self._filtered_accel

    # -- lifecycle ---------------------------------------------------------- #
    def reset(self) -> None:
        """Clear integrator and filter state between repetitions.

        Without this, integrator windup from repetition *n* biases repetition
        *n+1* and quietly corrupts the mean-and-CI statistics.
        """
        self._integral = 0.0
        self._last_accel_cmd = 0.0
        self._filtered_accel = None
        self._diagnostics = LongitudinalDiagnostics()

    def set_headway(self, headway: float) -> None:
        """Update the headway when the spacing policy switches (DEGRADED)."""
        self._headway = headway

    @property
    def diagnostics(self) -> LongitudinalDiagnostics:
        return self._diagnostics

    @property
    def integral(self) -> float:
        return self._integral

    def __repr__(self) -> str:  # pragma: no cover - diagnostic
        return (
            f"PIDLongitudinal(kp={self._cfg.kp}, ki={self._cfg.ki}, "
            f"kd={self._cfg.kd}, h={self._headway})"
        )
