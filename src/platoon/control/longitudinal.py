"""PID longitudinal control for predecessor following. The controller works in acceleration
units and includes anti-windup, speed limiting, output filtering, and jerk limiting.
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
    """Terms from the latest control calculation, used in telemetry."""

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
        """Args: config: Gains and actuator limits. headway: Spacing-policy time headway, used for the exact error derivative. Zero for a constant-distance policy. feedforward_gain: Predecessor-acceleration feedforward. Zero in Gap control -- the term requires V2V, which does not exist yet, so using ground-truth predecessor acceleration here would make the baseline unachievable in practice and flatter the comparison.
        """
        self._cfg = config
        self._headway = headway
        self._kff = feedforward_gain

        self._integral = 0.0
        self._last_accel_cmd = 0.0
        self._filtered_accel: Optional[float] = None
        self._diagnostics = LongitudinalDiagnostics()

    # interface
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

        # gap control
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

        # speed governor
        accel_speed = cfg.speed_kp * (decision.target_speed - ego.speed)
        if not rel.has_target:
            # An unassociated target is unknown space, not an empty road. Keep
            # the current speed (or slow toward the limit), but never accelerate
            # until ranging has reacquired a vehicle ahead.
            accel_speed = min(0.0, accel_speed)

        # ACC arbitration: whichever demand is more conservative wins.
        speed_governed = accel_speed < accel_gap
        accel_raw = min(accel_gap, accel_speed)

        # emergency override
        if decision.emergency:
            accel_raw = -cfg.emergency_decel

        # saturation, with anti-windup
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

        # jerk limiting
        # Comfort KPI is jerk < 1 m/s^3. Emergency braking is exempt: a comfort
        # limit must never delay a safety response.
        jerk_limited = False
        # A follower that is far behind and much slower than its predecessor
        # gets a larger recovery limit; the normal comfort ramp is too slow to
        # regain formation from rest. Planner-requested gap changes remain
        # comfort-limited and therefore do not count as recovery.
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

        # output filtering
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

    # internals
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

    # lifecycle
    def reset(self) -> None:
        """Clear integrator and filter state between repetitions."""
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
