"""CACC longitudinal control.

The controller adds ``kff * predecessor_acceleration`` to the PID output when
fresh V2V data is available. The feedforward is filtered and the combined
command passes through the acceleration and jerk limits.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

from platoon.config.schema import LongitudinalConfig
from platoon.core.types import Decision, EgoState, RelativeState
from platoon.control.longitudinal import (
    LongitudinalDiagnostics,
    PIDLongitudinalController,
)
from platoon.telemetry.console import get_logger

__all__ = ["CACCLongitudinalController", "build_longitudinal_controller"]

_log = get_logger(__name__)


class CACCLongitudinalController:
    """PID gap regulation plus a predecessor-acceleration feedforward."""

    def __init__(
        self,
        config: LongitudinalConfig,
        headway: float = 0.0,
    ) -> None:
        # The feedback controller is constructed with zero feedforward: this
        # class owns the feedforward term so it can gate and ramp it on link
        # health, which the inner controller has no visibility of.
        self._pid = PIDLongitudinalController(
            config, headway=headway, feedforward_gain=0.0
        )
        self._cfg = config
        self._kff_target = config.kff
        #: Effective gain, ramped rather than switched (see module docstring).
        self._kff_effective = 0.0
        self._diagnostics = LongitudinalDiagnostics()
        self._ff_term = 0.0
        #: Filtered predecessor acceleration (see ``_filter_accel``).
        self._filtered_pred_accel: Optional[float] = None
        #: Previous total command, for the jerk limit on the combined output.
        self._last_command = 0.0
        #: JOIN and ABORT are independent sensor-only following.  Keeping this
        #: separate from link validity makes disengagement an explicit control
        #: decision rather than pretending packets disappeared.
        self._cooperation_enabled = True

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

        # The feedforward is enabled only when V2V actually contributed to this
        # estimate. Radar-derived predecessor acceleration does not exist, and
        # ground-truth acceleration would flatter the result, so gating on the
        # provenance flag is the only honest test.
        target = self._kff_target if self._cooperation_enabled and rel.valid_v2v else 0.0
        self._ramp_gain(target, dt)

        feedback = self._pid.compute(ego, rel, decision, dt)

        # The feedforward acts on the predecessor's acceleration directly.
        predecessor_accel = self._filter_accel(rel.predecessor_accel, dt)
        self._ff_term = self._kff_effective * predecessor_accel
        total = feedback + self._ff_term

        upper = self._cfg.max_accel
        lower = -(self._cfg.emergency_decel if decision.emergency else self._cfg.max_decel)
        command = max(lower, min(upper, total))

        # Limit jerk after adding feedforward; otherwise the CACC term bypasses
        # the PID limiter. Strong braking is exempt so a comfort constraint
        # cannot delay a safety response before the FSM changes mode.
        urgent = decision.emergency or total < -self._cfg.max_accel
        jerk_limited = False
        if not urgent:
            max_delta = (
                self._cfg.max_jerk * self._cfg.jerk_command_fraction * dt
            )
            delta = command - self._last_command
            if abs(delta) > max_delta:
                command = self._last_command + math.copysign(max_delta, delta)
                jerk_limited = True
        self._last_command = command

        inner = self._pid.diagnostics
        self._diagnostics = LongitudinalDiagnostics(
            gap_error=inner.gap_error,
            error_rate=inner.error_rate,
            p_term=inner.p_term,
            i_term=inner.i_term,
            d_term=inner.d_term,
            ff_term=self._ff_term,
            accel_gap=inner.accel_gap,
            accel_speed=inner.accel_speed,
            accel_raw=total,
            accel_command=command,
            urgent=urgent,
            speed_governed=inner.speed_governed,
            saturated=command != total,
            jerk_limited=inner.jerk_limited or jerk_limited,
        )
        return command

    # internals
    def _filter_accel(self, accel: float, dt: float) -> float:
        """Low-pass the transmitted acceleration before feeding it forward."""
        if self._filtered_pred_accel is None:
            self._filtered_pred_accel = accel
            return accel
        tau = 1.0 / (2.0 * math.pi * self._cfg.kff_filter_hz)
        alpha = dt / (tau + dt)
        self._filtered_pred_accel += alpha * (accel - self._filtered_pred_accel)
        return self._filtered_pred_accel

    def _ramp_gain(self, target: float, dt: float) -> None:
        """Move the effective feedforward gain towards its target."""
        tau = self._cfg.kff_ramp_s
        if tau <= 0.0:
            self._kff_effective = target
            return
        alpha = dt / (tau + dt)
        self._kff_effective += alpha * (target - self._kff_effective)

    # accessors
    @property
    def diagnostics(self) -> LongitudinalDiagnostics:
        return self._diagnostics

    @property
    def feedforward_gain(self) -> float:
        """Effective gain currently applied, mid-ramp included."""
        return self._kff_effective

    @property
    def feedforward_term(self) -> float:
        """Last feedforward contribution, m/s^2."""
        return self._ff_term

    @property
    def integral(self) -> float:
        return self._pid.integral

    def set_headway(self, headway: float) -> None:
        self._pid.set_headway(headway)

    def set_cooperation_enabled(self, enabled: bool) -> None:
        """Enable CACC feedforward; disabling ramps cleanly to sensor-only ACC."""
        self._cooperation_enabled = bool(enabled)

    def reset(self) -> None:
        self._pid.reset()
        self._kff_effective = 0.0
        self._ff_term = 0.0
        self._filtered_pred_accel = None
        self._last_command = 0.0
        self._cooperation_enabled = True
        self._diagnostics = LongitudinalDiagnostics()

    def __repr__(self) -> str:  # pragma: no cover - diagnostic
        return (
            f"CACCLongitudinal(kp={self._cfg.kp}, kd={self._cfg.kd}, "
            f"kff={self._kff_target})"
        )


def build_longitudinal_controller(
    config: LongitudinalConfig, headway: float = 0.0
):
    """Construct the configured longitudinal controller."""
    if config.controller == "cacc":
        return CACCLongitudinalController(config, headway=headway)
    if config.controller == "pid":
        return PIDLongitudinalController(config, headway=headway, feedforward_gain=0.0)
    raise ValueError(f"unknown longitudinal controller {config.controller!r}")
