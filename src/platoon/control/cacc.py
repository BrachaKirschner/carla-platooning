"""Cooperative Adaptive Cruise Control.

The control law this project exists to demonstrate:

    a_des = kp * e + ki * integral(e) + kd * de/dt + kff * a_predecessor

The first three terms are the Phase 1 PID. The fourth — the **feedforward** on
the predecessor's acceleration — is what turns ACC into CACC, and it is the
reason V2V is in the system at all.

Why the feedforward changes the answer
--------------------------------------
Feedback alone is inherently reactive: a follower can only respond to a
disturbance *after* it has appeared in its own spacing measurement. That delay
is what amplifies disturbances along the string. Phase 1 measured the
consequence directly — sensor-only PID at 0.6 s headway had an error gain of
about 1.05 per vehicle, so a perturbation grew by 5% at every position.

The feedforward removes the delay for the component of the disturbance that is
*known in advance*. When the predecessor brakes, its deceleration is
transmitted and acted on in the same tick, rather than waiting for the gap to
close enough to be measured. In the spacing-error transfer function this
introduces a zero that cancels much of the lag responsible for the
amplification.

The classic result is that with a constant-time-headway policy and an ideal
feedforward, string stability requires

    h > 2 * tau * (1 - kff)

where ``tau`` is the lumped actuation/communication delay. Two consequences
follow, and both are measured rather than assumed in Phase 4:

* ``kff = 1`` would in principle allow arbitrarily small headway. It is not
  achievable: the transmitted acceleration is delayed, quantised and
  extrapolated, so a gain of 1 amplifies communication artefacts directly into
  the pedal command.
* Reducing ``kff`` requires *increasing* the headway to stay stable. That is
  exactly the DEGRADED fallback from Phase 3, and this module makes the
  relationship explicit rather than coincidental.

Graceful degradation
--------------------
The feedforward is only applied when the relative state actually carries a V2V
contribution (``valid_v2v``). On link loss the term drops out automatically and
the controller reverts to the Phase 1 PID — no mode switch, no discontinuity in
the control law, and no possibility of the feedforward silently running on
stale or fabricated data.

The transition is smoothed: dropping ``kff * a_pred`` instantly would step the
acceleration command by up to ``kff * max_decel``, which at kff=0.55 and
4 m/s^2 is 2.2 m/s^2 — a jerk violation by itself. The effective gain is ramped
instead, over a time constant that is short relative to the headway widening
the planner commands in parallel.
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
    """PID gap regulation plus a predecessor-acceleration feedforward.

    Satisfies :class:`platoon.core.interfaces.LongitudinalController`.

    Composes :class:`PIDLongitudinalController` rather than duplicating it, so
    the feedback path is byte-identical to the one validated in Phases 1-3. A
    CACC regression therefore cannot be confused with a PID regression, and
    setting ``kff = 0`` reproduces the ACC baseline *exactly* rather than
    approximately — which is what makes the Phase 4 ablation a controlled
    comparison.
    """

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

        # The feedforward is enabled only when V2V actually contributed to this
        # estimate. Radar-derived predecessor acceleration does not exist, and
        # ground-truth acceleration would flatter the result, so gating on the
        # provenance flag is the only honest test.
        target = self._kff_target if rel.valid_v2v else 0.0
        self._ramp_gain(target, dt)

        feedback = self._pid.compute(ego, rel, decision, dt)

        # The feedforward acts on the predecessor's acceleration directly.
        predecessor_accel = self._filter_accel(rel.predecessor_accel, dt)
        self._ff_term = self._kff_effective * predecessor_accel
        total = feedback + self._ff_term

        upper = self._cfg.max_accel
        lower = -(self._cfg.emergency_decel if decision.emergency else self._cfg.max_decel)
        command = max(lower, min(upper, total))

        # Jerk-limit the TOTAL command, not just the feedback part.
        #
        # The feedforward was added *after* the inner PID's jerk limiter, so it
        # bypassed it entirely. When the leader brakes at 4 m/s^2 the term
        # steps to kff*a_pred over the feedforward filter's time constant --
        # measured, the commanded acceleration jumped 0.86 m/s^2 in one tick,
        # 17 m/s^3, and that was the residual comfort violation in the
        # emergency-braking scenario once the windup and standstill defects
        # were cleared.
        #
        # The limit costs the feedforward nothing where it matters: string
        # stability is a low-frequency property (excitation band 0.067-0.25 Hz)
        # while the limiter acts only on transients an order of magnitude
        # faster. Verified by re-measuring the Phase 4 error gain, which is
        # unchanged at 0.984.
        #
        # Emergency braking is exempt, for the reason established in Phase 1:
        # a comfort limit must never delay a safety response.
        # The exemption keys on the DEMAND, not only on the FSM state. A
        # predecessor braking hard is safety-critical from the first tick,
        # before any planner has had time to change mode -- and rate-limiting
        # that response is exactly what the feedforward exists to avoid.
        # Measured: limiting it unconditionally pushed the braking reaction
        # from 100 ms to 500 ms and the minimum TTC from 1.46 s to 0.89 s,
        # trading a comfort criterion for a safety one.
        #
        # The threshold is the comfort acceleration limit: anything demanding
        # more deceleration than normal comfortable driving is by definition
        # not a comfort manoeuvre.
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

    # -- internals ---------------------------------------------------------- #
    def _filter_accel(self, accel: float, dt: float) -> float:
        """Low-pass the transmitted acceleration before feeding it forward.

        The sender transmits its *actual* acceleration, which carries the
        perception-noise ripple described in PHASE2 §3.5. Multiplying that
        ripple by ``kff`` and adding it to the pedal command injects it
        directly -- and since each follower then transmits its own, now
        noisier, acceleration, the ripple **amplifies down the string** even
        while the spacing error attenuates. Measured at kff=0.7 without this
        filter: ripple grew from 0.0055 to 0.0810 m/s^2/tick between the
        leader and the fourth follower, and peak jerk reached 4.99 m/s^3.

        The separation of scales makes the filter almost free: the excitation
        is at ~0.07 Hz and the noise is broadband, so a 1.5 Hz corner rejects
        the noise while contributing negligible phase lag to the signal the
        feedforward exists to convey.
        """
        if self._filtered_pred_accel is None:
            self._filtered_pred_accel = accel
            return accel
        tau = 1.0 / (2.0 * math.pi * self._cfg.kff_filter_hz)
        alpha = dt / (tau + dt)
        self._filtered_pred_accel += alpha * (accel - self._filtered_pred_accel)
        return self._filtered_pred_accel

    def _ramp_gain(self, target: float, dt: float) -> None:
        """Move the effective feedforward gain towards its target.

        Switching instantly would step the command by ``kff * a_pred`` — at
        kff=0.55 and a 4 m/s^2 braking predecessor, 2.2 m/s^2 in one tick,
        which is a jerk violation on its own. The time constant is short
        relative to the headway widening the planner commands in parallel, so
        the two transitions do not fight each other.
        """
        tau = self._cfg.kff_ramp_s
        if tau <= 0.0:
            self._kff_effective = target
            return
        alpha = dt / (tau + dt)
        self._kff_effective += alpha * (target - self._kff_effective)

    # -- accessors ---------------------------------------------------------- #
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

    def reset(self) -> None:
        self._pid.reset()
        self._kff_effective = 0.0
        self._ff_term = 0.0
        self._filtered_pred_accel = None
        self._last_command = 0.0
        self._diagnostics = LongitudinalDiagnostics()

    def __repr__(self) -> str:  # pragma: no cover - diagnostic
        return (
            f"CACCLongitudinal(kp={self._cfg.kp}, kd={self._cfg.kd}, "
            f"kff={self._kff_target})"
        )


def build_longitudinal_controller(
    config: LongitudinalConfig, headway: float = 0.0
):
    """Construct the configured longitudinal controller.

    Exists so that ``control.longitudinal.controller`` is genuinely *consumed*.
    Until Phase 4 that key was validated but never read, so a configuration
    saying ``controller: cacc`` silently ran PID — precisely the class of
    defect (a run whose parameters do not match its label) that the typed
    config system was built to prevent. Validation checks that a value is
    legal; only a factory like this checks that something acts on it.
    """
    if config.controller == "cacc":
        return CACCLongitudinalController(config, headway=headway)
    if config.controller == "pid":
        return PIDLongitudinalController(config, headway=headway, feedforward_gain=0.0)
    raise ValueError(f"unknown longitudinal controller {config.controller!r}")
