"""Independent time-to-collision safety controller."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import math

from platoon.config.schema import SafetyConfig
from platoon.core.types import ControlCommand, EgoState, RelativeState
from platoon.telemetry.console import get_logger
from platoon.utils.hysteresis import Hysteresis

__all__ = ["PassthroughSafetyMonitor", "TTCSafetyMonitor", "build_safety_monitor"]

_log = get_logger(__name__)


@dataclass(frozen=True, slots=True)
class SafetyDiagnostics:
    ttc: float = float("inf")
    #: The simpler constant-closing-rate estimate, logged alongside so the
    #: warning the quadratic term buys is measurable rather than assumed.
    ttc_first_order: float = float("inf")
    gap: float = 0.0
    triggered: bool = False
    reason: str = ""
    consecutive_triggers: int = 0


class PassthroughSafetyMonitor:
    """Never intervenes. The "no governor" experimental condition."""

    def govern(
        self,
        command: ControlCommand,
        ego: EgoState,
        rel: RelativeState,
    ) -> Tuple[ControlCommand, bool]:
        return command, False

    @property
    def diagnostics(self) -> SafetyDiagnostics:
        return SafetyDiagnostics()

    @property
    def active(self) -> bool:
        return False

    def reset(self) -> None:
        """No internal state."""

    def __repr__(self) -> str:  # pragma: no cover - diagnostic
        return "PassthroughSafetyMonitor()"


class TTCSafetyMonitor:
    """Overrides with full braking when TTC or gap breaches a threshold."""

    def __init__(self, config: SafetyConfig, dt: float = 0.05) -> None:
        self._cfg = config
        #: Simulation timestep used for the hold and release durations.
        self._dt = float(dt)
        self._consecutive = 0
        self._diagnostics = SafetyDiagnostics()
        self._interventions = 0
        self._abort_recommended = False
        #: Brake authority currently asserted, in [0,1]. Ramped out rather
        #: than dropped, so the release is not itself a comfort event.
        self._authority = 0.0
        self._held_for = 0.0
        #: Gap guard, using the shared mechanism. Trips below ``min_gap_m`` and
        #: clears only once the gap has recovered past 1.5x it, so a gap
        #: hovering at the threshold cannot toggle the governor every tick.
        self._gap_guard = Hysteresis(
            enter=config.min_gap_m, exit_=config.min_gap_m * 1.5
        )

    @property
    def abort_recommended(self) -> bool:
        """Whether the gap has fallen past the point spacing control can recover."""
        return self._abort_recommended

    @staticmethod
    def time_to_collision(rel: RelativeState, ego_accel: float = 0.0) -> float:
        """Constant-deceleration TTC, seconds. ``inf`` when no impact occurs.

        Solves ``gap + v_rel*t + 0.5*a_rel*t^2 = 0`` for the smallest positive
        root, where ``v_rel`` is the range rate (negative closing) and
        ``a_rel`` is the predecessor's acceleration relative to the ego. Falls
        back to the first-order form when the quadratic term vanishes.
        """
        gap = max(rel.gap, 0.0)
        if not math.isfinite(gap):
            return math.inf
        v_rel = rel.range_rate
        # Relative acceleration is predecessor minus ego acceleration.  The
        # previous implementation used predecessor acceleration alone, which
        # became too pessimistic once both trucks were already braking.  With
        # radar alone predecessor acceleration is unknown, so retain the
        # documented constant-closing-rate fallback.
        a_rel = rel.predecessor_accel - ego_accel if rel.valid_v2v else 0.0

        if abs(a_rel) < 1e-6:
            if v_rel >= -1e-3:
                return math.inf
            return gap / (-v_rel)

        discriminant = v_rel * v_rel - 2.0 * a_rel * gap
        if discriminant < 0.0:
            # No real root: the closing motion reverses before contact.
            return math.inf
        root = math.sqrt(discriminant)
        candidates = [
            t for t in ((-v_rel - root) / a_rel, (-v_rel + root) / a_rel)
            if t > 1e-6
        ]
        return min(candidates) if candidates else math.inf

    def govern(
        self,
        command: ControlCommand,
        ego: EgoState,
        rel: RelativeState,
    ) -> Tuple[ControlCommand, bool]:
        # The abort boundary is a state-validity condition, not a braking
        # policy.  It must still be observed for passthrough/ablation runs
        # where ordinary intervention is intentionally disabled.
        if math.isfinite(rel.gap) and rel.gap < self._cfg.abort_gap_m:
            self._abort_recommended = True

        if not self._cfg.enabled:
            return command, False

        ttc = self.time_to_collision(rel, ego.accel)
        reason = ""
        if self._gap_guard.update(rel.gap):
            reason = f"gap {rel.gap:.2f} m below minimum {self._cfg.min_gap_m:.2f} m"
        elif ttc < self._cfg.ttc_threshold_s:
            reason = f"TTC {ttc:.2f} s below threshold {self._cfg.ttc_threshold_s:.2f} s"

        # Below abort_gap_m, ordinary spacing control is no longer trusted to
        # recover the platoon; the FSM handles dissolution.
        if reason:
            self._consecutive += 1
        else:
            self._consecutive = 0

        triggered = self._consecutive >= self._cfg.trigger_persistence_ticks
        self._diagnostics = SafetyDiagnostics(
            ttc=ttc,
            ttc_first_order=rel.time_to_collision(),
            gap=rel.gap,
            triggered=triggered,
            reason=reason,
            consecutive_triggers=self._consecutive,
        )

        # Once engaged, the intervention is held for a minimum time and then
        # ramped out. Releasing the moment TTC recovers is unstable -- TTC
        # recovers as soon as the brake takes effect, so the governor would
        # release, the threat would return, and it would re-engage: a
        # brake/release oscillation at the persistence period.
        dt = self._dt
        if triggered:
            self._authority = 1.0
            self._held_for = 0.0
            if self._interventions == 0:
                _log.warning("safety governor engaged: %s", reason)
            self._interventions += 1
        elif self._authority > 0.0:
            self._held_for += dt
            if self._held_for >= self._cfg.min_hold_s:
                self._authority = max(
                    0.0, self._authority - dt / self._cfg.release_s
                )

        if self._authority <= 0.0:
            return command, False

        # Steering is preserved: braking straight is safer than braking while
        # abandoning the lane. Throttle is suppressed for the whole
        # intervention, including the ramp-out, so the two never fight.
        return (
            ControlCommand(
                throttle=0.0,
                brake=max(command.brake, self._authority),
                steer=command.steer,
            ),
            True,
        )

    @property
    def diagnostics(self) -> SafetyDiagnostics:
        return self._diagnostics

    @property
    def active(self) -> bool:
        """Whether braking authority is currently being asserted."""
        return self._authority > 0.0

    @property
    def interventions(self) -> int:
        return self._interventions

    def reset(self) -> None:
        self._consecutive = 0
        self._interventions = 0
        self._abort_recommended = False
        #: Brake authority currently asserted, in [0,1]. Ramped out rather
        #: than dropped, so the release is not itself a comfort event.
        self._authority = 0.0
        self._held_for = 0.0
        self._gap_guard.reset()
        self._diagnostics = SafetyDiagnostics()

    def __repr__(self) -> str:  # pragma: no cover - diagnostic
        return (
            f"TTCSafetyMonitor(ttc<{self._cfg.ttc_threshold_s} s, "
            f"gap<{self._cfg.min_gap_m} m)"
        )


def build_safety_monitor(kind: str, config: SafetyConfig, dt: float = 0.05):
    """Construct the configured governor.

    ``dt`` is the simulation timestep, needed so the intervention hold and
    release ramp are measured in seconds rather than in ticks-assumed-to-be-50ms.
    """
    if kind == "ttc":
        return TTCSafetyMonitor(config, dt)
    if kind == "passthrough":
        return PassthroughSafetyMonitor()
    raise ValueError(f"unknown safety monitor {kind!r}")
