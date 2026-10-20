"""Behaviour planning.

Phase 1 provides :class:`FixedModePlanner`: it always reports
``PLATOON_FOLLOW`` and simply converts the spacing policy and cruise target
into a :class:`Decision`. Phase 5 replaces it with the full finite-state
machine.

This is not a placeholder to be deleted later. Routing Phase 1 through the
:class:`platoon.core.interfaces.BehaviorPlanner` interface from the start means
the controller never reads the spacing policy directly, so the FSM drops in
without touching a line of control code. It also survives as the Phase 6
control condition -- "no tactical logic" -- against which the FSM's
contribution is measured.
"""

from __future__ import annotations

from platoon.config.schema import SpacingConfig
from platoon.control.spacing import build_spacing_policy
from platoon.core.enums import BehaviorMode, CommQuality
from typing import Optional

from platoon.core.types import CommStatus, Decision, EgoState, RelativeState
from platoon.telemetry.console import get_logger

_log = get_logger(__name__)

__all__ = ["FixedModePlanner", "CommAwarePlanner"]


class FixedModePlanner:
    """Emits a constant-mode decision from the spacing policy and cruise target.

    Satisfies :class:`platoon.core.interfaces.BehaviorPlanner`.
    """

    def __init__(self, spacing_policy, target_speed: float) -> None:
        """
        Args:
            spacing_policy: Any :class:`~platoon.core.interfaces.SpacingPolicy`.
            target_speed: Cruise speed the speed governor tracks, m/s.
        """
        self._policy = spacing_policy
        self._target_speed = target_speed

    def decide(
        self,
        ego: EgoState,
        rel: RelativeState,
        comm: CommStatus,
    ) -> Decision:
        # The desired gap is evaluated at the *ego's* speed, not the
        # predecessor's. That is what makes the policy a property of this
        # vehicle's own state and therefore analysable for string stability.
        target_gap = self._policy.desired_gap(ego.speed)
        return Decision(
            t=ego.t,
            mode=BehaviorMode.PLATOON_FOLLOW,
            target_gap=target_gap,
            target_speed=self._target_speed,
            emergency=False,
            reason="fixed_mode",
        )

    @property
    def target_speed(self) -> float:
        return self._target_speed

    def set_target_speed(self, speed: float) -> None:
        self._target_speed = max(0.0, speed)

    def reset(self) -> None:
        """No internal state; present so the planner satisfies ``Resettable``."""

    def __repr__(self) -> str:  # pragma: no cover - diagnostic
        return f"FixedModePlanner(policy={self._policy!r}, v*={self._target_speed:.1f})"


class CommAwarePlanner:
    """Switches between cooperative and degraded spacing on link health.

    The first component whose decision depends on the communication link, and
    the reason the spacing policy was separated from the controller in Phase 1.

    Losing V2V removes the predecessor-acceleration feedforward, and a
    controller without that term is not string stable at 0.6 s headway. The
    correct response is not to keep following at the same distance and hope,
    but to **widen the gap** until the sensor-only controller is stable again --
    which is exactly what ``spacing.degraded_time_headway_s`` encodes.

    Two details make the switch usable rather than merely correct.

    **Hysteresis in time, not in a threshold.** Toggling the headway on every
    momentary dropout would command a metres-scale setpoint change at the
    dropout rate, which the vehicle would chase with visible acceleration. The
    planner therefore requires the link to be lost for ``degrade_after_s``
    before widening, and healthy for ``recover_after_s`` before closing back
    up. The recovery delay is deliberately the longer of the two: reopening the
    gap is cheap and safe, closing it is neither.

    **The transition is rate limited by the spacing policy itself**, not by a
    separate mechanism. Because the target gap is a continuous function of the
    current headway, ramping the headway between the two values produces a
    smooth setpoint the existing controller already handles, with no special
    case in the control law.
    """

    def __init__(
        self,
        spacing_config: SpacingConfig,
        target_speed: float,
        degrade_after_s: float = 0.5,
        recover_after_s: float = 3.0,
        gap_transition_rate: float = 1.0,
    ) -> None:
        """
        Args:
            spacing_config: Supplies both the nominal and degraded headways.
            target_speed: Cruise speed for the speed governor, m/s.
            degrade_after_s: Sustained link loss before widening.
            recover_after_s: Sustained link health before closing back up.
            gap_transition_rate: Maximum rate of change of the commanded
                *gap*, m/s. Expressed in gap units rather than headway units
                because that is what the follower's authority constrains: to
                open the gap at r m/s it must hold an r m/s speed deficit, and
                a comfort-limited vehicle cannot establish an arbitrary one.
        """
        self._config = spacing_config
        self._nominal = build_spacing_policy(spacing_config, degraded=False)
        self._degraded = build_spacing_policy(spacing_config, degraded=True)
        self._target_speed = target_speed
        self._degrade_after = degrade_after_s
        self._recover_after = recover_after_s
        self._gap_rate = gap_transition_rate

        self._headway = self._nominal.headway
        self._degraded_mode = False
        self._lost_since: Optional[float] = None
        self._healthy_since: Optional[float] = None
        self._transitions = 0
        self._last_time: Optional[float] = None

    def decide(
        self,
        ego: EgoState,
        rel: RelativeState,
        comm: CommStatus,
    ) -> Decision:
        now = ego.t
        dt = 0.0 if self._last_time is None else max(0.0, now - self._last_time)
        self._last_time = now

        self._update_mode(now, comm)
        self._ramp_headway(dt, ego.speed)

        # Evaluated at the ego's own speed, which is what keeps the policy a
        # property of this vehicle and therefore analysable for string
        # stability.
        target_gap = self._config.standstill_gap_m + self._headway * max(ego.speed, 0.0)
        target_gap = min(
            max(target_gap, self._config.min_gap_m), self._config.max_gap_m
        )

        mode = (
            BehaviorMode.DEGRADED if self._degraded_mode
            else BehaviorMode.PLATOON_FOLLOW
        )
        return Decision(
            t=now,
            mode=mode,
            target_gap=target_gap,
            target_speed=self._target_speed,
            emergency=False,
            reason=f"{comm.quality}:h={self._headway:.2f}",
        )

    def _update_mode(self, now: float, comm: CommStatus) -> None:
        """Apply the asymmetric dwell times to the link-health signal."""
        # DEGRADED quality still carries usable data, so only a genuine LOST
        # forces the fallback. Treating staleness as loss would widen the gap
        # every time a single message was late.
        healthy = comm.quality is not CommQuality.LOST

        if healthy:
            self._lost_since = None
            if self._healthy_since is None:
                self._healthy_since = now
            if (
                self._degraded_mode
                and now - self._healthy_since >= self._recover_after
            ):
                self._degraded_mode = False
                self._transitions += 1
                _log.info("V2V recovered; closing back to the cooperative headway")
        else:
            self._healthy_since = None
            if self._lost_since is None:
                self._lost_since = now
            if (
                not self._degraded_mode
                and now - self._lost_since >= self._degrade_after
            ):
                self._degraded_mode = True
                self._transitions += 1
                _log.warning(
                    "V2V lost for %.2f s; widening to the degraded headway "
                    "(%.2f s) -- sensor-only control is not string stable at "
                    "the cooperative headway",
                    now - self._lost_since, self._degraded.headway,
                )

    def _ramp_headway(self, dt: float, speed: float) -> None:
        """Move the headway so the commanded GAP changes at a bounded rate.

        The gap contributed by the headway is ``h * v``, so a gap rate of
        ``r`` corresponds to a headway rate of ``r / v``. Converting here keeps
        the configured limit meaningful at every speed; at low speed the
        headway may change quickly because the resulting gap change is small.
        """
        target = self._degraded.headway if self._degraded_mode else self._nominal.headway
        if dt <= 0.0:
            return
        delta = target - self._headway
        # Below walking pace the conversion diverges, and a gap-rate limit is
        # meaningless anyway because h*v is near zero; step to the target.
        if speed < 1.0:
            self._headway = target
            return
        limit = (self._gap_rate / speed) * dt
        self._headway += max(-limit, min(limit, delta))

    # -- accessors ---------------------------------------------------------- #
    @property
    def headway(self) -> float:
        """The headway currently commanded, mid-ramp included."""
        return self._headway

    @property
    def degraded(self) -> bool:
        return self._degraded_mode

    @property
    def transitions(self) -> int:
        return self._transitions

    @property
    def target_speed(self) -> float:
        return self._target_speed

    def reset(self) -> None:
        self._headway = self._nominal.headway
        self._degraded_mode = False
        self._lost_since = None
        self._healthy_since = None
        self._transitions = 0
        self._last_time = None

    def __repr__(self) -> str:  # pragma: no cover - diagnostic
        return (
            f"CommAwarePlanner(h={self._headway:.2f}s, "
            f"degraded={self._degraded_mode})"
        )
