"""Finite-state tactical behaviour planner."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Tuple

from platoon.config.schema import PlatoonConfig, SpacingConfig, V2VConfig
from platoon.control.spacing import build_spacing_policy
from platoon.core.enums import BehaviorMode, CommQuality
from platoon.core.types import CommStatus, Decision, EgoState, RelativeState
from platoon.telemetry.console import get_logger
from platoon.utils.hysteresis import DwellLatch, Hysteresis

__all__ = ["BehaviorStateMachine", "FSMContext", "TransitionRecord"]

_log = get_logger(__name__)


@dataclass
class FSMContext:
    """Everything the guards need beyond the per-tick state.

    Passed explicitly rather than read from the machine's own attributes, so a
    guard cannot accidentally depend on state a previous guard has changed.
    """

    #: Set by the perception layer when the tracked target's identity changes.
    target_changed: bool = False
    #: Radar/V2V gap disagreement, metres. Large means the radar is tracking
    #: something other than the V2V predecessor -- the cut-in signature.
    cross_check_residual: float = 0.0
    #: True once this vehicle has reached platoon spacing at least once.
    joined: bool = False
    #: Externally commanded platoon dissolution.
    abort_requested: bool = False
    #: The independent safety governor is braking. Its transient range
    #: residuals are not evidence that another vehicle entered the gap.
    safety_override_active: bool = False
    #: Simulation time, so guards can reason about durations.
    now: float = 0.0
    #: Ego vehicle length, metres. Used to scale the cut-in threshold so it
    #: means the same thing whichever asset the platoon uses.
    vehicle_length: float = 8.0


@dataclass(frozen=True, slots=True)
class TransitionRecord:
    """One state change for the event log and experiment analysis."""

    t: float
    from_mode: BehaviorMode
    to_mode: BehaviorMode
    reason: str


@dataclass
class _StateSpec:
    """Static properties of one behaviour mode."""

    #: Time headway multiplier applied to the nominal spacing policy.
    headway_scale: float = 1.0
    #: Additive standstill-gap offset, metres.
    gap_offset: float = 0.0
    #: Fraction of the cruise set speed permitted in this state.
    speed_scale: float = 1.0
    #: Minimum time the machine must remain here before leaving, seconds.
    min_dwell_s: float = 0.0
    emergency: bool = False


class BehaviorStateMachine:
    """Tactical FSM emitting spacing and speed targets.

    Satisfies :class:`platoon.core.interfaces.BehaviorPlanner`.
    """

    #: Spacing, speed and dwell settings for each mode.
    _SPECS: Dict[BehaviorMode, _StateSpec] = {
        # Approaching the platoon: a wide gap and a modest speed advantage,
        # because a vehicle that is not yet a member has no cooperative
        # information about the one ahead.
        BehaviorMode.JOIN: _StateSpec(
            # Keep a modest non-cooperative margin while approaching.  The
            # former 1.6x target was 24 m at 60 km/h, followed immediately by
            # an 18 m cooperative target; that staged 6 m setpoint change
            # excited the heavy-truck drivetrain and made formation depend on
            # the phase at which weather changed.  A 1.2x envelope retains a
            # safety margin without creating a second manoeuvre after JOIN.
            headway_scale=1.2, min_dwell_s=1.0
        ),
        BehaviorMode.PLATOON_FOLLOW: _StateSpec(min_dwell_s=1.0),
        # Recovering an opened gap: same target, more speed authority.
        # A two-percent speed advantage closes ordinary formation errors
        # without storing enough kinetic energy to overshoot the target.  The
        # former ten-percent cap was 8 km/h at motorway speed; the Cola truck
        # crossed the complete safe gap before its drivetrain responded to the
        # braking command.
        BehaviorMode.GAP_CLOSING: _StateSpec(speed_scale=1.02, min_dwell_s=1.0),
        # Open the gap before a possible cut-in.
        BehaviorMode.GAP_OPENING: _StateSpec(
            headway_scale=1.5, speed_scale=0.95, min_dwell_s=2.0
        ),
        # A foreign vehicle has taken the gap. Open up hard: the new
        # predecessor's behaviour is entirely unknown and uncooperative.
        BehaviorMode.CUTIN_RESPONSE: _StateSpec(
            headway_scale=1.8, gap_offset=4.0, speed_scale=0.90, min_dwell_s=3.0
        ),
        # Sensor-only following. The widened headway is what buys back the
        # string stability previously provided by acceleration feedforward.
        BehaviorMode.DEGRADED: _StateSpec(min_dwell_s=1.0),
        BehaviorMode.EMERGENCY_BRAKE: _StateSpec(
            speed_scale=0.0, min_dwell_s=1.0, emergency=True
        ),
        # Platooning abandoned: revert to an ordinary large following distance.
        BehaviorMode.ABORT: _StateSpec(
            min_dwell_s=5.0
        ),
        BehaviorMode.STANDSTILL: _StateSpec(speed_scale=0.0, min_dwell_s=1.0),
    }

    def __init__(
        self,
        spacing_config: SpacingConfig,
        platoon_config: PlatoonConfig,
        v2v_config: V2VConfig,
        target_speed: float,
        initial_mode: BehaviorMode = BehaviorMode.PLATOON_FOLLOW,
    ) -> None:
        self._spacing_cfg = spacing_config
        self._platoon_cfg = platoon_config
        self._v2v_cfg = v2v_config
        self._target_speed = target_speed
        self._initial_mode = initial_mode

        self._nominal = build_spacing_policy(spacing_config, degraded=False)
        self._degraded = build_spacing_policy(spacing_config, degraded=True)

        self._mode = initial_mode
        self._entered_at: Optional[float] = None
        self._transitions: List[TransitionRecord] = []
        #: Commanded headway, ramped so the gap setpoint never steps.
        self._headway = self._nominal.headway
        self._last_time: Optional[float] = None
        #: Consecutive ticks the link has been lost, for the DEGRADED guard.
        # Dwell and hysteresis prevent rapid state changes.
        self._link_lost = DwellLatch(
            engage_after=v2v_config.degrade_after_s,
            release_after=v2v_config.recover_after_s,
        )
        self._no_target = DwellLatch(engage_after=self._NO_TARGET_ABORT_S)
        self._emergency = Hysteresis(
            enter=self._EMERGENCY_TTC,
            exit_=self._EMERGENCY_TTC * self._EMERGENCY_EXIT_RATIO,
        )
        self._target_gap: Optional[float] = None

    # interface
    def decide(
        self,
        ego: EgoState,
        rel: RelativeState,
        comm: CommStatus,
        context: Optional[FSMContext] = None,
    ) -> Decision:
        context = context or FSMContext(now=ego.t)
        context.now = ego.t
        now = ego.t
        dt = 0.0 if self._last_time is None else max(0.0, now - self._last_time)
        self._last_time = now
        if self._entered_at is None:
            self._entered_at = now

        self._track_link_health(now, comm)

        target_mode, reason = self._select(ego, rel, comm, context)
        if target_mode is not self._mode and self._dwell_elapsed(now):
            self._transition(now, target_mode, reason)

        return self._build_decision(ego, rel, dt, reason)

    # transition logic
    def _select(
        self,
        ego: EgoState,
        rel: RelativeState,
        comm: CommStatus,
        context: FSMContext,
    ) -> Tuple[BehaviorMode, str]:
        """Choose the target mode. Pure: no state is mutated here.

        Guards are evaluated in strict priority order, so simultaneous
        conditions resolve deterministically rather than by whichever happened
        to be checked first.
        """
        # 1. Abort outranks everything except an in-progress emergency stop.
        if context.abort_requested:
            return BehaviorMode.ABORT, "abort requested"

        # 2. Emergency braking.
        if rel.has_target:
            ttc = rel.time_to_collision()
            if self._emergency.update(ttc):
                return BehaviorMode.EMERGENCY_BRAKE, f"TTC {ttc:.2f}s"

        # 3. Standstill: hold rather than creep.
        if ego.speed < 0.3 and rel.has_target and rel.predecessor_speed < 0.3:
            return BehaviorMode.STANDSTILL, "platoon stopped"

        # 4. Cut-in. Checked before the comms guard because a cut-in is a
        #    change of *target*, and continuing to regulate against the old one
        #    is more dangerous than losing the feedforward.
        if self._cutin_detected(rel, context):
            return BehaviorMode.CUTIN_RESPONSE, "foreign vehicle in the gap"

        # 5. Abort only after a sustained target loss.
        if self._no_target.update(not rel.has_target, context.now):
            return BehaviorMode.ABORT, "no target tracked"
        if not rel.has_target:
            return self._mode, "target momentarily lost"

        # 6. Communication health.
        if self._link_lost_for(self._v2v_cfg.degrade_after_s):
            return BehaviorMode.DEGRADED, f"V2V {comm.quality}"

        # 7. Complete JOIN after the wider formation gap has settled.
        target_gap = self._target_gap_for(BehaviorMode.PLATOON_FOLLOW, ego.speed)
        if not context.joined:
            join_gap = self._target_gap_for(BehaviorMode.JOIN, ego.speed)
            if abs(rel.gap - join_gap) > 2.0 or abs(rel.range_rate) > 0.75:
                return BehaviorMode.JOIN, "approaching the platoon"
            return BehaviorMode.PLATOON_FOLLOW, "stable formation spacing reached"

        # Hysteresis, for the third time in this machine and for the same
        # reason: a single threshold on a quantity the state itself acts to
        # change produces oscillation. GAP_CLOSING reduces the gap, so exiting
        # at the entry threshold puts the machine straight back below it.
        # Entry at 1.8x target, exit only once inside 1.2x.
        entry, exit_ = target_gap * 1.8, target_gap * 1.2
        if self._mode is BehaviorMode.GAP_CLOSING:
            if rel.gap > exit_:
                return BehaviorMode.GAP_CLOSING, f"closing from {rel.gap:.1f}m"
        elif rel.gap > entry:
            return BehaviorMode.GAP_CLOSING, f"gap {rel.gap:.1f}m above target"

        return BehaviorMode.PLATOON_FOLLOW, "nominal"

    def _cutin_detected(self, rel: RelativeState, context: FSMContext) -> bool:
        """Whether a foreign vehicle has taken the gap."""
        if context.safety_override_active:
            return False
        if context.target_changed:
            return True
        # The threshold scales with the vehicle, because what it detects is
        # "a vehicle has come between us": the radar gap being shorter than the
        # V2V-derived gap by an appreciable fraction of a vehicle length.
        #
        # A fixed 2 m was 24% of a firetruck but 40% of a box truck, so
        # switching the platoon to a normal truck pushed detection from 0.50 s
        # to 0.60 s past the 500 ms KPI -- a threshold that changes meaning when
        # the asset changes is not a threshold.
        threshold = -max(1.0, 0.25 * context.vehicle_length)
        return (
            rel.valid_v2v
            and abs(context.cross_check_residual) > 1e-9
            and context.cross_check_residual < threshold
        )

    #: Exit threshold as a multiple of the entry threshold. 2.0 means the
    #: state is left only once TTC has doubled past the trigger, which is a
    #: genuine recovery rather than the momentary relief braking provides.
    _EMERGENCY_EXIT_RATIO = 2.0
    #: Sustained loss of target before the platoon dissolves, seconds.
    _NO_TARGET_ABORT_S = 2.0

    #: TTC below which the FSM mirrors the governor's emergency state.
    _EMERGENCY_TTC = 1.5

    def _emergency_ttc(self) -> float:
        return self._EMERGENCY_TTC

    def _track_link_health(self, now: float, comm: CommStatus) -> None:
        self._link_lost.update(comm.quality is CommQuality.LOST, now)

    def _link_lost_for(self, seconds: float) -> bool:
        """Whether the link has been lost long enough to act on."""
        return self._link_lost.active

    def _dwell_elapsed(self, now: float) -> bool:
        spec = self._SPECS[self._mode]
        return (now - (self._entered_at or now)) >= spec.min_dwell_s

    def _transition(self, now: float, mode: BehaviorMode, reason: str) -> None:
        record = TransitionRecord(
            t=now, from_mode=self._mode, to_mode=mode, reason=reason
        )
        self._transitions.append(record)
        _log.info("FSM %s -> %s (%s)", self._mode, mode, reason)
        self._mode = mode
        self._entered_at = now

    # targets
    def _target_gap_for(self, mode: BehaviorMode, speed: float) -> float:
        """Desired gap in a given mode, at a given speed."""
        spec = self._SPECS[mode]
        headway = self._target_headway(mode)
        gap = self._spacing_cfg.standstill_gap_m + spec.gap_offset + headway * max(
            speed, 0.0
        )
        return min(max(gap, self._spacing_cfg.min_gap_m), self._spacing_cfg.max_gap_m)

    def _target_headway(self, mode: BehaviorMode) -> float:
        """Headway for a mode, including independent driving after ABORT."""
        if mode is BehaviorMode.ABORT:
            return self._spacing_cfg.independent_time_headway_s
        spec = self._SPECS[mode]
        base = self._degraded if mode is BehaviorMode.DEGRADED else self._nominal
        return base.headway * spec.headway_scale

    def _build_decision(
        self, ego: EgoState, rel: RelativeState, dt: float, reason: str
    ) -> Decision:
        spec = self._SPECS[self._mode]
        target_headway = self._target_headway(self._mode)

        # Ramp the TARGET GAP itself, not the headway.
        #
        # Ramping only the headway left ``gap_offset`` to be applied instantly,
        # so entering CUTIN_RESPONSE stepped the setpoint by 4 m in one tick --
        # a step the follower chases at full authority, and which propagated
        # down the string as a 1.41 m/s^3 jerk on the vehicles behind. Limiting
        # the gap directly bounds every contribution uniformly and removes the
        # speed-dependent headway conversion entirely, so there is no second
        # term left to forget.
        desired_gap = self._spacing_cfg.standstill_gap_m + spec.gap_offset + (
            target_headway * max(ego.speed, 0.0)
        )
        desired_gap = min(
            max(desired_gap, self._spacing_cfg.min_gap_m),
            self._spacing_cfg.max_gap_m,
        )

        if self._target_gap is None or dt <= 0.0:
            self._target_gap = desired_gap
        else:
            limit = self._v2v_cfg.gap_transition_rate_ms * dt
            delta = desired_gap - self._target_gap
            self._target_gap += max(-limit, min(limit, delta))
        target_gap = self._target_gap

        # The headway reported to the controller is whatever the commanded gap
        # currently implies, so the controller's error-derivative term stays
        # consistent with the setpoint it is tracking.
        if ego.speed > 1.0:
            self._headway = max(
                0.0,
                (target_gap - self._spacing_cfg.standstill_gap_m - spec.gap_offset)
                / ego.speed,
            )
        else:
            self._headway = target_headway

        target_speed = self._target_speed * spec.speed_scale
        cruise_speed = self._platoon_cfg.target_cruise_kmh / 3.6
        if self._mode is BehaviorMode.JOIN:
            # Formation needs only a small, bounded closing speed.  Scaling the
            # follower's 90 km/h recovery limit produced a 97 km/h approach to
            # an 80 km/h leader, too fast for a comfortable gap controller to
            # arrest.  One metre per second closes a 10 m formation gap in
            # roughly ten seconds while leaving useful braking margin.
            target_speed = min(self._target_speed, cruise_speed + 1.0)
        elif self._mode is BehaviorMode.ABORT:
            # With no tracked target, gap control cannot restrain the vehicle,
            # so use ordinary cruise speed. With radar, allow only a 1 m/s
            # catch-up margin. The full 90 km/h follower cap closed a 10 m
            # residual too aggressively for ordinary sensor-only ACC.
            target_speed = min(
                target_speed,
                cruise_speed + (1.0 if rel.has_target else 0.0),
            )

        return Decision(
            t=ego.t,
            mode=self._mode,
            target_gap=target_gap,
            target_speed=target_speed,
            emergency=spec.emergency,
            reason=f"{self._mode}:{reason}",
        )

    # accessors
    @property
    def mode(self) -> BehaviorMode:
        return self._mode

    @property
    def headway(self) -> float:
        return self._headway

    @property
    def degraded(self) -> bool:
        """Compatibility with the communication-aware planner's telemetry field."""
        return self._mode is BehaviorMode.DEGRADED

    @property
    def transitions(self) -> int:
        return len(self._transitions)

    #: Dwell below which a transition counts as churn rather than progression.
    #: Matched to the shortest ``min_dwell_s`` in ``_SPECS``. A threshold
    #: stricter than the machine's own dwell design would count legal
    #: transitions as churn -- measuring the specification rather than a fault.
    _CHURN_DWELL_S = 1.0

    @property
    def rapid_transitions(self) -> int:
        """Transitions whose preceding state lasted less than ``_CHURN_DWELL_S``."""
        count = 0
        previous_t = None
        for record in self._transitions:
            if previous_t is not None and record.t - previous_t < self._CHURN_DWELL_S:
                count += 1
            previous_t = record.t
        return count

    @property
    def history(self) -> List[TransitionRecord]:
        return list(self._transitions)

    def time_in_mode(self, now: float) -> float:
        return now - (self._entered_at or now)

    def set_headway(self, headway: float) -> None:  # pragma: no cover - parity
        self._headway = headway

    def reset(self) -> None:
        self._mode = self._initial_mode
        self._entered_at = None
        self._transitions.clear()
        self._headway = self._nominal.headway
        self._last_time = None
        self._link_lost.reset()
        self._no_target.reset()
        self._emergency.reset()
        self._target_gap = None

    def __repr__(self) -> str:  # pragma: no cover - diagnostic
        return f"BehaviorStateMachine(mode={self._mode}, h={self._headway:.2f})"
