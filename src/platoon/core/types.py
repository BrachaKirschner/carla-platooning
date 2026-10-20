"""Immutable domain types exchanged between pipeline stages.

Design rules applied throughout:

* **Frozen dataclasses.** A tick's state must not be mutated after it is
  produced; a downstream module that needs a variant produces a new object.
  This removes a whole class of "who modified the gap?" debugging.
* **Explicit timestamps.** Every state carries the simulation time it refers
  to. Fusing asynchronous streams (Phase 3) is only tractable if the time
  reference is never implicit.
* **Validation at construction.** Actuator ranges and physical invariants are
  checked in ``__post_init__``. A NaN in a control command should fail loudly
  in the module that produced it, not silently steer a truck off the road.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from typing import Optional, Tuple

from platoon.core.enums import BehaviorMode, CommQuality, DataSource, PlatoonRole

__all__ = [
    "Vector3",
    "ControlCommand",
    "EgoState",
    "RelativeState",
    "CommStatus",
    "V2VMessage",
    "Decision",
    "SimSnapshot",
]

Vector3 = Tuple[float, float, float]


def _finite(name: str, value: float) -> float:
    """Reject NaN/inf early; they propagate silently through control maths."""
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return float(value)


def _range_value(name: str, value: float) -> float:
    """Validate a range-like quantity, permitting ``+inf`` but never NaN.

    ``+inf`` is a *meaningful* value for a range: it denotes "no target" --
    the leader, which has no predecessor, or a predecessor beyond sensor
    range once Phase 2 lands. It behaves correctly in every comparison a
    controller makes (an infinite gap is never too small) and matches the
    existing convention that ``time_to_collision()`` returns ``inf`` when not
    closing.

    NaN and ``-inf`` are always rejected: neither has a defined meaning here,
    and both would propagate silently through the control maths.
    """
    if math.isnan(value) or value == -math.inf:
        raise ValueError(f"{name} must not be NaN or -inf, got {value!r}")
    return float(value)


def _clamp(value: float, low: float, high: float) -> float:
    return low if value < low else high if value > high else value


# --------------------------------------------------------------------------- #
# Actuation
# --------------------------------------------------------------------------- #
@dataclass(frozen=True, slots=True)
class ControlCommand:
    """Actuator command in CARLA's normalised units.

    Throttle and brake are deliberately *not* auto-exclusive at construction:
    a controller may legitimately emit both during a mode transition, and the
    ``VehicleInterface`` is the single place that resolves it. Making that
    resolution explicit keeps the arbitration auditable.
    """

    throttle: float = 0.0
    brake: float = 0.0
    steer: float = 0.0
    hand_brake: bool = False
    reverse: bool = False

    def __post_init__(self) -> None:
        for name in ("throttle", "brake", "steer"):
            _finite(name, getattr(self, name))
        if not 0.0 <= self.throttle <= 1.0:
            raise ValueError(f"throttle out of range [0,1]: {self.throttle}")
        if not 0.0 <= self.brake <= 1.0:
            raise ValueError(f"brake out of range [0,1]: {self.brake}")
        if not -1.0 <= self.steer <= 1.0:
            raise ValueError(f"steer out of range [-1,1]: {self.steer}")

    @classmethod
    def clamped(
        cls,
        throttle: float = 0.0,
        brake: float = 0.0,
        steer: float = 0.0,
        hand_brake: bool = False,
        reverse: bool = False,
    ) -> "ControlCommand":
        """Build a command, saturating instead of raising.

        Controllers saturate; that is normal and expected. Use this factory in
        control code and the strict constructor at module boundaries.
        """
        return cls(
            throttle=_clamp(_finite("throttle", throttle), 0.0, 1.0),
            brake=_clamp(_finite("brake", brake), 0.0, 1.0),
            steer=_clamp(_finite("steer", steer), -1.0, 1.0),
            hand_brake=hand_brake,
            reverse=reverse,
        )

    @classmethod
    def neutral(cls) -> "ControlCommand":
        """Coast: no throttle, no brake, wheels straight."""
        return cls()

    @classmethod
    def full_stop(cls) -> "ControlCommand":
        """Maximum braking authority, steering held."""
        return cls(throttle=0.0, brake=1.0, steer=0.0)

    def with_steer(self, steer: float) -> "ControlCommand":
        return replace(self, steer=_clamp(_finite("steer", steer), -1.0, 1.0))


# --------------------------------------------------------------------------- #
# Ego / relative state
# --------------------------------------------------------------------------- #
@dataclass(frozen=True, slots=True)
class EgoState:
    """Kinematic state of a single vehicle in the world frame.

    ``speed`` is the scalar magnitude of the planar velocity; ``accel`` is the
    *longitudinal* acceleration, i.e. the body-x projection of the acceleration
    vector. Keeping the projection here rather than in the controller prevents
    each consumer from re-deriving it differently.
    """

    t: float
    position: Vector3
    heading: float          # yaw, radians, world frame
    speed: float            # m/s, scalar planar speed
    velocity: Vector3 = (0.0, 0.0, 0.0)
    accel: float = 0.0      # m/s^2, longitudinal (body-x)
    yaw_rate: float = 0.0   # rad/s
    source: int = int(DataSource.NONE)

    def __post_init__(self) -> None:
        _finite("t", self.t)
        _finite("heading", self.heading)
        _finite("speed", self.speed)
        _finite("accel", self.accel)
        if self.speed < 0.0:
            raise ValueError(f"speed must be non-negative, got {self.speed}")

    @property
    def speed_kmh(self) -> float:
        return self.speed * 3.6

    @property
    def xy(self) -> Tuple[float, float]:
        return self.position[0], self.position[1]


@dataclass(frozen=True, slots=True)
class RelativeState:
    """Ego state *relative to the tracked predecessor*.

    ``gap`` is bumper-to-bumper clearance in metres, not centre-to-centre
    distance: with 8-12 m trucks the difference is larger than the entire gap
    error budget, so the distinction is fixed at the type level.

    ``range_rate`` is d(gap)/dt: negative means closing.
    """

    t: float
    gap: float
    range_rate: float
    predecessor_speed: float
    predecessor_accel: float = 0.0
    predecessor_id: Optional[int] = None
    lateral_offset: float = 0.0
    valid_v2v: bool = False
    valid_sensor: bool = False
    source: int = int(DataSource.NONE)
    #: Age of the freshest contributing measurement, seconds.
    staleness: float = 0.0

    def __post_init__(self) -> None:
        _finite("t", self.t)
        _range_value("gap", self.gap)
        for name in ("range_rate", "predecessor_speed", "predecessor_accel"):
            _finite(name, getattr(self, name))

    @classmethod
    def no_target(cls, t: float, source: int = int(DataSource.NONE)) -> "RelativeState":
        """State for a vehicle with nothing ahead of it.

        Used by the leader, and by a follower whose predecessor has left
        sensor range. An infinite gap keeps every downstream comparison
        correct without special-casing ``None`` at each call site.
        """
        return cls(
            t=t,
            gap=math.inf,
            range_rate=0.0,
            predecessor_speed=0.0,
            source=source,
        )

    @property
    def has_target(self) -> bool:
        """Whether a predecessor is currently being tracked."""
        return math.isfinite(self.gap)

    @property
    def is_valid(self) -> bool:
        """True when at least one source supports the estimate."""
        return self.valid_v2v or self.valid_sensor

    def time_headway(self, ego_speed: float) -> float:
        """Gap expressed as time headway, seconds. ``inf`` when stopped."""
        return self.gap / ego_speed if ego_speed > 1e-3 else math.inf

    def time_to_collision(self) -> float:
        """TTC under a constant-closing-rate assumption.

        Returns ``inf`` when not closing. This is the conservative,
        widely-reported first-order TTC; the constant-deceleration variant is
        introduced with the SafetyMonitor in Phase 4.
        """
        if self.range_rate >= -1e-3:
            return math.inf
        return max(self.gap, 0.0) / (-self.range_rate)


@dataclass(frozen=True, slots=True)
class CommStatus:
    """Health of the V2V link as seen by one receiver (Phase 3)."""

    t: float
    quality: CommQuality = CommQuality.LOST
    #: Simulation time of the most recent accepted message.
    last_message_time: Optional[float] = None
    #: Age of that message at time ``t``, seconds.
    age: float = math.inf
    #: Measured one-way latency of the most recent message, seconds.
    latency: float = 0.0
    messages_received: int = 0
    messages_dropped: int = 0

    @property
    def available(self) -> bool:
        return self.quality is not CommQuality.LOST

    @property
    def dropout_rate(self) -> float:
        total = self.messages_received + self.messages_dropped
        return self.messages_dropped / total if total else 0.0


# --------------------------------------------------------------------------- #
# V2V
# --------------------------------------------------------------------------- #
@dataclass(frozen=True, slots=True)
class V2VMessage:
    """A single cooperative-awareness message.

    Mirrors the payload of an ETSI CAM / SAE J2735 BSM reduced to the fields
    the controller actually consumes. ``accel`` is the feedforward term that
    makes CACC string-stable at short headway, and is the reason V2V exists in
    this system at all.

    ``t_send`` is stamped by the transmitter; ``t_recv`` is filled by the
    channel on delivery. Both are required to measure latency honestly.
    """

    sender_id: int
    platoon_id: int
    seq: int
    t_send: float
    position: Vector3
    velocity: Vector3
    speed: float
    accel: float
    heading: float
    role: PlatoonRole = PlatoonRole.LEADER
    mode: BehaviorMode = BehaviorMode.PLATOON_FOLLOW
    intent: Optional[ControlCommand] = None
    t_recv: Optional[float] = None

    def __post_init__(self) -> None:
        for name in ("t_send", "speed", "accel", "heading"):
            _finite(name, getattr(self, name))
        if self.seq < 0:
            raise ValueError(f"seq must be non-negative, got {self.seq}")

    def age(self, now: float) -> float:
        """Age of the message content at simulation time ``now``."""
        return now - self.t_send

    @property
    def latency(self) -> float:
        """Measured one-way latency; 0.0 if not yet delivered."""
        return 0.0 if self.t_recv is None else self.t_recv - self.t_send


# --------------------------------------------------------------------------- #
# Decision
# --------------------------------------------------------------------------- #
@dataclass(frozen=True, slots=True)
class Decision:
    """Output of the BehaviorPlanner: the setpoints the controllers track."""

    t: float
    mode: BehaviorMode
    target_gap: float
    target_speed: float
    #: Set when the planner demands maximum deceleration regardless of the
    #: nominal control law (SafetyMonitor and EMERGENCY_BRAKE use this).
    emergency: bool = False
    reason: str = ""

    def __post_init__(self) -> None:
        for name in ("t", "target_gap", "target_speed"):
            _finite(name, getattr(self, name))
        if self.target_gap < 0.0:
            raise ValueError(f"target_gap must be non-negative, got {self.target_gap}")
        if self.target_speed < 0.0:
            raise ValueError(f"target_speed must be non-negative, got {self.target_speed}")


# --------------------------------------------------------------------------- #
# Simulation
# --------------------------------------------------------------------------- #
@dataclass(frozen=True, slots=True)
class SimSnapshot:
    """Result of one world tick.

    ``dt`` is the *server-reported* delta, not the configured one. Phase 0
    asserts the two agree; a silent divergence would invalidate every
    time-derived metric (jerk, reaction time, TTC) downstream.
    """

    tick: int
    frame: int
    sim_time: float
    dt: float
    platform_time: float = 0.0
    #: Wall-clock seconds spent computing this tick (real-time feasibility).
    compute_time: float = 0.0
