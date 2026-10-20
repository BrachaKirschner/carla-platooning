"""Core enumerations shared across the platooning stack.

These are defined in Phase 0 even though several are only *consumed* from
Phase 3 onward. Fixing the vocabulary early keeps the telemetry schema and
the module interfaces stable across phases, which is what allows results
from different phases to be compared without re-processing logs.
"""

from __future__ import annotations

from enum import Enum, IntEnum, unique

__all__ = [
    "PlatoonRole",
    "BehaviorMode",
    "DataSource",
    "SpacingPolicyType",
    "CommQuality",
    "TerminationReason",
]


@unique
class PlatoonRole(str, Enum):
    """Role of a vehicle inside the platoon."""

    LEADER = "leader"
    FOLLOWER = "follower"
    #: Non-platoon traffic participant (cut-in vehicle, ambient traffic).
    TRAFFIC = "traffic"

    def __str__(self) -> str:  # pragma: no cover - trivial
        return self.value


@unique
class BehaviorMode(str, Enum):
    """Tactical mode emitted by the BehaviorPlanner FSM (Phase 5).

    Declared in full now so that the telemetry schema, plotting code and
    scenario pass/fail logic never need to change when the FSM lands.
    """

    #: Pre-platoon: approaching and closing on the predecessor.
    JOIN = "join"
    #: Nominal cooperative following at the target spacing.
    PLATOON_FOLLOW = "platoon_follow"
    #: Gap larger than target; closing under acceleration limits.
    GAP_CLOSING = "gap_closing"
    #: Deliberately opening the gap (cut-in anticipation, degraded comms).
    GAP_OPENING = "gap_opening"
    #: Maximum-authority deceleration.
    EMERGENCY_BRAKE = "emergency_brake"
    #: A foreign vehicle has been associated to the gap ahead.
    CUTIN_RESPONSE = "cutin_response"
    #: V2V unavailable; sensor-only ACC with widened headway.
    DEGRADED = "degraded"
    #: Platooning abandoned; revert to independent driving.
    ABORT = "abort"
    #: Vehicle is stopped and holding (traffic light, standstill).
    STANDSTILL = "standstill"

    def __str__(self) -> str:  # pragma: no cover - trivial
        return self.value


@unique
class DataSource(IntEnum):
    """Provenance of a state estimate, recorded per tick for auditability.

    Bit flags so that a fused estimate can report *all* contributing
    sources in a single integer telemetry column.
    """

    NONE = 0
    GROUND_TRUTH = 1
    SENSOR = 2
    V2V = 4
    PREDICTED = 8

    @staticmethod
    def describe(mask: int) -> str:
        """Render a source bitmask as a human-readable string."""
        if mask == DataSource.NONE:
            return "none"
        names = [s.name.lower() for s in DataSource if s.value and (mask & s.value)]
        return "+".join(names)


@unique
class SpacingPolicyType(str, Enum):
    """Longitudinal spacing policy.

    ``CONSTANT_DISTANCE`` is retained deliberately: it is the string-unstable
    baseline that the evaluation in Phase 6 contrasts against
    ``CONSTANT_TIME_HEADWAY``. It is a experimental condition, not a default.
    """

    CONSTANT_DISTANCE = "constant_distance"
    CONSTANT_TIME_HEADWAY = "constant_time_headway"

    def __str__(self) -> str:  # pragma: no cover - trivial
        return self.value


@unique
class CommQuality(str, Enum):
    """Coarse health classification of the V2V link (Phase 3)."""

    NOMINAL = "nominal"
    #: Messages arriving but stale beyond the freshness threshold.
    DEGRADED = "degraded"
    #: No usable message within the timeout window.
    LOST = "lost"

    def __str__(self) -> str:  # pragma: no cover - trivial
        return self.value


@unique
class TerminationReason(str, Enum):
    """Why a simulation run ended. Recorded in run metadata."""

    COMPLETED = "completed"
    MAX_TICKS = "max_ticks"
    COLLISION = "collision"
    SCENARIO_END = "scenario_end"
    USER_INTERRUPT = "user_interrupt"
    ERROR = "error"

    def __str__(self) -> str:  # pragma: no cover - trivial
        return self.value
