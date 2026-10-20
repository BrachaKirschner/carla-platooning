"""Spacing policies: the map from ego speed to desired gap.

Kept separate from the controller because the two answer different questions.
The **policy** determines whether the platoon is string stable at all; the
**controller** determines how well it tracks whatever the policy asks for.
Phase 6 ablates them independently, and conflating them would make that
impossible.

The distinction is not academic. With a constant-distance policy the spacing
error transfer function between consecutive vehicles has magnitude >= 1 at low
frequency for any linear controller using only local measurements: a
disturbance is amplified down the string until the tail vehicle collides. A
constant *time headway* policy adds the ``h * v_ego`` term, which introduces
exactly the phase lead needed to push that magnitude below 1 for a sufficiently
large ``h``. This module implements both so the claim can be demonstrated
rather than asserted.
"""

from __future__ import annotations

from platoon.config.schema import SpacingConfig
from platoon.core.enums import SpacingPolicyType

__all__ = [
    "ConstantTimeHeadwayPolicy",
    "ConstantDistancePolicy",
    "build_spacing_policy",
]


class ConstantTimeHeadwayPolicy:
    """``d_desired = standstill_gap + h * v_ego``.

    The project default. ``h`` is the time the follower would take to reach
    the predecessor's current position, and is the parameter that buys string
    stability. Widening it in DEGRADED mode is how the system stays safe when
    the V2V feedforward disappears.
    """

    __slots__ = ("_standstill", "_headway", "_min_gap", "_max_gap")

    def __init__(
        self,
        standstill_gap: float,
        time_headway: float,
        min_gap: float = 0.0,
        max_gap: float = float("inf"),
    ) -> None:
        if time_headway <= 0:
            raise ValueError("time_headway must be positive")
        if standstill_gap <= 0:
            raise ValueError("standstill_gap must be positive")
        self._standstill = standstill_gap
        self._headway = time_headway
        self._min_gap = min_gap
        self._max_gap = max_gap

    def desired_gap(self, ego_speed: float) -> float:
        gap = self._standstill + self._headway * max(ego_speed, 0.0)
        return min(max(gap, self._min_gap), self._max_gap)

    @property
    def headway(self) -> float:
        return self._headway

    @property
    def standstill_gap(self) -> float:
        return self._standstill

    def with_headway(self, time_headway: float) -> "ConstantTimeHeadwayPolicy":
        """A copy with a different headway, for the DEGRADED-mode switch."""
        return ConstantTimeHeadwayPolicy(
            self._standstill, time_headway, self._min_gap, self._max_gap
        )

    def __repr__(self) -> str:  # pragma: no cover - diagnostic
        return (
            f"ConstantTimeHeadway(d0={self._standstill:.1f} m, "
            f"h={self._headway:.2f} s)"
        )


class ConstantDistancePolicy:
    """``d_desired = fixed_gap``, independent of speed.

    Retained as the Phase 6 **baseline condition**, not as an operating mode:
    it is the string-unstable policy the constant-time-headway result is
    measured against. ``headway`` is 0 by definition, which is what makes the
    controller's error-derivative term reduce to the plain range rate.
    """

    __slots__ = ("_gap",)

    def __init__(self, fixed_gap: float) -> None:
        if fixed_gap <= 0:
            raise ValueError("fixed_gap must be positive")
        self._gap = fixed_gap

    def desired_gap(self, ego_speed: float) -> float:
        return self._gap

    @property
    def headway(self) -> float:
        return 0.0

    def __repr__(self) -> str:  # pragma: no cover - diagnostic
        return f"ConstantDistance(d={self._gap:.1f} m)"


def build_spacing_policy(config: SpacingConfig, degraded: bool = False):
    """Construct the configured policy.

    ``degraded`` selects the widened headway used when V2V is unavailable.
    """
    if config.policy_type is SpacingPolicyType.CONSTANT_DISTANCE:
        return ConstantDistancePolicy(config.fixed_gap_m)
    headway = config.degraded_time_headway_s if degraded else config.time_headway_s
    return ConstantTimeHeadwayPolicy(
        standstill_gap=config.standstill_gap_m,
        time_headway=headway,
        min_gap=config.min_gap_m,
        max_gap=config.max_gap_m,
    )
