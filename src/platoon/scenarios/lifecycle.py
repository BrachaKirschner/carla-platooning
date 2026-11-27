"""Supervisory platoon eligibility for formation and dissolution scenarios."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from platoon.config.schema import LifecycleConfig
from platoon.utils.hysteresis import DwellLatch

__all__ = ["EligibilityDecision", "PlatoonEligibilitySupervisor"]


@dataclass(frozen=True, slots=True)
class EligibilityDecision:
    action: str
    reason: str


class PlatoonEligibilitySupervisor:
    """Convert persistent route/environment suitability into lifecycle actions.

    This supervisor does not control pedals.  It decides whether cooperative
    platooning is permitted; each follower's FSM then performs the physical gap
    transition under the normal controller and independent safety governor.
    """

    def __init__(self, config: LifecycleConfig) -> None:
        self._config = config
        self._unsafe = DwellLatch(engage_after=config.abort_dwell_s)
        self._safe = DwellLatch(engage_after=config.reform_dwell_s)
        self._dissolved = False

    def update(self, now: float, *, suitable: bool) -> Optional[EligibilityDecision]:
        unsafe_persisted = self._unsafe.update(not suitable, now)
        if not self._dissolved and unsafe_persisted:
            self._dissolved = True
            self._safe.reset()
            return EligibilityDecision("abort", f"{self._config.condition} unsuitable")

        safe_persisted = self._safe.update(self._dissolved and suitable, now)
        if self._dissolved and safe_persisted:
            self._dissolved = False
            self._unsafe.reset()
            return EligibilityDecision("reform", f"{self._config.condition} suitable again")
        return None

    @property
    def dissolved(self) -> bool:
        return self._dissolved

    def reset(self) -> None:
        self._unsafe.reset()
        self._safe.reset()
        self._dissolved = False
