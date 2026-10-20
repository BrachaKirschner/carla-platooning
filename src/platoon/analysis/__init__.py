"""Offline analysis of run telemetry.

Separated from the simulation layer so the metrics can be recomputed from an
archived CSV without re-running anything -- which is what makes a result
checkable months later, and what lets the Phase 6 sweep reprocess hundreds of
runs without a simulator.
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

_EXPORTS = {
    "Condition": "experiment",
    "ExperimentRunner": "experiment",
    "RunOutcome": "experiment",
    "PairedResult": "statistics",
    "Summary": "statistics",
    "bootstrap_interval": "statistics",
    "paired_comparison": "statistics",
    "summarise": "statistics",
    "StringStabilityResult": "string_stability",
    "analyse_platoon": "string_stability",
    "error_gain": "string_stability",
    "harmonic_amplitude": "string_stability",
    "whole_periods": "string_stability",
}

__all__ = list(_EXPORTS)


def __getattr__(name: str) -> Any:
    try:
        module = _EXPORTS[name]
    except KeyError:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}") from None
    return getattr(importlib.import_module(f".{module}", __name__), name)


def __dir__() -> list[str]:
    return sorted(__all__)


if TYPE_CHECKING:  # pragma: no cover - static analysers only
    from platoon.analysis.experiment import Condition, ExperimentRunner, RunOutcome
    from platoon.analysis.statistics import (
        PairedResult,
        Summary,
        bootstrap_interval,
        paired_comparison,
        summarise,
    )
    from platoon.analysis.string_stability import (
        StringStabilityResult,
        analyse_platoon,
        error_gain,
        harmonic_amplitude,
        whole_periods,
    )
