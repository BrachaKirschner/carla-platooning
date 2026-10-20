"""Control stack: spacing policy, longitudinal, lateral, mapping, safety."""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

# Re-exports are resolved lazily (PEP 562). Importing a submodule must not drag
# in the whole package: eager re-exports here previously made `carla_api` --
# a dependency-free leaf -- pull in the entire simulation stack, which created
# an import cycle with `vehicles`. Lazy access removes that by construction and
# keeps `from platoon.control import X` working unchanged.
_EXPORTS = {
    "ConstantDistancePolicy": "spacing",
    "ConstantTimeHeadwayPolicy": "spacing",
    "ControlMapper": "mapper",
    "FixedModePlanner": "planner",
    "LaneCentrePath": "path",
    "LongitudinalModel": "mapper",
    "CACCLongitudinalController": "cacc",
    "build_longitudinal_controller": "cacc",
    "BehaviorStateMachine": "fsm",
    "CommAwarePlanner": "planner",
    "PIDLongitudinalController": "longitudinal",
    "PassthroughSafetyMonitor": "safety",
    "PredecessorTrailPath": "path",
    "PurePursuitController": "lateral",
    "TTCSafetyMonitor": "safety",
    "build_safety_monitor": "safety",
    "build_spacing_policy": "spacing",
}

__all__ = list(_EXPORTS)


def __getattr__(name: str) -> Any:
    try:
        module = _EXPORTS[name]
    except KeyError:
        raise AttributeError(
            f"module {__name__!r} has no attribute {name!r}"
        ) from None
    return getattr(importlib.import_module(f".{module}", __name__), name)


def __dir__() -> list[str]:
    return sorted(__all__)


if TYPE_CHECKING:  # pragma: no cover - static analysers only
    from platoon.control.lateral import PurePursuitController
    from platoon.control.cacc import (
        CACCLongitudinalController,
        build_longitudinal_controller,
    )
    from platoon.control.longitudinal import PIDLongitudinalController
    from platoon.control.mapper import ControlMapper, LongitudinalModel
    from platoon.control.path import LaneCentrePath, PredecessorTrailPath
    from platoon.control.fsm import BehaviorStateMachine
    from platoon.control.planner import CommAwarePlanner, FixedModePlanner
    from platoon.control.safety import PassthroughSafetyMonitor, TTCSafetyMonitor, build_safety_monitor
    from platoon.control.spacing import ConstantDistancePolicy, ConstantTimeHeadwayPolicy, build_spacing_policy
