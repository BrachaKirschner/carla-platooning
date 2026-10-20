"""Domain types, enumerations, interfaces and exceptions.

This package has no dependency on CARLA or on any other package in the
project, which is what allows the type and interface definitions to be
imported and tested anywhere."""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

# Re-exports are resolved lazily (PEP 562). Importing a submodule must not drag
# in the whole package: eager re-exports here previously made `carla_api` --
# a dependency-free leaf -- pull in the entire simulation stack, which created
# an import cycle with `vehicles`. Lazy access removes that by construction and
# keeps `from platoon.core import X` working unchanged.
_EXPORTS = {
    "BehaviorMode": "enums",
    "CommQuality": "enums",
    "CommStatus": "types",
    "ControlCommand": "types",
    "DataSource": "enums",
    "Decision": "types",
    "EgoState": "types",
    "PlatoonRole": "enums",
    "RelativeState": "types",
    "SimSnapshot": "types",
    "SpacingPolicyType": "enums",
    "TerminationReason": "enums",
    "V2VMessage": "types",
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
    from platoon.core.enums import BehaviorMode, CommQuality, DataSource, PlatoonRole, SpacingPolicyType, TerminationReason
    from platoon.core.types import CommStatus, ControlCommand, Decision, EgoState, RelativeState, SimSnapshot, V2VMessage
