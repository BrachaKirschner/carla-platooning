"""Vehicle wrappers and actor lifecycle management."""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

# Lazy exports keep leaf modules from importing the full simulation stack.
_EXPORTS = {
    "ActorRegistry": "registry",
    "Vehicle": "vehicle",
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


if TYPE_CHECKING:  # pragma: no cover - static analyzers only
    from platoon.vehicles.registry import ActorRegistry
    from platoon.vehicles.vehicle import Vehicle
