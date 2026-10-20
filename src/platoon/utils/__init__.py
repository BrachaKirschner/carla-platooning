"""Seeding, geometry and profiling utilities."""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

# Re-exports are resolved lazily (PEP 562). Importing a submodule must not drag
# in the whole package: eager re-exports here previously made `carla_api` --
# a dependency-free leaf -- pull in the entire simulation stack, which created
# an import cycle with `vehicles`. Lazy access removes that by construction and
# keeps `from platoon.utils import X` working unchanged.
_EXPORTS = {
    "DwellLatch": "hysteresis",
    "Hysteresis": "hysteresis",
    "SeedManager": "seeding",
    "TickProfiler": "timing",
    "bumper_to_bumper_gap": "geometry",
    "derive_seed": "seeding",
    "normalise_angle": "geometry",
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
    from platoon.utils.geometry import bumper_to_bumper_gap, normalise_angle
    from platoon.utils.hysteresis import DwellLatch, Hysteresis
    from platoon.utils.seeding import SeedManager, derive_seed
    from platoon.utils.timing import TickProfiler
