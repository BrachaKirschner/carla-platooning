"""CARLA connection, world management and the simulation lifecycle."""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

# Re-exports are resolved lazily (PEP 562). Importing a submodule must not drag
# in the whole package: eager re-exports here previously made `carla_api` --
# a dependency-free leaf -- pull in the entire simulation stack, which created
# an import cycle with `vehicles`. Lazy access removes that by construction and
# keeps `from platoon.simulation import X` working unchanged.
_EXPORTS = {
    "CarlaConnection": "carla_client",
    "SimClock": "clock",
    "SimulationManager": "simulation_manager",
    "VehicleFactory": "vehicle_factory",
    "WorldManager": "world_manager",
    "get_carla": "carla_api",
    "is_carla_available": "carla_api",
    "reset_carla_module": "carla_api",
    "set_carla_module": "carla_api",
    "using_carla_module": "carla_api",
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
    from platoon.simulation.carla_api import get_carla, is_carla_available, reset_carla_module, set_carla_module, using_carla_module
    from platoon.simulation.carla_client import CarlaConnection
    from platoon.simulation.clock import SimClock
    from platoon.simulation.simulation_manager import SimulationManager
    from platoon.simulation.vehicle_factory import VehicleFactory
    from platoon.simulation.world_manager import WorldManager
