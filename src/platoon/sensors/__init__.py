"""CARLA sensor wrappers.

Each wrapper owns one sensor actor, handles synchronous-mode queue draining,
and converts the CARLA payload into a plain domain type from
:mod:`platoon.core.measurements`. No estimator ever touches a CARLA object,
which is what allows the estimation stack to be tested against synthetic
scans with no simulator running.
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

_EXPORTS = {
    "SensorBase": "base",
    "RadarSensor": "radar",
    "RadarSignConvention": "radar",
    "ImuSensor": "imu",
    "GnssSensor": "gnss",
    "geodetic_to_local": "gnss",
    "CollisionSensor": "collision",
    "SensorSuite": "factory",
    "attach_sensors": "factory",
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


if TYPE_CHECKING:  # pragma: no cover
    from platoon.sensors.base import SensorBase
    from platoon.sensors.collision import CollisionSensor
    from platoon.sensors.factory import SensorSuite, attach_sensors
    from platoon.sensors.gnss import GnssSensor, geodetic_to_local
    from platoon.sensors.imu import ImuSensor
    from platoon.sensors.radar import RadarSensor, RadarSignConvention
