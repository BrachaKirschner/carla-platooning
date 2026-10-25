"""Collision sensor wrapper."""

from __future__ import annotations

from typing import Any

from platoon.core.measurements import CollisionEvent
from platoon.sensors.base import SensorBase

__all__ = ["CollisionSensor"]


class CollisionSensor(SensorBase[CollisionEvent]):
    """Wraps ``sensor.other.collision``."""

    blueprint_id = "sensor.other.collision"

    def convert(self, data: Any) -> CollisionEvent:
        impulse = data.normal_impulse
        other = data.other_actor
        return CollisionEvent(
            t=float(getattr(data, "timestamp", 0.0)),
            frame=int(getattr(data, "frame", 0)),
            other_actor_id=int(getattr(other, "id", -1)),
            other_type_id=str(getattr(other, "type_id", "unknown")),
            impulse=(float(impulse.x), float(impulse.y), float(impulse.z)),
        )

    @staticmethod
    def build_blueprint(blueprint_library: Any) -> Any:
        return blueprint_library.find(CollisionSensor.blueprint_id)
