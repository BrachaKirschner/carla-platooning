"""Attaches the configured sensor suite to a vehicle."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from platoon.config.schema import SensorsConfig
from platoon.core.exceptions import SpawnError
from platoon.core.measurements import (
    CollisionEvent,
    GnssSample,
    ImuSample,
    LidarScan,
    RadarScan,
)
from platoon.sensors.collision import CollisionSensor
from platoon.sensors.gnss import GnssSensor
from platoon.sensors.imu import ImuSensor
from platoon.sensors.lidar import LidarSensor
from platoon.sensors.radar import RadarSensor
from platoon.simulation.carla_api import get_carla
from platoon.telemetry.console import get_logger

__all__ = ["SensorSuite", "attach_sensors"]

_log = get_logger(__name__)


class SensorSuite:
    """The sensors attached to one vehicle."""

    def __init__(
        self,
        radar: Optional[RadarSensor] = None,
        lidar: Optional[LidarSensor] = None,
        imu: Optional[ImuSensor] = None,
        gnss: Optional[GnssSensor] = None,
        collision: Optional[CollisionSensor] = None,
    ) -> None:
        self.radar = radar
        self.lidar = lidar
        self.imu = imu
        self.gnss = gnss
        self.collision = collision
        self._latest_radar = None
        self._latest_lidar = None
        self._latest_imu = None
        self._latest_gnss = None
        self._collision_events: List[CollisionEvent] = []

    def poll(self, frame: int) -> None:
        """Drain sensor queues so every consumer sees the same tick data."""
        self._latest_radar = self.radar.poll(frame) if self.radar else None
        self._latest_lidar = self.lidar.poll(frame) if self.lidar else None
        self._latest_imu = self.imu.poll(frame) if self.imu else None
        self._latest_gnss = self.gnss.poll(frame) if self.gnss else None
        if self.collision is not None:
            # Keep every retained impact rather than only the newest one.
            self._collision_events.extend(self.collision.drain_all(frame))

    def radar_scan(self) -> Optional[RadarScan]:
        """Latest radar scan available at the last poll, possibly from an earlier tick."""
        return self._latest_radar

    def lidar_scan(self) -> Optional[LidarScan]:
        """Latest lidar scan available at the last poll, possibly from an earlier tick."""
        return self._latest_lidar

    def imu_sample(self) -> Optional[ImuSample]:
        """Latest IMU sample available at the last poll, possibly from an earlier tick."""
        return self._latest_imu

    def gnss_sample(self) -> Optional[GnssSample]:
        """Latest GNSS fix available at the last poll, possibly from an earlier tick."""
        return self._latest_gnss

    def collision_events(self) -> List[CollisionEvent]:
        """Retained collision events in callback arrival order."""
        return list(self._collision_events)

    def collided(self) -> bool:
        """Whether a collision has been recorded on this vehicle."""
        return bool(self._collision_events)

    def all(self) -> Dict[str, Any]:
        return {
            name: sensor
            for name, sensor in (
                ("radar", self.radar), ("lidar", self.lidar), ("imu", self.imu),
                ("gnss", self.gnss), ("collision", self.collision),
            )
            if sensor is not None
        }

    def report(self) -> Dict[str, Any]:
        """Return callback and buffer-overflow counts for each sensor.

        ``received`` counts accepted callbacks and ``dropped`` counts payloads
        evicted from a full queue. These are not counts of simulation frames
        with a usable reading. Dropped collision payloads are also absent from
        :meth:`collision_events`.
        """
        return {
            name: {"received": sensor.received, "dropped": sensor.dropped}
            for name, sensor in self.all().items()
        }

    def destroy(self) -> None:
        """Stop and destroy every sensor in the suite."""
        for sensor in self.all().values():
            sensor.destroy()


def _spawn(
    world: Any,
    registry: Any,
    blueprint: Any,
    transform: Any,
    parent: Any,
    label: str,
) -> Any:
    """Spawn a sensor and transfer ownership to the actor registry."""
    try:
        actor = world.spawn_actor(blueprint, transform, attach_to=parent)
    except RuntimeError as exc:
        raise SpawnError(f"could not spawn {label} ({blueprint.id}): {exc}") from exc
    if actor is None:  # pragma: no cover - CARLA's spawn_actor normally raises
        raise SpawnError(f"could not spawn {label} ({blueprint.id})")
    try:
        registry.register_sensor(actor, label=label)
    except BaseException:
        # Registration did not take ownership, so this actor must be removed here.
        try:
            actor.destroy()
        except Exception as exc:  # pragma: no cover - teardown robustness
            _log.warning("could not destroy unregistered sensor %s: %s", label, exc)
        raise
    return actor


def _apply_noise_seed(blueprint, seed: int) -> None:
    """Seed the blueprint's noise stream when CARLA supports it."""
    if blueprint.has_attribute("noise_seed"):
        blueprint.set_attribute("noise_seed", str(int(seed) % (2**31)))


def attach_sensors(
    world: Any,
    registry: Any,
    vehicle: Any,
    config: SensorsConfig,
    noise_seed: int = 0,
) -> SensorSuite:
    """Spawn and attach the configured sensors to ``vehicle``."""
    carla = get_carla()
    library = world.get_blueprint_library()
    suite = SensorSuite()

    if config.radar.enabled:
        label = f"{vehicle.name}:radar"
        transform = carla.Transform(
            carla.Location(*config.radar.location),
            carla.Rotation(pitch=config.radar.rotation_pitch_deg),
        )
        blueprint = RadarSensor.build_blueprint(library, config.radar)
        _apply_noise_seed(blueprint, noise_seed)
        actor = _spawn(world, registry, blueprint, transform, vehicle.actor, label)
        suite.radar = RadarSensor(actor, name=label)

    if config.lidar.enabled:
        label = f"{vehicle.name}:lidar"
        transform = carla.Transform(carla.Location(*config.lidar.location))
        blueprint = LidarSensor.build_blueprint(library, config.lidar)
        _apply_noise_seed(blueprint, noise_seed)
        actor = _spawn(world, registry, blueprint, transform, vehicle.actor, label)
        suite.lidar = LidarSensor(actor, name=label)

    if config.imu.enabled:
        label = f"{vehicle.name}:imu"
        blueprint = ImuSensor.build_blueprint(library, config.imu)
        _apply_noise_seed(blueprint, noise_seed)
        actor = _spawn(
            world, registry, blueprint, carla.Transform(), vehicle.actor, label,
        )
        suite.imu = ImuSensor(actor, name=label)

    if config.gnss.enabled:
        label = f"{vehicle.name}:gnss"
        blueprint = GnssSensor.build_blueprint(library, config.gnss)
        _apply_noise_seed(blueprint, noise_seed)
        actor = _spawn(
            world, registry, blueprint, carla.Transform(), vehicle.actor, label,
        )
        suite.gnss = GnssSensor(actor, name=label)

    if config.collision:
        label = f"{vehicle.name}:collision"
        actor = _spawn(
            world, registry, CollisionSensor.build_blueprint(library),
            carla.Transform(), vehicle.actor, label,
        )
        suite.collision = CollisionSensor(actor, name=label)

    _log.info("%s: attached sensors %s", vehicle.name, sorted(suite.all()))
    return suite
