"""Attaches the configured sensor suite to a vehicle.

Every sensor is registered with the :class:`~platoon.vehicles.registry.ActorRegistry`
so teardown remains centralised: sensors are destroyed before their parent
vehicles, and stopped before they are destroyed, which is what prevents a
queued callback firing against freed memory.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from platoon.config.schema import SensorsConfig
from platoon.core.exceptions import BlueprintNotFoundError
from platoon.core.measurements import CollisionEvent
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
        self._frame = -1
        self._latest_radar = None
        self._latest_lidar = None
        self._latest_imu = None
        self._latest_gnss = None
        self._collision_events: List[CollisionEvent] = []

    def poll(self, frame: int) -> None:
        """Drain every sensor's queue for this frame.

        Called once per tick, immediately after ``world.tick()`` and before any
        estimator runs. Draining centrally, in one place, guarantees every
        consumer within a tick sees the *same* measurement set -- if each
        estimator polled independently, two of them could disagree about what
        the sensors reported for the same frame, which is a race that would be
        near-impossible to diagnose from telemetry.
        """
        self._frame = frame
        self._latest_radar = self.radar.poll(frame) if self.radar else None
        self._latest_lidar = self.lidar.poll(frame) if self.lidar else None
        self._latest_imu = self.imu.poll(frame) if self.imu else None
        self._latest_gnss = self.gnss.poll(frame) if self.gnss else None
        if self.collision is not None:
            # Collisions are events, not a "latest sample" (see
            # CollisionSensor's docstring: two impacts in one tick are two
            # facts, not one), so the whole queue is drained and accumulated
            # rather than polled for only the newest.
            self._collision_events.extend(self.collision.drain_all(frame))

    def radar_scan(self):
        """Most recent radar scan for the polled frame, or ``None``."""
        return self._latest_radar

    def lidar_scan(self):
        """Most recent lidar scan for the polled frame, or ``None``."""
        return self._latest_lidar

    def imu_sample(self):
        return self._latest_imu

    def gnss_sample(self):
        return self._latest_gnss

    def collision_events(self) -> List[CollisionEvent]:
        """Every collision recorded on this vehicle so far, oldest first."""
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
        """Delivery statistics, archived in the run metadata.

        A sensor that dropped frames produced a different measurement stream
        from one that did not, so the counts belong with the results.
        """
        return {
            name: {"received": sensor.received, "dropped": sensor.dropped}
            for name, sensor in self.all().items()
        }

    def destroy(self) -> None:
        for sensor in self.all().values():
            sensor.destroy()


def _spawn(world: Any, blueprint: Any, transform: Any, parent: Any) -> Any:
    actor = world.spawn_actor(blueprint, transform, attach_to=parent)
    if actor is None:  # pragma: no cover - defensive
        raise BlueprintNotFoundError(f"could not spawn {blueprint.id}")
    return actor


def _apply_noise_seed(blueprint, seed: int) -> None:
    """Seed a sensor blueprint's noise stream.

    Sensor noise must depend on the run's seed as well as the vehicle, or every
    repetition of an experiment draws an identical noise sequence and the
    repetitions measure nothing but the deterministic part of the system. This
    was caught by a Phase 6 ablation reporting a +/-0.000 confidence interval.
    """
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
        transform = carla.Transform(
            carla.Location(*config.radar.location),
            carla.Rotation(pitch=config.radar.rotation_pitch_deg),
        )
        blueprint = RadarSensor.build_blueprint(library, config.radar)
        _apply_noise_seed(blueprint, noise_seed)
        actor = _spawn(world, blueprint, transform, vehicle.actor)
        registry.register_sensor(actor, label=f"{vehicle.name}:radar")
        suite.radar = RadarSensor(actor, name=f"{vehicle.name}:radar")

    if config.lidar.enabled:
        transform = carla.Transform(carla.Location(*config.lidar.location))
        blueprint = LidarSensor.build_blueprint(library, config.lidar)
        _apply_noise_seed(blueprint, noise_seed)
        actor = _spawn(world, blueprint, transform, vehicle.actor)
        registry.register_sensor(actor, label=f"{vehicle.name}:lidar")
        suite.lidar = LidarSensor(actor, name=f"{vehicle.name}:lidar")

    if config.imu.enabled:
        actor = _spawn(
            world, ImuSensor.build_blueprint(library, config.imu),
            carla.Transform(), vehicle.actor,
        )
        registry.register_sensor(actor, label=f"{vehicle.name}:imu")
        suite.imu = ImuSensor(actor, name=f"{vehicle.name}:imu")

    if config.gnss.enabled:
        actor = _spawn(
            world, GnssSensor.build_blueprint(library, config.gnss),
            carla.Transform(), vehicle.actor,
        )
        registry.register_sensor(actor, label=f"{vehicle.name}:gnss")
        suite.gnss = GnssSensor(actor, name=f"{vehicle.name}:gnss")

    if config.collision:
        actor = _spawn(
            world, CollisionSensor.build_blueprint(library),
            carla.Transform(), vehicle.actor,
        )
        registry.register_sensor(actor, label=f"{vehicle.name}:collision")
        suite.collision = CollisionSensor(actor, name=f"{vehicle.name}:collision")

    _log.info("%s: attached sensors %s", vehicle.name, sorted(suite.all()))
    return suite
