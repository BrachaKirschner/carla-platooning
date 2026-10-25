"""Sensor measurement types."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Tuple

import numpy as np

__all__ = [
    "RadarDetection",
    "RadarScan",
    "LidarScan",
    "ImuSample",
    "GnssSample",
    "CollisionEvent",
    "SensorFrame",
]


@dataclass(frozen=True, slots=True)
class RadarDetection:
    """One radar return, in the sensor's spherical frame."""

    depth: float
    azimuth: float
    altitude: float
    velocity: float

    def to_cartesian(self) -> Tuple[float, float, float]:
        """Convert to the sensor's Cartesian frame (x forward, y right, z up)."""
        horizontal = self.depth * math.cos(self.altitude)
        return (
            horizontal * math.cos(self.azimuth),
            horizontal * math.sin(self.azimuth),
            self.depth * math.sin(self.altitude),
        )

    @property
    def lateral_offset(self) -> float:
        """Signed lateral distance from the sensor axis, metres (+ = right)."""
        return self.depth * math.cos(self.altitude) * math.sin(self.azimuth)

    @property
    def longitudinal_range(self) -> float:
        """Along-axis component of the range, metres."""
        return self.depth * math.cos(self.altitude) * math.cos(self.azimuth)


@dataclass(frozen=True, slots=True)
class RadarScan:
    """One radar frame."""

    t: float
    frame: int
    detections: Sequence[RadarDetection] = field(default_factory=tuple)

    def __len__(self) -> int:
        return len(self.detections)

    @property
    def is_empty(self) -> bool:
        return not self.detections


@dataclass(frozen=True, slots=True)
class LidarScan:
    """One LiDAR frame, in the sensor's Cartesian frame (x forward, y right, z up).

    Unlike radar, a LiDAR frame is thousands of points, so it is held as one
    ``(N, 4)`` numpy array of ``(x, y, z, intensity)`` rather than as N Python
    objects -- the per-point dataclass style used for radar detections would
    make clustering a whole frame the dominant cost of every tick. Points
    carry no velocity: :mod:`platoon.estimation.association` must obtain range
    rate by differencing across frames, not by reading a field.
    """

    t: float
    frame: int
    points: np.ndarray = field(default_factory=lambda: np.empty((0, 4), dtype=np.float32))

    def __len__(self) -> int:
        return int(self.points.shape[0])

    @property
    def is_empty(self) -> bool:
        return self.points.shape[0] == 0


@dataclass(frozen=True, slots=True)
class ImuSample:
    """Inertial measurement, in the vehicle body frame.

    ``accel`` is the raw accelerometer reading and therefore **includes the
    gravity reaction**: a level, stationary vehicle reads about +9.81 m/s^2 on
    the z axis, not zero. The sensor wrapper removes it; consumers receive
    ``longitudinal_accel`` already corrected.
    """

    t: float
    accel: Tuple[float, float, float]
    gyro: Tuple[float, float, float]
    compass: float = 0.0

    @property
    def longitudinal_accel(self) -> float:
        """Body-x acceleration, m/s^2. Gravity is removed by the wrapper."""
        return self.accel[0]

    @property
    def yaw_rate(self) -> float:
        """Body-z angular rate, rad/s."""
        return self.gyro[2]


@dataclass(frozen=True, slots=True)
class GnssSample:
    """Absolute position fix."""

    t: float
    latitude: float
    longitude: float
    altitude: float


@dataclass(frozen=True, slots=True)
class CollisionEvent:
    """A collision reported by CARLA's collision sensor.

    Recorded because "zero collisions" is a safety KPI, and inferring
    collisions from a negative gap in post-processing would miss impacts with
    anything other than the tracked predecessor.
    """

    t: float
    frame: int
    other_actor_id: int
    other_type_id: str
    impulse: Tuple[float, float, float]

    @property
    def magnitude(self) -> float:
        return math.sqrt(sum(component * component for component in self.impulse))


@dataclass(frozen=True, slots=True)
class SensorFrame:
    """All measurements available to one vehicle at one tick.

    Bundling them keeps the estimator's ``update`` signature stable as sensors
    are added, and makes the per-tick measurement set a single loggable object.
    """

    t: float
    frame: int
    radar: Optional[RadarScan] = None
    lidar: Optional[LidarScan] = None
    imu: Optional[ImuSample] = None
    gnss: Optional[GnssSample] = None
    collisions: Sequence[CollisionEvent] = field(default_factory=tuple)

    @property
    def has_radar(self) -> bool:
        return self.radar is not None and not self.radar.is_empty

    @property
    def has_lidar(self) -> bool:
        return self.lidar is not None and not self.lidar.is_empty
