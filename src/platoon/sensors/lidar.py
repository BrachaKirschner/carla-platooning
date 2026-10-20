"""LiDAR sensor wrapper.

Unlike radar, ``sensor.lidar.ray_cast`` reports position only: a raw point
cloud with no velocity field. Two consequences follow, both handled in
:mod:`platoon.estimation.association` rather than here:

* range rate must be obtained by differencing the associated target's range
  across consecutive frames, not read from the return;
* clutter cannot be rejected by ground speed, since there is no speed to
  read. Height above the road surface is the substitute discriminant: guard
  rails and gantries sit outside the band a truck's rear face occupies.

``raw_data`` is read as a flat ``float32`` buffer of ``(x, y, z, intensity)``
quadruples via ``numpy.frombuffer``, matching CARLA's own documented layout.
Converting per point through a Python object, as :class:`RadarDetection`
does for radar, would make clustering a single frame -- tens of thousands of
points at this sensor's default rate -- the dominant per-tick cost.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from platoon.config.schema import LidarConfig
from platoon.core.measurements import LidarScan
from platoon.sensors.base import SensorBase

__all__ = ["LidarSensor"]

#: Values per point in CARLA's raw lidar buffer: x, y, z, intensity.
_POINT_STRIDE = 4


class LidarSensor(SensorBase[LidarScan]):
    """Wraps ``sensor.lidar.ray_cast``."""

    blueprint_id = "sensor.lidar.ray_cast"

    def convert(self, data: Any) -> LidarScan:
        points = np.frombuffer(bytes(data.raw_data), dtype=np.float32).reshape(-1, _POINT_STRIDE)
        return LidarScan(
            t=float(getattr(data, "timestamp", 0.0)),
            frame=int(getattr(data, "frame", 0)),
            points=points,
        )

    @staticmethod
    def build_blueprint(blueprint_library: Any, config: LidarConfig) -> Any:
        """Configure a lidar blueprint from the schema."""
        blueprint = blueprint_library.find(LidarSensor.blueprint_id)
        for attribute, value in (
            ("channels", config.channels),
            ("range", config.range_m),
            ("points_per_second", config.points_per_second),
            ("rotation_frequency", config.rotation_frequency_hz),
            ("upper_fov", config.upper_fov_deg),
            ("lower_fov", config.lower_fov_deg),
            ("dropoff_general_rate", config.dropoff_general_rate),
            ("noise_stddev", config.noise_stddev),
            ("sensor_tick", config.sensor_tick_s),
        ):
            if blueprint.has_attribute(attribute):
                blueprint.set_attribute(attribute, str(value))
        return blueprint
