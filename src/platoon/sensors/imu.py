"""IMU wrapper.

One correction matters here. CARLA's accelerometer reports **proper
acceleration**, which includes the gravity reaction: a level, stationary
vehicle reads about +9.81 m/s^2 on the body z axis, not zero. On a grade the
component leaks into body x as ``g*sin(pitch)``.

Feeding that straight into the longitudinal channel would give a stationary
truck on a 5% grade an apparent 0.49 m/s^2 of acceleration -- comparable to
the entire rolling resistance term the control mapper is trying to model, and
biased in the direction that makes gap control worst. The wrapper removes the
gravity projection using the vehicle's measured pitch.
"""

from __future__ import annotations

import math
from typing import Any, Optional

from platoon.config.schema import ImuConfig
from platoon.core.measurements import ImuSample
from platoon.sensors.base import SensorBase

__all__ = ["ImuSensor"]

#: Standard gravity, m/s^2.
_G = 9.81


class ImuSensor(SensorBase[ImuSample]):
    """Wraps ``sensor.other.imu``."""

    blueprint_id = "sensor.other.imu"

    def __init__(self, actor: Any, name: str = "imu") -> None:
        super().__init__(actor, name)
        self._pitch = 0.0

    def set_pitch(self, pitch_rad: float) -> None:
        """Publish the vehicle pitch used for gravity removal.

        Supplied by the vehicle wrapper each tick. On flat ground it is zero
        and the correction vanishes; on a grade it is what keeps the
        longitudinal channel honest.
        """
        self._pitch = pitch_rad

    def convert(self, data: Any) -> ImuSample:
        accelerometer = data.accelerometer
        gyroscope = data.gyroscope
        # Proper acceleration minus the gravity reaction projected onto body x.
        # A nose-up pitch produces a negative body-x gravity component.
        ax = float(accelerometer.x) + _G * math.sin(self._pitch)
        return ImuSample(
            t=float(getattr(data, "timestamp", 0.0)),
            accel=(ax, float(accelerometer.y), float(accelerometer.z) - _G),
            gyro=(float(gyroscope.x), float(gyroscope.y), float(gyroscope.z)),
            compass=float(getattr(data, "compass", 0.0)),
        )

    @staticmethod
    def build_blueprint(blueprint_library: Any, config: ImuConfig) -> Any:
        blueprint = blueprint_library.find(ImuSensor.blueprint_id)
        pairs = (
            ("noise_accel_stddev_x", config.noise_accel_stddev[0]),
            ("noise_accel_stddev_y", config.noise_accel_stddev[1]),
            ("noise_accel_stddev_z", config.noise_accel_stddev[2]),
            ("noise_gyro_stddev_x", config.noise_gyro_stddev[0]),
            ("noise_gyro_stddev_y", config.noise_gyro_stddev[1]),
            ("noise_gyro_stddev_z", config.noise_gyro_stddev[2]),
            ("noise_gyro_bias_x", config.noise_gyro_bias[0]),
            ("noise_gyro_bias_y", config.noise_gyro_bias[1]),
            ("noise_gyro_bias_z", config.noise_gyro_bias[2]),
            ("sensor_tick", config.sensor_tick_s),
        )
        for attribute, value in pairs:
            if blueprint.has_attribute(attribute):
                blueprint.set_attribute(attribute, str(value))
        return blueprint
