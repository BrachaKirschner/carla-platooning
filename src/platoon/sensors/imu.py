"""IMU wrapper."""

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
