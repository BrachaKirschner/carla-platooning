"""GNSS wrapper.

Absolute positioning only. The spacing estimate must never be derived by
differencing two GNSS fixes: each carries metre-scale error, and differencing
compounds both into a quantity whose entire budget is two metres. Radar
measures the gap directly and is the only source used for it.

GNSS earns its place for absolute localisation, and from Phase 3 as the
position field carried in V2V messages -- where the receiver's own fix error
and the sender's are genuinely independent.
"""

from __future__ import annotations

import math
from typing import Any, Optional, Tuple

from platoon.config.schema import GnssConfig
from platoon.core.measurements import GnssSample
from platoon.sensors.base import SensorBase

__all__ = ["GnssSensor", "geodetic_to_local"]

#: WGS-84 mean Earth radius, metres.
_EARTH_RADIUS = 6_378_137.0


def geodetic_to_local(
    latitude: float,
    longitude: float,
    altitude: float,
    reference: Tuple[float, float, float],
) -> Tuple[float, float, float]:
    """Project a geodetic fix onto a local tangent plane at ``reference``.

    An equirectangular projection is used rather than a full geodesic
    conversion: over the few kilometres a CARLA map spans, its error is far
    below the sensor noise, and it is exactly invertible, which matters for
    the unit tests. The longitude scaling by ``cos(latitude)`` is what keeps
    east-west distances correct away from the equator.
    """
    ref_lat, ref_lon, ref_alt = reference
    x = math.radians(longitude - ref_lon) * _EARTH_RADIUS * math.cos(math.radians(ref_lat))
    y = math.radians(latitude - ref_lat) * _EARTH_RADIUS
    return (x, y, altitude - ref_alt)


class GnssSensor(SensorBase[GnssSample]):
    """Wraps ``sensor.other.gnss``."""

    blueprint_id = "sensor.other.gnss"

    def convert(self, data: Any) -> GnssSample:
        return GnssSample(
            t=float(getattr(data, "timestamp", 0.0)),
            latitude=float(data.latitude),
            longitude=float(data.longitude),
            altitude=float(data.altitude),
        )

    @staticmethod
    def build_blueprint(blueprint_library: Any, config: GnssConfig) -> Any:
        blueprint = blueprint_library.find(GnssSensor.blueprint_id)
        pairs = (
            ("noise_lat_stddev", config.noise_lat_stddev),
            ("noise_lon_stddev", config.noise_lon_stddev),
            ("noise_alt_stddev", config.noise_alt_stddev),
            ("sensor_tick", config.sensor_tick_s),
        )
        for attribute, value in pairs:
            if blueprint.has_attribute(attribute):
                blueprint.set_attribute(attribute, str(value))
        return blueprint
