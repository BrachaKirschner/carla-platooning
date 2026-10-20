"""Radar sensor wrapper.

Radar is the primary gap sensor: it reports range and radial velocity
natively, so no clustering or tracking front-end is needed to obtain the two
quantities the controller actually consumes, and it degrades gracefully under
the partial occlusion a cut-in produces.

Sign convention
---------------
``carla.RadarDetection.velocity`` is documented as "the velocity of the
detected object towards the sensor", which does not unambiguously fix a sign,
and the answer has differed between CARLA releases. The distinction is not
cosmetic: range rate feeds the controller's derivative term, so a sign error
turns damping into positive feedback and the platoon oscillates until it
crashes. It would present as "the controller is badly tuned".

Rather than assume, :class:`RadarSignConvention` **measures it**. While the
ego is moving, most returns in a road scene are static infrastructure -- guard
rails, signs, road surface -- whose radial velocity magnitude must equal the
ego's own speed. The sign of the median return therefore reveals the
convention directly, with no ground-truth access and no manual configuration.
The result is logged and recorded in the run metadata.
"""

from __future__ import annotations

import math
import statistics
from typing import Any, List, Optional, Sequence

from platoon.config.schema import RadarConfig
from platoon.core.measurements import RadarDetection, RadarScan
from platoon.sensors.base import SensorBase
from platoon.telemetry.console import get_logger

__all__ = ["RadarSensor", "RadarSignConvention"]

_log = get_logger(__name__)


#: A static return's radial velocity magnitude equals the ego's speed, so its
#: ratio to ego speed is ~1. The band is wide enough to tolerate azimuth
#: cosine loss and noise, and narrow enough to exclude the predecessor (~0).
_STATIC_RATIO_MIN = 0.5
_STATIC_RATIO_MAX = 1.6


class RadarSignConvention:
    """Resolves the sign of ``RadarDetection.velocity`` empirically.

    ``range_rate = sign * detection.velocity``, where ``sign`` is +1 if the
    field is already d(range)/dt and -1 if it is positive-when-approaching.
    """

    #: CARLA's documented reading: positive velocity means closing, so the
    #: range rate is its negation. Treated as a hypothesis, not a fact.
    DEFAULT_SIGN = -1.0

    def __init__(self, min_speed: float = 3.0, samples_required: int = 20) -> None:
        self._sign = self.DEFAULT_SIGN
        self._min_speed = min_speed
        self._samples_required = samples_required
        self._samples: List[float] = []
        self._resolved = False

    def observe(self, detections: Sequence[RadarDetection], ego_speed: float) -> None:
        """Accumulate evidence from one scan.

        Only near-boresight returns are used: a return at large azimuth has a
        radial velocity scaled by ``cos(azimuth)``, which would blur the
        comparison against the ego's speed.
        """
        if self._resolved or ego_speed < self._min_speed or not detections:
            return
        boresight = [
            detection.velocity / math.cos(detection.azimuth)
            for detection in detections
            if abs(detection.azimuth) < 0.15 and abs(math.cos(detection.azimuth)) > 0.5
        ]
        if not boresight:
            return
        # The median is robust to the minority of returns that are genuinely
        # moving vehicles rather than static infrastructure.
        ratios = [value / ego_speed for value in boresight]
        static = [r for r in ratios if _STATIC_RATIO_MIN <= abs(r) <= _STATIC_RATIO_MAX]
        if not static:
            # Every boresight return is moving with the ego: nothing static to
            # calibrate against on this scan. Waiting is correct; guessing is not.
            return
        self._samples.append(statistics.median(static))
        if len(self._samples) >= self._samples_required:
            self._resolve()

    def _resolve(self) -> None:
        ratio = statistics.median(self._samples)
        # A static return seen by a sensor closing on it at ego speed reports
        # |velocity| ~ ego_speed. The sign of that ratio is the convention.
        measured = -1.0 if ratio > 0 else 1.0
        self._resolved = True
        if abs(abs(ratio) - 1.0) > 0.5:
            _log.warning(
                "radar velocity sign check inconclusive (median ratio %.2f, "
                "expected magnitude ~1). Keeping the default convention; verify "
                "the range-rate sign before trusting the derivative term.", ratio,
            )
            return
        if measured != self._sign:
            _log.warning(
                "radar velocity sign convention differs from the documented one "
                "(measured ratio %.2f): using range_rate = %+.0f * velocity. "
                "The assumed sign would have inverted the controller's damping.",
                ratio, measured,
            )
        else:
            _log.info(
                "radar velocity sign convention confirmed empirically "
                "(median ratio %.2f): range_rate = %+.0f * velocity",
                ratio, measured,
            )
        self._sign = measured

    def range_rate(self, detection: RadarDetection) -> float:
        """Radial range rate of a detection, m/s. Negative means closing."""
        return self._sign * detection.velocity

    @property
    def sign(self) -> float:
        return self._sign

    @property
    def resolved(self) -> bool:
        return self._resolved

    def report(self) -> dict:
        """Provenance for the run metadata."""
        return {
            "sign": self._sign,
            "resolved_empirically": self._resolved,
            "samples": len(self._samples),
            "median_ratio": (
                round(statistics.median(self._samples), 4) if self._samples else None
            ),
        }


class RadarSensor(SensorBase[RadarScan]):
    """Wraps ``sensor.other.radar``."""

    blueprint_id = "sensor.other.radar"

    def __init__(self, actor: Any, name: str = "radar") -> None:
        super().__init__(actor, name)
        self.convention = RadarSignConvention()

    def convert(self, data: Any) -> RadarScan:
        detections = tuple(
            RadarDetection(
                depth=float(detection.depth),
                azimuth=float(detection.azimuth),
                altitude=float(detection.altitude),
                velocity=float(detection.velocity),
            )
            for detection in data
        )
        return RadarScan(
            t=float(getattr(data, "timestamp", 0.0)),
            frame=int(getattr(data, "frame", 0)),
            detections=detections,
        )

    def poll(self, frame: int) -> Optional[RadarScan]:  # type: ignore[override]
        return super().poll(frame)

    def observe_convention(self, scan: Optional[RadarScan], ego_speed: float) -> None:
        """Feed a scan to the sign-convention resolver.

        Called during warm-up, when the vehicles are already moving but no
        control decisions depend on the answer yet.
        """
        if scan is not None:
            self.convention.observe(scan.detections, ego_speed)

    @staticmethod
    def build_blueprint(blueprint_library: Any, config: RadarConfig) -> Any:
        """Configure a radar blueprint from the schema."""
        blueprint = blueprint_library.find(RadarSensor.blueprint_id)
        for attribute, value in (
            ("horizontal_fov", config.horizontal_fov_deg),
            ("vertical_fov", config.vertical_fov_deg),
            ("range", config.range_m),
            ("points_per_second", config.points_per_second),
            ("sensor_tick", config.sensor_tick_s),
        ):
            if blueprint.has_attribute(attribute):
                blueprint.set_attribute(attribute, str(value))
        return blueprint
