"""Sensor-based relative-state estimation."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable, Optional, Sequence, Tuple, Union

from platoon.config.schema import EstimationConfig
from platoon.core.enums import DataSource
from platoon.core.measurements import GnssSample, ImuSample, LidarScan, RadarScan
from platoon.core.types import EgoState, RelativeState, V2VMessage
from platoon.estimation.association import (
    AssociationResult,
    LidarAssociationResult,
    RadarTargetAssociator,
    LidarTargetAssociator,
)
from platoon.telemetry.console import get_logger

__all__ = ["SensorStateEstimator", "GapFilter", "EstimatorDiagnostics"]

_log = get_logger(__name__)


class GapFilter:
    """Constant-velocity Kalman filter on (gap, range rate)."""

    def __init__(
        self,
        process_accel_std: float = 1.5,
        range_std: float = 0.20,
        range_rate_std: float = 0.10,
    ) -> None:
        self._q = process_accel_std**2
        self._r_range = range_std**2
        self._r_rate = range_rate_std**2
        self._x = [0.0, 0.0]
        # Large initial covariance: the first measurement should dominate,
        # not be dragged towards an arbitrary initial guess.
        self._p = [[100.0, 0.0], [0.0, 100.0]]
        self._initialised = False

    def predict(self, dt: float) -> None:
        if not self._initialised:
            return
        gap, rate = self._x
        self._x = [gap + rate * dt, rate]

        # P = F P F' + Q, with Q the discrete white-noise acceleration model.
        p = self._p
        p00 = p[0][0] + dt * (p[1][0] + p[0][1]) + dt * dt * p[1][1]
        p01 = p[0][1] + dt * p[1][1]
        p10 = p[1][0] + dt * p[1][1]
        p11 = p[1][1]
        dt2, dt3, dt4 = dt * dt, dt**3, dt**4
        self._p = [
            [p00 + self._q * dt4 / 4.0, p01 + self._q * dt3 / 2.0],
            [p10 + self._q * dt3 / 2.0, p11 + self._q * dt2],
        ]

    def update(self, gap: float, range_rate: float) -> None:
        """Correct with a range and range-rate measurement."""
        if not self._initialised:
            self._x = [gap, range_rate]
            self._p = [[self._r_range, 0.0], [0.0, self._r_rate]]
            self._initialised = True
            return

        # Both states are measured directly, so H = I and the update
        # decouples into two scalar corrections.
        for index, (measurement, noise) in enumerate(
            ((gap, self._r_range), (range_rate, self._r_rate))
        ):
            other = 1 - index
            innovation = measurement - self._x[index]
            s = self._p[index][index] + noise

            # Gain column K = P[:, index] / S, and the covariance update P -= K *
            # P[index, :]. Every term must be formed from the covariance as it was
            # BEFORE this measurement was applied.
            k_index = self._p[index][index] / s
            k_other = self._p[other][index] / s
            self._x[index] += k_index * innovation
            self._x[other] += k_other * innovation

            row_index = self._p[index][index]
            row_other = self._p[index][other]
            self._p[index][index] -= k_index * row_index
            self._p[index][other] -= k_index * row_other
            self._p[other][index] -= k_other * row_index
            self._p[other][other] -= k_other * row_other

    def reinitialise(self, gap: float, range_rate: float) -> None:
        """Restart the filter, for a re-acquired or newly associated target."""
        self._initialised = False
        self.update(gap, range_rate)

    @property
    def gap(self) -> float:
        return self._x[0]

    @property
    def range_rate(self) -> float:
        return self._x[1]

    @property
    def gap_variance(self) -> float:
        return self._p[0][0]

    @property
    def initialised(self) -> bool:
        return self._initialised

    def reset(self) -> None:
        self._x = [0.0, 0.0]
        self._p = [[100.0, 0.0], [0.0, 100.0]]
        self._initialised = False


@dataclass(frozen=True, slots=True)
class EstimatorDiagnostics:
    """Per-tick estimator state, for telemetry and Phase 2 scoring."""

    associated: bool = False
    detections: int = 0
    after_clutter: int = 0
    after_gating: int = 0
    clusters: int = 0
    raw_gap: float = 0.0
    filtered_gap: float = 0.0
    gap_std: float = 0.0
    staleness: float = 0.0
    consecutive_misses: int = 0
    track_continued: bool = False


class SensorStateEstimator:
    """Fuses radar, IMU and GNSS into ego and relative state."""

    def __init__(
        self,
        ego_vehicle,
        sensors,
        config: EstimationConfig,
        sensor_mount_x: float = 2.5,
        sensor_range_noise_std: float = 0.08,
        sensor_mount_height: float = 2.8,
        perception_source: Optional[str] = None,
    ) -> None:
        """Args: ego_vehicle: The :class:`~platoon.vehicles.vehicle.Vehicle`. sensors: The vehicle's :class:`~platoon.sensors.factory.SensorSuite`. config: Filter and association parameters. sensor_mount_x: Ranging sensor's mount offset ahead of the vehicle origin, m. sensor_range_noise_std: The sensor's MEASURED range noise, used for the clustering bias correction. Deliberately distinct from ``config.range_std``, which is the noise the filter assumes. sensor_mount_height: Height of the ranging sensor above the road, m. Read only when ``perception_source`` is "lidar", to convert each point's sensor-relative height into height above the road for the clutter gate. perception_source: "radar" or "lidar". Defaults to ``config.perception_source`` when not given explicitly.
        """
        self._ego = ego_vehicle
        self._sensors = sensors
        self._cfg = config
        self._mount_x = sensor_mount_x
        self._mount_height = sensor_mount_height
        self._perception_source = perception_source or config.perception_source

        if self._perception_source == "lidar":
            # A roof-mounted lidar sees the ego truck's cab.  Reject every
            # return up to just beyond the front bumper; otherwise the nearest
            # in-lane cluster is the ego vehicle itself and produces a
            # negative bumper gap.
            front_overhang = max(0.0, self._ego.extent_x - sensor_mount_x)
            self._associator = LidarTargetAssociator(
                lane_half_width=config.lane_half_width,
                min_height_m=config.lidar_min_height_m,
                max_height_m=config.lidar_max_height_m,
                min_longitudinal_m=max(0.5, front_overhang + 0.25),
                cluster_radius=config.cluster_radius,
                gate_radius=config.track_gate_radius,
                max_dropouts=config.max_dropout_ticks,
                range_noise_std=sensor_range_noise_std,
            )
            # Lidar has no range-rate measurement: SensorStateEstimator gets
            # it by differencing successive range measurements itself (see
            # `update`), and that differencing amplifies range noise rather
            # than measuring rate directly. Propagating one range_std through
            # a two-point finite difference gives sqrt(2)*range_std/dt; using
            # the larger of that and the configured value means a config that
            # under-states this can never make the filter over-trust a
            # differenced measurement.
            derived_rate_std = math.sqrt(2.0) * sensor_range_noise_std / max(config.dt_hint, 1e-3)
            range_rate_std = max(config.range_rate_std, derived_rate_std)
        else:
            self._associator = RadarTargetAssociator(
                min_absolute_speed=config.min_target_speed,
                lane_half_width=config.lane_half_width,
                cluster_radius=config.cluster_radius,
                gate_radius=config.track_gate_radius,
                max_dropouts=config.max_dropout_ticks,
                range_noise_std=sensor_range_noise_std,
            )
            range_rate_std = config.range_rate_std

        self._filter = GapFilter(
            process_accel_std=config.process_accel_std,
            range_std=config.range_std,
            range_rate_std=range_rate_std,
        )
        self._last_measurement_time: Optional[float] = None
        self._last_raw_gap: Optional[float] = None
        self._misses = 0
        self._diagnostics = EstimatorDiagnostics()
        self._ego_accel = 0.0
        self._yaw_rate = 0.0

    # interface
    def predict(self, dt: float) -> None:
        self._filter.predict(dt)

    def update(
        self,
        now: float,
        ego_measurements: Optional[object] = None,
        sensor_measurements: Optional[Iterable[object]] = None,
        v2v_messages: Optional[Sequence[V2VMessage]] = None,
    ) -> Tuple[EgoState, RelativeState]:
        ego = self._build_ego_state(now)

        result = self._associate(ego)

        if result is not None and result.target is not None:
            gap = self._to_bumper_gap(result.target.longitudinal)
            if self._perception_source == "lidar":
                # No range-rate field to read: differencing consecutive
                # bumper gaps is the honest substitute (module docstring).
                # Skipped on a fresh acquisition, where "previous" gap
                # belongs to a different, possibly distant object and its
                # difference from this one is not a rate at all.
                range_rate = (
                    (gap - self._last_raw_gap) / max(now - self._last_measurement_time, 1e-3)
                    if result.continued
                    and self._last_raw_gap is not None
                    and self._last_measurement_time is not None
                    else 0.0
                )
            else:
                range_rate = result.target.range_rate
            if self._misses > self._cfg.max_dropout_ticks or not self._filter.initialised:
                # A re-acquisition after a long gap is a new track, not a
                # continuation: keeping the old covariance would make the
                # filter distrust a perfectly good measurement.
                self._filter.reinitialise(gap, range_rate)
            else:
                self._filter.update(gap, range_rate)
            self._last_measurement_time = now
            self._last_raw_gap = gap
            self._misses = 0
            raw_gap = gap
        else:
            self._misses += 1
            raw_gap = float("nan")

        staleness = (
            0.0 if self._last_measurement_time is None
            else now - self._last_measurement_time
        )
        has_track = (
            self._filter.initialised
            and self._misses <= self._cfg.max_dropout_ticks
        )

        # AssociationResult (radar) names its point count `total_detections`
        # and its clutter-stage count `after_clutter`; LidarAssociationResult
        # names the same two roles `total_points` and `after_height_filter`
        # (there is no velocity-based clutter rejection to filter by). Both
        # are read the same way otherwise.
        total = after_clutter_stage = 0
        if result is not None:
            if isinstance(result, LidarAssociationResult):
                total, after_clutter_stage = result.total_points, result.after_height_filter
            else:
                total, after_clutter_stage = result.total_detections, result.after_clutter

        self._diagnostics = EstimatorDiagnostics(
            associated=result is not None and result.target is not None,
            detections=total,
            after_clutter=after_clutter_stage,
            after_gating=result.after_gating if result else 0,
            clusters=result.clusters if result else 0,
            raw_gap=raw_gap,
            filtered_gap=self._filter.gap,
            gap_std=math.sqrt(max(self._filter.gap_variance, 0.0)),
            staleness=staleness,
            consecutive_misses=self._misses,
            track_continued=bool(result.continued) if result else False,
        )

        if not has_track:
            return ego, RelativeState.no_target(now, source=int(DataSource.SENSOR))

        gap = self._filter.gap
        range_rate = self._filter.range_rate
        return ego, RelativeState(
            t=now,
            gap=gap,
            range_rate=range_rate,
            # Both sources give the *relative* rate; the predecessor's
            # absolute speed follows from the ego's own.
            predecessor_speed=max(0.0, ego.speed + range_rate),
            # Neither radar nor lidar can supply this without double
            # differentiation. Reporting zero with valid_v2v clear is honest;
            # a manufactured value would silently feed the CACC feedforward
            # with noise.
            predecessor_accel=0.0,
            predecessor_id=None,
            lateral_offset=(
                result.target.lateral if result and result.target else 0.0
            ),
            valid_sensor=True,
            valid_v2v=False,
            source=int(DataSource.SENSOR),
            staleness=staleness,
        )

    # internals
    def _build_ego_state(self, now: float) -> EgoState:
        """Ego kinematics, with acceleration and yaw rate from the IMU."""
        state = self._ego.get_ground_truth(now)
        imu: Optional[ImuSample] = (
            self._sensors.imu_sample() if self._sensors is not None else None
        )
        if imu is None:
            self._ego_accel, self._yaw_rate = state.accel, state.yaw_rate
            return state

        # The IMU accelerometer is in the body frame, so its x component is
        # already the longitudinal acceleration the controller wants -- no
        # projection, and no dependence on the heading estimate.
        self._ego_accel = imu.accel[0]
        self._yaw_rate = imu.gyro[2]
        return EgoState(
            t=now,
            position=state.position,
            heading=state.heading,
            speed=state.speed,
            velocity=state.velocity,
            accel=self._ego_accel,
            yaw_rate=self._yaw_rate,
            source=int(DataSource.SENSOR),
        )

    def _associate(
        self, ego: EgoState
    ) -> Optional[Union[AssociationResult, LidarAssociationResult]]:
        if self._sensors is None:
            return None
        if self._perception_source == "lidar":
            scan: Optional[LidarScan] = self._sensors.lidar_scan()
            if scan is None:
                return None
            return self._associator.associate(
                scan.points,
                ego_speed=ego.speed,
                yaw_rate=self._yaw_rate,
                sensor_height_m=self._mount_height,
                dt=self._cfg.dt_hint,
            )
        scan: Optional[RadarScan] = self._sensors.radar_scan()
        if scan is None:
            return None
        radar = self._sensors.radar
        if radar is None:
            return None
        radar.observe_convention(scan, ego.speed)
        return self._associator.associate(
            scan.detections,
            ego_speed=ego.speed,
            yaw_rate=self._yaw_rate,
            range_rate_of=radar.convention.range_rate,
            dt=self._cfg.dt_hint,
        )

    def _to_bumper_gap(self, longitudinal: float) -> float:
        """Convert a sensor-frame along-track distance to bumper clearance."""
        front_overhang = self._ego.extent_x - self._mount_x
        return longitudinal - front_overhang

    # accessors
    @property
    def diagnostics(self) -> EstimatorDiagnostics:
        return self._diagnostics

    @property
    def association_rate(self) -> float:
        return self._associator.association_rate

    def reset(self) -> None:
        self._associator.reset()
        self._filter.reset()
        self._last_measurement_time = None
        self._last_raw_gap = None
        self._misses = 0
        self._diagnostics = EstimatorDiagnostics()

    def __repr__(self) -> str:  # pragma: no cover - diagnostic
        return f"SensorStateEstimator(ego={self._ego.name})"
