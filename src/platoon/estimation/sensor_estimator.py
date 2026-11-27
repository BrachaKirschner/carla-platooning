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

    def update_range(self, gap: float) -> None:
        """Correct range without treating radial Doppler as along-lane speed."""
        if not self._initialised:
            self.reinitialise(gap, 0.0)
            return
        innovation = gap - self._x[0]
        s = self._p[0][0] + self._r_range
        k_gap = self._p[0][0] / s
        k_rate = self._p[1][0] / s
        p00, p01 = self._p[0][0], self._p[0][1]
        self._x[0] += k_gap * innovation
        self._x[1] += k_rate * innovation
        self._p[0][0] -= k_gap * p00
        self._p[0][1] -= k_gap * p01
        self._p[1][0] -= k_rate * p00
        self._p[1][1] -= k_rate * p01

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
    """Per-tick estimator state used by telemetry and sensor scoring."""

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
        """Build an estimator for the selected range sensor.

        ``sensor_range_noise_std`` describes the sensor measurement. The
        filter's assumed noise remains in ``config.range_std``.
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
            front_overhang = max(0.0, self._ego.front_overhang - sensor_mount_x)
            self._associator = LidarTargetAssociator(
                lane_half_width=config.lane_half_width,
                min_height_m=config.lidar_min_height_m,
                max_height_m=config.lidar_max_height_m,
                min_longitudinal_m=max(0.5, front_overhang + 0.25),
                cluster_radius=config.cluster_radius,
                gate_radius=config.track_gate_radius,
                max_dropouts=config.max_dropout_ticks,
                range_noise_std=sensor_range_noise_std,
                # The 120k-point/s production cloud gives the truck rear
                # face ample support.  Requiring four returns rejects the
                # three-point road slabs seen on Town04's tight bend without
                # needlessly discarding sparse but valid rear-face scans.
                min_support=config.lidar_min_support,
            )
            # Lidar has no range-rate measurement: SensorStateEstimator gets
            # it by differencing successive range measurements itself (see
            # `update`), and that differencing amplifies range noise rather
            # than measuring rate directly. Propagating one range_std through
            # a two-point finite difference gives sqrt(2)*range_std/dt; using
            # the larger of that and the configured value means a config that
            # under-states this can never make the filter over-trust a
            # differenced measurement.
            derived_rate_std = (
                math.sqrt(2.0)
                * sensor_range_noise_std
                / max(config.dt_hint, 1e-3)
            )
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
        self._current_measurement_time: Optional[float] = None
        self._last_scan_frame: Optional[int] = None
        self._last_raw_gap: Optional[float] = None
        self._track_confirmation_pending = False
        self._far_candidate_rejections = 0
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

        # A discontinuous cluster is only a candidate.  One matching scan is
        # required before it can replace the controlled target.  Without this
        # confirmation a single LiDAR road slab on a bend reinitialised the
        # gap filter from about 20 m to 49 m and destabilised the controller.
        accepted = bool(
            result is not None
            and result.target is not None
            and result.continued
        )
        if result is not None and result.target is not None:
            measurement_time = (
                self._current_measurement_time
                if self._current_measurement_time is not None
                else now
            )
            gap = self._to_bumper_gap(result.target.longitudinal)
            if self._perception_source == "lidar":
                # LiDAR has no Doppler channel.  The filter below estimates
                # rate from successive range innovations; a one-scan finite
                # difference is too noisy to initialise a new track safely.
                range_rate = 0.0
            else:
                range_rate = result.target.range_rate
            bearing = math.atan2(
                result.target.lateral, result.target.longitudinal
            )
            range_only = (
                # LiDAR has no Doppler channel.  Feeding a one-frame finite
                # difference in as if it were an independent rate sensor
                # amplifies centimetre-level range noise by 1/dt.  The
                # constant-velocity filter infers rate correctly from its
                # sequence of range innovations.
                self._perception_source == "lidar"
                or (
                    self._perception_source == "radar"
                    and (abs(self._yaw_rate) > 0.05 or abs(bearing) > 0.05)
                )
            )
            far_lidar_candidate = bool(
                self._perception_source == "lidar"
                and not result.continued
                and self._filter.initialised
                and gap > self._filter.gap + self._cfg.track_gate_radius
                and self._far_candidate_rejections
                < 3 * self._cfg.max_dropout_ticks
            )
            if far_lidar_candidate:
                # Do not let a bend-induced far road slab become the track
                # reference on the next scan.  The confirmed filter continues
                # predicting while each implausible candidate is discarded;
                # the real rear face can therefore be reacquired immediately.
                self._far_candidate_rejections += 1
                self._track_confirmation_pending = False
                self._associator.discard_candidate()
            elif not result.continued:
                # Keep predicting the confirmed track while this candidate is
                # checked by the next scan.  This also gives a real cut-in a
                # bounded one-frame (50 ms at 20 Hz) confirmation delay.
                self._track_confirmation_pending = True
                if not self._filter.initialised:
                    self._filter.reset()
            elif (
                self._track_confirmation_pending
                or self._misses > self._cfg.max_dropout_ticks
                or not self._filter.initialised
            ):
                # A re-acquisition after a long gap is a new track, not a
                # continuation: keeping the old covariance would make the
                # filter distrust a perfectly good measurement.
                self._filter.reinitialise(gap, range_rate)
                self._track_confirmation_pending = False
                self._far_candidate_rejections = 0
            elif range_only:
                # CARLA radar velocity is radial.  On a bend it contains the
                # changing line-of-sight geometry and is not the derivative
                # of the lane-centre gap regulated by the controller.
                self._filter.update_range(gap)
                self._far_candidate_rejections = 0
            else:
                self._filter.update(gap, range_rate)
                self._far_candidate_rejections = 0
            # Staleness describes receipt of sensor candidates, even while a
            # discontinuous candidate is waiting for its confirmation scan.
            self._last_measurement_time = measurement_time
            if accepted:
                self._last_raw_gap = gap
                self._misses = 0
            else:
                self._misses += 1
            raw_gap = gap
        elif result is not None:
            # A new scan arrived but contained no associated target.
            self._misses += 1
            if self._misses > self._cfg.max_dropout_ticks:
                self._filter.reset()
            raw_gap = float("nan")
        else:
            # No new scan: prediction advances, but a cached callback must not
            # be counted as an additional perception miss.
            raw_gap = float("nan")

        staleness = (
            0.0 if self._last_measurement_time is None
            else max(0.0, now - self._last_measurement_time)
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
            associated=accepted,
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
            if scan is None or scan.frame == self._last_scan_frame:
                return None
            self._last_scan_frame = scan.frame
            self._current_measurement_time = scan.t
            return self._associator.associate(
                scan.points,
                ego_speed=ego.speed,
                yaw_rate=self._yaw_rate,
                sensor_height_m=self._mount_height,
                dt=self._cfg.dt_hint,
            )
        scan: Optional[RadarScan] = self._sensors.radar_scan()
        if scan is None or scan.frame == self._last_scan_frame:
            return None
        self._last_scan_frame = scan.frame
        self._current_measurement_time = scan.t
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
        front_overhang = self._ego.front_overhang - self._mount_x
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
        self._current_measurement_time = None
        self._last_scan_frame = None
        self._last_raw_gap = None
        self._track_confirmation_pending = False
        self._far_candidate_rejections = 0
        self._misses = 0
        self._diagnostics = EstimatorDiagnostics()

    def __repr__(self) -> str:  # pragma: no cover - diagnostic
        return f"SensorStateEstimator(ego={self._ego.name})"
