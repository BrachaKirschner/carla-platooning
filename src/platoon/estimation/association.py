"""Radar target association: deciding which returns are the predecessor.

This is the hard problem in Phase 2, and the one that silently ruins
sensor-driven platooning if treated as an afterthought. A radar scan on a
highway contains returns from guard rails, overhead gantries, signs, the road
surface, and vehicles in adjacent lanes. Associating the wrong return closes
the control loop around a stationary object, and the follower brakes to a stop
behind a barrier while the telemetry shows a perfectly tracked "gap".

Four filters are applied in order, each rejecting a specific failure mode.

**1. Absolute-speed clutter rejection.** A static object's radial velocity
relative to a sensor closing on it equals the ego's own speed. Adding the
ego's speed back therefore recovers each return's *ground* speed, and anything
near zero is infrastructure. This is how automotive radar separates targets
from clutter, and it is far more robust than a range or intensity threshold
because it uses the one quantity radar measures directly and precisely.

**2. Curvature-aware lateral gating.** The failure a straight-ahead gate
produces is specific and severe: on a curve the predecessor sits at a large
azimuth while the guard rail on the inside of the bend sits directly ahead, so
a "nearest return near boresight" heuristic locks onto the barrier exactly
when the platoon most needs the vehicle. The gate is therefore applied about
the *predicted lane arc*, reconstructed from the ego's yaw rate and speed,
rather than about the sensor axis.

**3. Clustering, with an order-statistic bias correction.** A single vehicle
produces many returns. They are grouped by proximity in the
along-track/cross-track plane, and each cluster's range is taken as the minimum
over its members -- the nearest point of the vehicle, which is what
bumper-to-bumper spacing is defined on.

Taking a minimum over *noisy* measurements introduces a systematic bias, and it
is not small. The minimum of N samples drawn about a true value with standard
deviation sigma has expectation below that value by roughly ``1.16 * sigma``
for N = 5 -- with 0.08 m range noise that is a **9 cm underestimate of the gap
on every single tick**, in the dangerous direction. It survives any amount of
temporal filtering because it is a bias, not noise, and it would be invisible
to a validation that only reported RMS error.

The correction is analytic rather than tuned: the expected value of the minimum
of N standard normals is approximated by Blom's formula, and the known sensor
noise and observed cluster size give the offset directly.

**4. Track continuity.** Among surviving clusters, the one closest to the
previous target's predicted position wins, subject to a gate. Continuity is
what stops the estimate flickering between the predecessor and a vehicle
overtaking in the next lane, and it is what makes a cut-in detectable in
Phase 5 as a *new* track rather than as a discontinuity in the old one.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Tuple

import numpy as np

from platoon.core.measurements import RadarDetection


def _inverse_normal_cdf(p: float) -> float:
    """Inverse standard normal CDF (Acklam's rational approximation).

    Implemented locally rather than pulling in scipy: the estimation stack must
    import with numpy and pyyaml alone, matching the Phase 0 dependency rule.
    Absolute error is below 1.15e-9 across the full range.
    """
    if not 0.0 < p < 1.0:
        raise ValueError(f"p must lie in (0,1), got {p}")
    a = (-3.969683028665376e01, 2.209460984245205e02, -2.759285104469687e02,
         1.383577518672690e02, -3.066479806614716e01, 2.506628277459239e00)
    b = (-5.447609879822406e01, 1.615858368580409e02, -1.556989798598866e02,
         6.680131188771972e01, -1.328068155288572e01)
    c = (-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e00,
         -2.549732539343734e00, 4.374664141464968e00, 2.938163982698783e00)
    d = (7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e00,
         3.754408661907416e00)
    low, high = 0.02425, 1.0 - 0.02425
    if p < low:
        q = math.sqrt(-2.0 * math.log(p))
        return (((((c[0]*q + c[1])*q + c[2])*q + c[3])*q + c[4])*q + c[5]) / \
               ((((d[0]*q + d[1])*q + d[2])*q + d[3])*q + 1.0)
    if p > high:
        q = math.sqrt(-2.0 * math.log(1.0 - p))
        return -(((((c[0]*q + c[1])*q + c[2])*q + c[3])*q + c[4])*q + c[5]) / \
                ((((d[0]*q + d[1])*q + d[2])*q + d[3])*q + 1.0)
    q = p - 0.5
    r = q * q
    return (((((a[0]*r + a[1])*r + a[2])*r + a[3])*r + a[4])*r + a[5]) * q / \
           (((((b[0]*r + b[1])*r + b[2])*r + b[3])*r + b[4])*r + 1.0)
from platoon.telemetry.console import get_logger

__all__ = [
    "RadarTarget", "AssociationResult", "RadarTargetAssociator",
    "LidarTarget", "LidarAssociationResult", "LidarTargetAssociator",
]

_log = get_logger(__name__)


def _lane_offset_at(longitudinal: float, speed: float, yaw_rate: float) -> float:
    """Predicted lateral offset of the lane centre at a given distance ahead.

    Shared between the radar and lidar associators: the predicted lane arc
    depends only on the ego's own motion, not on which sensor is asking. The
    ego's instantaneous turn radius is ``R = v / yaw_rate``. Following that arc
    for an along-track distance ``s`` displaces the lane centre laterally by
    ``R * (1 - cos(s/R))``, which for ``s << R`` reduces to the familiar
    ``s^2 / (2R)``. The exact form is used because at a 100 m radius and 60 m
    of range the small-angle approximation is already 4% adrift -- a quarter
    of a lane width.
    """
    if abs(yaw_rate) < 1e-4 or speed < 0.5:
        return 0.0
    radius = speed / yaw_rate
    if abs(radius) < 1e-3:  # pragma: no cover - degenerate
        return 0.0
    angle = longitudinal / radius
    # Clamp: beyond a quarter turn the arc model stops describing a lane.
    angle = max(-math.pi / 2, min(math.pi / 2, angle))
    return radius * (1.0 - math.cos(angle))


def _min_order_statistic_offset(n: int) -> float:
    """Expected value of the minimum of ``n`` standard normal samples.

    Shared between the radar and lidar associators: both take the minimum
    range over a cluster of noisy returns, and that minimum is biased low by
    the same amount for the same reason regardless of which sensor produced
    the returns. Blom's approximation to the expected order statistic:
    ``E[X_(1)] ~ Phi^-1(0.375 / (n + 0.25))``, accurate to better than 1% for
    n >= 2, which is far inside the precision that matters here. Returns a
    negative number; subtracting it debiases a minimum.
    """
    if n < 2:
        return 0.0
    p = 0.375 / (n + 0.25)
    return _inverse_normal_cdf(p)


@dataclass(frozen=True, slots=True)
class RadarTarget:
    """A clustered radar target in the ego's body frame."""

    #: Along-track distance from the sensor, metres.
    longitudinal: float
    #: Cross-track offset, metres. Positive is to the ego's right.
    lateral: float
    #: Radial range rate, m/s. Negative means closing.
    range_rate: float
    #: Estimated ground speed of the target, m/s.
    absolute_speed: float
    #: Number of returns forming the cluster.
    support: int
    #: Cross-track offset relative to the predicted lane arc, metres.
    lane_offset: float = 0.0

    @property
    def range(self) -> float:
        return math.hypot(self.longitudinal, self.lateral)


@dataclass(frozen=True, slots=True)
class AssociationResult:
    """Outcome of one association step, with the diagnostics to audit it."""

    target: Optional[RadarTarget] = None
    total_detections: int = 0
    after_clutter: int = 0
    after_gating: int = 0
    clusters: int = 0
    rejected_static: int = 0
    rejected_lateral: int = 0
    #: True when the chosen cluster is a continuation of the previous track.
    continued: bool = False
    #: Ticks since a target was last associated.
    dropouts: int = 0

    @property
    def has_target(self) -> bool:
        return self.target is not None


class RadarTargetAssociator:
    """Selects the predecessor from a radar scan and maintains the track."""

    def __init__(
        self,
        lane_half_width: float = 1.8,
        min_absolute_speed: float = 2.0,
        cluster_radius: float = 3.0,
        gate_radius: float = 6.0,
        max_dropouts: int = 10,
        range_noise_std: float = 0.10,
        min_support: int = 1,
    ) -> None:
        """
        Args:
            lane_half_width: Cross-track gate about the predicted lane arc, m.
            min_absolute_speed: Ground speed below which a return is treated as
                infrastructure, m/s.
            cluster_radius: Grouping distance for returns from one vehicle, m.
            gate_radius: Maximum jump from the predicted track position that is
                still accepted as the same target, m.
            max_dropouts: Consecutive misses before the track is dropped and
                association restarts from scratch.
            min_support: Minimum returns per cluster. Raising it rejects
                spurious single returns at the cost of losing distant targets.
        """
        self._lane_half_width = lane_half_width
        self._min_absolute_speed = min_absolute_speed
        self._cluster_radius = cluster_radius
        self._gate_radius = gate_radius
        self._max_dropouts = max_dropouts
        self._range_noise_std = range_noise_std
        self._min_support = min_support

        self._previous: Optional[RadarTarget] = None
        self._dropouts = 0
        self._associations = 0
        self._misses = 0

    # -- main entry point --------------------------------------------------- #
    def associate(
        self,
        detections: Sequence[RadarDetection],
        ego_speed: float,
        yaw_rate: float,
        range_rate_of,
        dt: float = 0.05,
    ) -> AssociationResult:
        """Select the predecessor target from one scan.

        Args:
            detections: The scan.
            ego_speed: Ego ground speed, m/s.
            yaw_rate: Ego yaw rate, rad/s, used to predict the lane arc.
            range_rate_of: Callable mapping a detection to its range rate,
                supplied by the sign-convention resolver so this module never
                hard-codes an assumption about CARLA's field.
            dt: Timestep, for propagating the previous track.
        """
        total = len(detections)

        # --- 1. clutter rejection by ground speed --------------------------
        moving: List[Tuple[RadarDetection, float, float]] = []
        rejected_static = 0
        for detection in detections:
            range_rate = range_rate_of(detection)
            # Closing rate along the boresight maps to the target's ground
            # speed once the ego's own motion is added back.
            cos_azimuth = math.cos(detection.azimuth)
            if abs(cos_azimuth) < 0.2:
                continue
            absolute_speed = ego_speed + range_rate / cos_azimuth
            if abs(absolute_speed) < self._min_absolute_speed:
                rejected_static += 1
                continue
            moving.append((detection, range_rate, absolute_speed))

        # --- 2. curvature-aware lateral gating -----------------------------
        gated: List[Tuple[RadarDetection, float, float, float]] = []
        rejected_lateral = 0
        for detection, range_rate, absolute_speed in moving:
            longitudinal = detection.longitudinal_range
            lateral = detection.lateral_offset
            expected = self._lane_offset_at(longitudinal, ego_speed, yaw_rate)
            lane_offset = lateral - expected
            if abs(lane_offset) > self._lane_half_width:
                rejected_lateral += 1
                continue
            gated.append((detection, range_rate, absolute_speed, lane_offset))

        # --- 3. clustering --------------------------------------------------
        clusters = self._cluster(gated)

        # --- 4. track continuity -------------------------------------------
        target, continued = self._select(clusters, dt)

        if target is None:
            self._dropouts += 1
            self._misses += 1
            if self._dropouts > self._max_dropouts and self._previous is not None:
                _log.debug("radar track dropped after %d misses", self._dropouts)
                self._previous = None
        else:
            self._dropouts = 0
            self._associations += 1
            self._previous = target

        return AssociationResult(
            target=target,
            total_detections=total,
            after_clutter=len(moving),
            after_gating=len(gated),
            clusters=len(clusters),
            rejected_static=rejected_static,
            rejected_lateral=rejected_lateral,
            continued=continued,
            dropouts=self._dropouts,
        )

    # -- internals ---------------------------------------------------------- #
    def _lane_offset_at(self, longitudinal: float, speed: float, yaw_rate: float) -> float:
        return _lane_offset_at(longitudinal, speed, yaw_rate)

    @staticmethod
    def _min_order_statistic_offset(n: int) -> float:
        return _min_order_statistic_offset(n)

    def _cluster(
        self, gated: Sequence[Tuple[RadarDetection, float, float, float]]
    ) -> List[RadarTarget]:
        """Group returns into targets by proximity in the body frame."""
        if not gated:
            return []

        # Sort by along-track range so a single forward pass suffices: returns
        # from one vehicle are contiguous in range.
        ordered = sorted(gated, key=lambda item: item[0].longitudinal_range)
        clusters: List[List[Tuple[RadarDetection, float, float, float]]] = [[ordered[0]]]
        for item in ordered[1:]:
            previous = clusters[-1][-1]
            separation = math.hypot(
                item[0].longitudinal_range - previous[0].longitudinal_range,
                item[0].lateral_offset - previous[0].lateral_offset,
            )
            if separation <= self._cluster_radius:
                clusters[-1].append(item)
            else:
                clusters.append([item])

        targets: List[RadarTarget] = []
        for cluster in clusters:
            if len(cluster) < self._min_support:
                continue
            # The nearest point of the vehicle is what bumper-to-bumper
            # spacing is defined on, so range is the minimum over the cluster,
            # not its centroid.
            nearest = min(cluster, key=lambda item: item[0].longitudinal_range)
            # Debias the minimum. Without this the gap is systematically
            # underestimated by ~1.16*sigma (9 cm at sigma=0.08 m, N=5), every
            # tick, in the direction that makes the platoon close up.
            offset = self._range_noise_std * self._min_order_statistic_offset(
                len(cluster)
            )
            targets.append(
                RadarTarget(
                    longitudinal=nearest[0].longitudinal_range - offset,
                    lateral=_median([item[0].lateral_offset for item in cluster]),
                    range_rate=_median([item[1] for item in cluster]),
                    absolute_speed=_median([item[2] for item in cluster]),
                    support=len(cluster),
                    lane_offset=_median([item[3] for item in cluster]),
                )
            )
        return targets

    def _select(
        self, clusters: Sequence[RadarTarget], dt: float
    ) -> Tuple[Optional[RadarTarget], bool]:
        """Choose a cluster.

        Continuity disambiguates between comparable candidates; it does **not**
        outrank proximity. A valid in-lane cluster meaningfully nearer than the
        tracked target is a vehicle physically between the ego and that target,
        and it wins unconditionally — the ego will reach it first, so it is the
        relevant target regardless of how well the old one is being tracked.

        This is the cut-in case, and getting the precedence backwards is silent
        and severe: the follower keeps regulating a 21 m gap to the leader
        while an intruder sits 10 m ahead, entirely unmodelled. Measured before
        this fix, the platoon never reacted to a cut-in at all.
        """
        if not clusters:
            return None, False

        nearest = min(clusters, key=lambda cluster: cluster.longitudinal)

        if self._previous is not None:
            # Propagate the previous target forward at its last range rate.
            predicted = self._previous.longitudinal + self._previous.range_rate * dt

            # A cluster this much nearer than the tracked target cannot be the
            # same object; it is something that has come between. The margin is
            # the gate radius, so anything explainable as tracking error is
            # still treated as a continuation.
            if nearest.longitudinal < predicted - self._gate_radius:
                return nearest, False

            best, best_distance = None, float("inf")
            for cluster in clusters:
                distance = math.hypot(
                    cluster.longitudinal - predicted,
                    cluster.lateral - self._previous.lateral,
                )
                if distance < best_distance:
                    best, best_distance = cluster, distance
            if best is not None and best_distance <= self._gate_radius:
                return best, True

        # No track, or nothing inside the gate: take the nearest in-lane
        # cluster and start a new track.
        return nearest, False

    # -- lifecycle ---------------------------------------------------------- #
    def reset(self) -> None:
        self._previous = None
        self._dropouts = 0
        self._associations = 0
        self._misses = 0

    @property
    def association_rate(self) -> float:
        """Fraction of calls that produced a target."""
        total = self._associations + self._misses
        return self._associations / total if total else 0.0

    @property
    def previous(self) -> Optional[RadarTarget]:
        return self._previous


def _median(values: Sequence[float]) -> float:
    """Median without importing statistics for a three-element list."""
    ordered = sorted(values)
    n = len(ordered)
    if n == 0:  # pragma: no cover - guarded by callers
        return 0.0
    mid = n // 2
    return ordered[mid] if n % 2 else 0.5 * (ordered[mid - 1] + ordered[mid])


def _lane_offset_vectorized(longitudinal: np.ndarray, speed: float, yaw_rate: float) -> np.ndarray:
    """Vectorised form of :func:`_lane_offset_at`, for a lidar frame's points.

    A radar scan is a handful of pre-clustered detections, so the scalar,
    per-detection form is cheap enough as is. A lidar frame gated only by
    height and forward distance is still thousands of points, and this stage
    runs before clustering has had a chance to shrink that -- a Python-level
    call per point here would make gating the dominant per-tick cost.
    """
    if abs(yaw_rate) < 1e-4 or speed < 0.5:
        return np.zeros_like(longitudinal)
    radius = speed / yaw_rate
    if abs(radius) < 1e-3:  # pragma: no cover - degenerate
        return np.zeros_like(longitudinal)
    angle = np.clip(longitudinal / radius, -math.pi / 2, math.pi / 2)
    return radius * (1.0 - np.cos(angle))


@dataclass(frozen=True, slots=True)
class LidarTarget:
    """A clustered lidar target in the ego's body frame.

    No ``range_rate`` or ``absolute_speed`` field: a point cloud carries no
    velocity, so both would have to be manufactured. Range rate is obtained by
    :class:`~platoon.estimation.sensor_estimator.SensorStateEstimator`
    differencing successive ``longitudinal`` values instead, which is the one
    place in the pipeline that already owns the tick-to-tick history needed
    to do that honestly.
    """

    #: Along-track distance from the sensor, metres.
    longitudinal: float
    #: Cross-track offset, metres. Positive is to the ego's right.
    lateral: float
    #: Number of points forming the cluster.
    support: int
    #: Cross-track offset relative to the predicted lane arc, metres.
    lane_offset: float = 0.0

    @property
    def range(self) -> float:
        return math.hypot(self.longitudinal, self.lateral)


@dataclass(frozen=True, slots=True)
class LidarAssociationResult:
    """Outcome of one lidar association step, with diagnostics to audit it."""

    target: Optional[LidarTarget] = None
    total_points: int = 0
    after_height_filter: int = 0
    after_gating: int = 0
    clusters: int = 0
    #: True when the chosen cluster is a continuation of the previous track.
    continued: bool = False
    #: Ticks since a target was last associated.
    dropouts: int = 0

    @property
    def has_target(self) -> bool:
        return self.target is not None


class LidarTargetAssociator:
    """Selects the predecessor from a lidar point cloud and maintains the track.

    Mirrors :class:`RadarTargetAssociator`'s clustering, order-statistic bias
    correction and track-continuity logic, adapted to lidar's two structural
    differences from radar:

    * there is no velocity field, so clutter cannot be rejected by ground
      speed. Height above the road surface is the substitute: a guard rail
      or the road itself sits outside the band a truck's rear face occupies;
    * a frame is a point cloud of thousands of returns, not a handful of
      pre-clustered detections, so height and lateral gating are vectorised
      and run before clustering, cutting the volume before the O(n log n)
      clustering pass -- identical in structure to the radar associator --
      runs on what remains.
    """

    def __init__(
        self,
        lane_half_width: float = 1.8,
        min_height_m: float = 0.2,
        max_height_m: float = 4.0,
        cluster_radius: float = 3.0,
        gate_radius: float = 6.0,
        max_dropouts: int = 10,
        range_noise_std: float = 0.05,
        min_support: int = 3,
    ) -> None:
        """
        Args:
            lane_half_width: Cross-track gate about the predicted lane arc, m.
            min_height_m: Height above the road below which a return is
                treated as the road surface itself, m.
            max_height_m: Height above the road beyond which a return is
                treated as an overhead structure, m.
            cluster_radius: Grouping distance for returns from one vehicle, m.
            gate_radius: Maximum jump from the predicted track position that
                is still accepted as the same target, m.
            max_dropouts: Consecutive misses before the track is dropped.
            range_noise_std: The lidar's measured range noise, for the
                clustering bias correction.
            min_support: Minimum points per cluster. A truck's rear face
                returns far more points than radar ever would, so this is set
                higher than radar's to reject a stray guard-rail sliver that
                survived gating, which is a risk radar does not have.
        """
        self._lane_half_width = lane_half_width
        self._min_height = min_height_m
        self._max_height = max_height_m
        self._cluster_radius = cluster_radius
        self._gate_radius = gate_radius
        self._max_dropouts = max_dropouts
        self._range_noise_std = range_noise_std
        self._min_support = min_support

        self._previous: Optional[LidarTarget] = None
        self._dropouts = 0
        self._associations = 0
        self._misses = 0

    # -- main entry point --------------------------------------------------- #
    def associate(
        self,
        points: np.ndarray,
        ego_speed: float,
        yaw_rate: float,
        sensor_height_m: float = 2.8,
        dt: float = 0.05,
    ) -> LidarAssociationResult:
        """Select the predecessor target from one lidar frame.

        Args:
            points: ``(N, 4)`` array of ``(x, y, z, intensity)`` in the
                sensor's local frame, as produced by
                :class:`~platoon.sensors.lidar.LidarSensor`.
            ego_speed: Ego ground speed, m/s.
            yaw_rate: Ego yaw rate, rad/s, used to predict the lane arc.
            sensor_height_m: Height of the sensor mount above the road, m,
                used to convert each point's sensor-relative ``z`` into height
                above the road surface.
            dt: Timestep. Accepted for interface parity with the radar
                associator; unlike radar, track prediction here uses a
                zero-order hold rather than a range-rate propagation, because
                nothing in this class ever measures a range rate.
        """
        total = int(points.shape[0]) if points.size else 0
        after_height = after_gating = 0
        clusters: List[LidarTarget] = []
        target: Optional[LidarTarget] = None
        continued = False

        if total:
            x, y, z = points[:, 0], points[:, 1], points[:, 2]
            height_above_road = z + sensor_height_m
            keep = (
                (height_above_road >= self._min_height)
                & (height_above_road <= self._max_height)
                & (x > 0.5)  # behind or on top of the sensor mount
            )
            after_height = int(np.count_nonzero(keep))

            if after_height:
                xs, ys = x[keep], y[keep]
                expected = _lane_offset_vectorized(xs, ego_speed, yaw_rate)
                lane_offset = ys - expected
                gate_mask = np.abs(lane_offset) <= self._lane_half_width
                after_gating = int(np.count_nonzero(gate_mask))

                if after_gating:
                    clusters = self._cluster(
                        xs[gate_mask], ys[gate_mask], lane_offset[gate_mask]
                    )
                    target, continued = self._select(clusters, dt)

        if target is None:
            self._dropouts += 1
            self._misses += 1
            if self._dropouts > self._max_dropouts and self._previous is not None:
                _log.debug("lidar track dropped after %d misses", self._dropouts)
                self._previous = None
        else:
            self._dropouts = 0
            self._associations += 1
            self._previous = target

        return LidarAssociationResult(
            target=target,
            total_points=total,
            after_height_filter=after_height,
            after_gating=after_gating,
            clusters=len(clusters),
            continued=continued,
            dropouts=self._dropouts,
        )

    # -- internals ---------------------------------------------------------- #
    def _cluster(
        self, xs: np.ndarray, ys: np.ndarray, offsets: np.ndarray
    ) -> List[LidarTarget]:
        """Group points into targets by proximity in the body frame.

        Same along-track sort-then-scan as the radar associator: returns from
        one vehicle are contiguous in range, so one forward pass suffices.
        """
        if xs.size == 0:
            return []

        order = np.argsort(xs)
        xs, ys, offsets = xs[order], ys[order], offsets[order]

        groups: List[List[int]] = [[0]]
        for i in range(1, xs.size):
            j = groups[-1][-1]
            separation = math.hypot(float(xs[i] - xs[j]), float(ys[i] - ys[j]))
            if separation <= self._cluster_radius:
                groups[-1].append(i)
            else:
                groups.append([i])

        targets: List[LidarTarget] = []
        for idx in groups:
            if len(idx) < self._min_support:
                continue
            cx, cy, coff = xs[idx], ys[idx], offsets[idx]
            # The nearest point of the cluster is what bumper-to-bumper
            # spacing is defined on, debiased the same way as radar: taking a
            # minimum over noisy measurements is a biased estimator of the
            # true range, by an amount Blom's approximation gives directly.
            nearest = float(np.min(cx))
            offset = self._range_noise_std * _min_order_statistic_offset(len(idx))
            targets.append(
                LidarTarget(
                    longitudinal=nearest - offset,
                    lateral=float(np.median(cy)),
                    support=len(idx),
                    lane_offset=float(np.median(coff)),
                )
            )
        return targets

    def _select(
        self, clusters: Sequence[LidarTarget], dt: float
    ) -> Tuple[Optional[LidarTarget], bool]:
        """Choose a cluster.

        Identical precedence rule to the radar associator's cut-in handling: a
        valid in-lane cluster meaningfully nearer than the tracked target wins
        unconditionally, because it is something that has come between the ego
        and the old target. Track prediction is a zero-order hold rather than
        a range-rate propagation -- there is no measured range rate here to
        propagate with -- which is accurate enough at 20 Hz that the gate
        radius absorbs the one-tick motion it does not model.
        """
        if not clusters:
            return None, False

        nearest = min(clusters, key=lambda cluster: cluster.longitudinal)

        if self._previous is not None:
            predicted = self._previous.longitudinal

            if nearest.longitudinal < predicted - self._gate_radius:
                return nearest, False

            best, best_distance = None, float("inf")
            for cluster in clusters:
                distance = math.hypot(
                    cluster.longitudinal - predicted,
                    cluster.lateral - self._previous.lateral,
                )
                if distance < best_distance:
                    best, best_distance = cluster, distance
            if best is not None and best_distance <= self._gate_radius:
                return best, True

        return nearest, False

    # -- lifecycle ---------------------------------------------------------- #
    def reset(self) -> None:
        self._previous = None
        self._dropouts = 0
        self._associations = 0
        self._misses = 0

    @property
    def association_rate(self) -> float:
        """Fraction of calls that produced a target."""
        total = self._associations + self._misses
        return self._associations / total if total else 0.0

    @property
    def previous(self) -> Optional[LidarTarget]:
        return self._previous
