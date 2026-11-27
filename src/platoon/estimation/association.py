"""Radar and LiDAR predecessor association."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Tuple

import numpy as np

from platoon.core.measurements import RadarDetection


def _inverse_normal_cdf(p: float) -> float:
    """Inverse standard normal CDF (Acklam's rational approximation).

    Implemented locally rather than pulling in scipy: the estimation stack must
    import with numpy and pyyaml alone, matching the CARLA setup dependency rule.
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
    """Predicted lane-centre offset at a sensor-frame x coordinate."""
    if abs(yaw_rate) < 1e-4 or speed < 0.5:
        return 0.0
    radius = speed / yaw_rate
    if abs(radius) < 1e-3:  # pragma: no cover - degenerate
        return 0.0
    # ``longitudinal`` is the sensor-frame x coordinate, not arc length.
    # For a circular lane x=R*sin(theta), y=R*(1-cos(theta)).  Treating x as
    # R*theta under-predicts the lateral offset on Town04's tight bend and can
    # gate the predecessor out of a LiDAR scan entirely.
    ratio = max(-1.0, min(1.0, longitudinal / radius))
    cosine = math.sqrt(max(0.0, 1.0 - ratio * ratio))
    return radius * (1.0 - cosine)


def _min_order_statistic_offset(n: int) -> float:
    """Expected value of the minimum of ``n`` standard normal samples."""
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
        """Args: lane_half_width: Cross-track gate about the predicted lane arc, m. min_absolute_speed: Ground speed below which a return is treated as infrastructure, m/s. cluster_radius: Grouping distance for returns from one vehicle, m. gate_radius: Maximum jump from the predicted track position that is still accepted as the same target, m. max_dropouts: Consecutive misses before the track is dropped and association restarts from scratch. min_support: Minimum returns per cluster. Raising it rejects spurious single returns at the cost of losing distant targets.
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

    # main entry point
    def associate(
        self,
        detections: Sequence[RadarDetection],
        ego_speed: float,
        yaw_rate: float,
        range_rate_of,
        dt: float = 0.05,
    ) -> AssociationResult:
        """Select the predecessor target from one scan."""
        total = len(detections)

        # 1. clutter rejection by ground speed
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

        # 2. curvature-aware lateral gating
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

        # 3. clustering
        clusters = self._cluster(gated)

        # 4. track continuity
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

    # internals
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
            # Spacing is measured along the lane centre.  The minimum return
            # comes from the inside rear corner on a bend and can be almost a
            # metre nearer than the centre-line bumper clearance.  Use the
            # central quarter of the rear-face returns instead; a median is
            # also naturally robust to depth noise and needs no minimum-order
            # bias correction.
            centre_count = max(1, math.ceil(len(cluster) / 4.0))
            central = sorted(cluster, key=lambda item: abs(item[3]))[:centre_count]
            targets.append(
                RadarTarget(
                    longitudinal=_median([
                        item[0].longitudinal_range for item in central
                    ]),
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
        """Choose a cluster."""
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

    # lifecycle
    def reset(self) -> None:
        self._previous = None
        self._dropouts = 0
        self._associations = 0
        self._misses = 0

    def discard_candidate(self) -> None:
        """Forget an unconfirmed cluster without erasing run statistics."""
        self._previous = None
        self._dropouts = 0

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
    """Vectorised form of :func:`_lane_offset_at`, for a lidar frame's points."""
    if abs(yaw_rate) < 1e-4 or speed < 0.5:
        return np.zeros_like(longitudinal)
    radius = speed / yaw_rate
    if abs(radius) < 1e-3:  # pragma: no cover - degenerate
        return np.zeros_like(longitudinal)
    ratio = np.clip(longitudinal / radius, -1.0, 1.0)
    cosine = np.sqrt(np.maximum(0.0, 1.0 - ratio * ratio))
    return radius * (1.0 - cosine)


def _along_track_from_x(longitudinal: float, speed: float, yaw_rate: float) -> float:
    """Convert sensor-frame x to circular-arc distance along the lane."""
    if abs(yaw_rate) < 1e-4 or speed < 0.5:
        return longitudinal
    radius = speed / yaw_rate
    if abs(radius) < 1e-3:  # pragma: no cover - degenerate
        return longitudinal
    ratio = max(-1.0, min(1.0, longitudinal / radius))
    return radius * math.asin(ratio)


@dataclass(frozen=True, slots=True)
class LidarTarget:
    """A clustered lidar target in the ego's body frame."""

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
    """Selects the predecessor from a lidar point cloud and maintains the track."""

    def __init__(
        self,
        lane_half_width: float = 1.8,
        min_height_m: float = 0.2,
        max_height_m: float = 4.0,
        min_longitudinal_m: float = 0.5,
        cluster_radius: float = 3.0,
        gate_radius: float = 6.0,
        max_dropouts: int = 10,
        range_noise_std: float = 0.05,
        min_support: int = 3,
    ) -> None:
        """Args: lane_half_width: Cross-track gate about the predicted lane arc, m. min_height_m: Height above the road below which a return is treated as the road surface itself, m. max_height_m: Height above the road beyond which a return is treated as an overhead structure, m. min_longitudinal_m: Nearest sensor-frame x coordinate that can belong to another actor. The estimator sets this beyond the ego vehicle's front bumper so roof-mounted lidar cannot associate returns from its own cab. cluster_radius: Grouping distance for returns from one vehicle, m. gate_radius: Maximum jump from the predicted track position that is still accepted as the same target, m. max_dropouts: Consecutive misses before the track is dropped. range_noise_std: The lidar's measured range noise, for the clustering bias correction. min_support: Minimum points per cluster. A truck's rear face returns far more points than radar ever would, so this is set higher than radar's to reject a stray guard-rail sliver that survived gating, which is a risk radar does not have.
        """
        self._lane_half_width = lane_half_width
        self._min_height = min_height_m
        self._max_height = max_height_m
        self._min_longitudinal = min_longitudinal_m
        self._cluster_radius = cluster_radius
        self._gate_radius = gate_radius
        self._max_dropouts = max_dropouts
        self._range_noise_std = range_noise_std
        self._min_support = min_support

        self._previous: Optional[LidarTarget] = None
        self._dropouts = 0
        self._associations = 0
        self._misses = 0

    # main entry point
    def associate(
        self,
        points: np.ndarray,
        ego_speed: float,
        yaw_rate: float,
        sensor_height_m: float = 2.8,
        dt: float = 0.05,
    ) -> LidarAssociationResult:
        """Select the predecessor target from one lidar frame."""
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
                & (x > self._min_longitudinal)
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
                        xs[gate_mask],
                        ys[gate_mask],
                        lane_offset[gate_mask],
                        ego_speed,
                        yaw_rate,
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

    # internals
    def _cluster(
        self,
        xs: np.ndarray,
        ys: np.ndarray,
        offsets: np.ndarray,
        ego_speed: float,
        yaw_rate: float,
    ) -> List[LidarTarget]:
        """Group points into targets by proximity in the body frame.

        Points are divided into bounded-depth slabs.  Comparing only with the
        previous point causes single-linkage chaining in a dense cloud: road
        furniture separated by small increments can join the predecessor to
        objects tens of metres away.  Bounding each group's longitudinal
        extent prevents that failure without an expensive all-pairs DBSCAN.
        """
        if xs.size == 0:
            return []

        order = np.argsort(xs)
        xs, ys, offsets = xs[order], ys[order], offsets[order]

        groups: List[List[int]] = [[0]]
        group_start_x = float(xs[0])
        for i in range(1, xs.size):
            j = groups[-1][-1]
            separation = math.hypot(float(xs[i] - xs[j]), float(ys[i] - ys[j]))
            bounded_depth = float(xs[i]) - group_start_x <= self._cluster_radius
            if bounded_depth and separation <= self._cluster_radius:
                groups[-1].append(i)
            else:
                groups.append([i])
                group_start_x = float(xs[i])

        targets: List[LidarTarget] = []
        for idx in groups:
            if len(idx) < self._min_support:
                continue
            cx, cy, coff = xs[idx], ys[idx], offsets[idx]
            centre_count = max(1, math.ceil(len(idx) / 4.0))
            central_order = np.argsort(np.abs(coff))[:centre_count]
            centre_x = float(np.median(cx[central_order]))
            targets.append(
                LidarTarget(
                    longitudinal=_along_track_from_x(
                        centre_x, ego_speed, yaw_rate
                    ),
                    lateral=float(np.median(cy)),
                    support=len(idx),
                    lane_offset=float(np.median(coff)),
                )
            )
        return targets

    def _select(
        self, clusters: Sequence[LidarTarget], dt: float
    ) -> Tuple[Optional[LidarTarget], bool]:
        """Choose a cluster."""
        if not clusters:
            return None, False

        nearest = min(clusters, key=lambda cluster: cluster.longitudinal)

        if self._previous is not None:
            predicted = self._previous.longitudinal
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

            # Do not abandon a valid predecessor track merely because a
            # nearer in-lane cluster appeared.  Dense LiDAR clouds can leave
            # short road or guard-rail slabs after the height filter; choosing
            # those before checking track continuity caused an intermittent
            # 20 m -> 8 m range jump and an unnecessary emergency stop.  A
            # genuinely new target is acquired below only when the old track
            # has no geometrically plausible continuation.

        return nearest, False

    # lifecycle
    def reset(self) -> None:
        self._previous = None
        self._dropouts = 0
        self._associations = 0
        self._misses = 0

    def discard_candidate(self) -> None:
        """Forget an unconfirmed cluster without erasing run statistics."""
        self._previous = None
        self._dropouts = 0

    @property
    def association_rate(self) -> float:
        """Fraction of calls that produced a target."""
        total = self._associations + self._misses
        return self._associations / total if total else 0.0

    @property
    def previous(self) -> Optional[LidarTarget]:
        return self._previous
