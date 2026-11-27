"""Paths used by the Pure Pursuit controller."""

from __future__ import annotations

import math
from collections import deque
from typing import Any, Deque, List, Optional, Sequence, Tuple

from platoon.config.schema import LateralConfig
from platoon.simulation.carla_api import get_carla
from platoon.core.types import EgoState, V2VMessage
from platoon.telemetry.console import get_logger
from platoon.utils.geometry import normalise_angle, signed_lateral_offset

#: A successor further than this multiple of the step is a different lane, not
#: a continuation of this one.
_MAX_STEP_RATIO = 2.5

__all__ = ["CooperativePath", "PredecessorTrailPath", "LaneCentrePath", "PathPoint"]

_log = get_logger(__name__)

PathPoint = Tuple[float, float]


def _segment_lookahead(
        points: Sequence[PathPoint], start_index: int, origin: PathPoint, distance: float
) -> Optional[PathPoint]:
    """Point at arc length ``distance`` ahead of ``origin`` along the polyline.

    Interpolates *within* the straddling segment rather than snapping to the
    nearest vertex: with a 1 m path resolution, snapping would quantise the
    lookahead point and inject a periodic steering disturbance at the spatial
    sampling frequency.
    """
    if start_index >= len(points):
        return None

    accumulated = math.dist(origin, points[start_index])
    if accumulated >= distance:
        # The very next vertex is already beyond the lookahead: interpolate
        # from the origin towards it.
        if accumulated <= 1e-9:
            return points[start_index]
        ratio = distance / accumulated
        return (
            origin[0] + ratio * (points[start_index][0] - origin[0]),
            origin[1] + ratio * (points[start_index][1] - origin[1]),
        )

    for i in range(start_index, len(points) - 1):
        a, b = points[i], points[i + 1]
        seg = math.dist(a, b)
        if seg <= 1e-9:
            continue
        if accumulated + seg >= distance:
            ratio = (distance - accumulated) / seg
            return (a[0] + ratio * (b[0] - a[0]), a[1] + ratio * (b[1] - a[1]))
        accumulated += seg

    return None


def _closest_index(points: Sequence[PathPoint], position: PathPoint, hint: int = 0) -> int:
    """Index of the polyline vertex nearest ``position``.

    Searches forward from ``hint``. The path is traversed monotonically, so a
    hint turns an O(n) scan into an O(1) one and keeps the per-tick cost flat
    as the trail grows.
    """
    best_index, best_distance = hint, float("inf")
    for i in range(hint, len(points)):
        distance = math.dist(points[i], position)
        if distance < best_distance:
            best_distance, best_index = distance, i
        elif distance > best_distance + 5.0:
            # Monotonically receding: the minimum is behind us.
            break
    return best_index


class PredecessorTrailPath:
    """Breadcrumb trail of the vehicle ahead.

    Points are appended only after the predecessor has moved
    ``path_resolution_m``, giving a uniformly sampled polyline regardless of
    speed. The buffer is bounded, so memory is constant over a long run.
    """

    def __init__(self, config: LateralConfig) -> None:
        self._resolution = config.path_resolution_m
        self._points: Deque[PathPoint] = deque(maxlen=config.path_buffer_length)
        #: Search hint as a GLOBAL index -- counted over every point ever recorded, not
        #: over the deque's current contents. The deque is bounded, so once it is full
        #: every append shifts all local indices down by one.
        self._global_hint = 0
        self._dropped = 0
        self._last_lateral_error = 0.0

    def record(self, position: Sequence[float]) -> bool:
        """Append the predecessor's position if it has moved far enough."""
        point = (float(position[0]), float(position[1]))
        if self._points and math.dist(self._points[-1], point) < self._resolution:
            return False
        # Count evictions so the global hint can be mapped back to a local
        # index. Without this the hint and the data drift apart permanently.
        if len(self._points) == self._points.maxlen:
            self._dropped += 1
        self._points.append(point)
        return True

    def lookahead_point(
            self, ego: EgoState, lookahead_distance: float
    ) -> Optional[PathPoint]:
        """Target point at ``lookahead_distance`` along the trail ahead of ego."""
        if len(self._points) < 2:
            return None
        points = list(self._points)

        # The deque drops points from the front, so a stored hint can outrun
        # the buffer; clamp it rather than indexing out of range.
        # Convert the global hint into an index valid for the current buffer.
        local_hint = max(0, min(self._global_hint - self._dropped, len(points) - 1))
        index = _closest_index(points, ego.xy, local_hint)
        self._global_hint = index + self._dropped

        self._last_lateral_error = signed_lateral_offset(
            ego.xy, ego.heading, points[index]
        )
        return _segment_lookahead(points, index, ego.xy, lookahead_distance)

    def reanchor(self, position: Sequence[float]) -> None:
        """Re-match the trail from scratch against ``position``."""
        if not self._points:
            return
        point = (float(position[0]), float(position[1]))
        best = min(range(len(self._points)),
                   key=lambda i: math.dist(self._points[i], point))
        self._global_hint = best + self._dropped

    @property
    def cross_track_error(self) -> float:
        """Signed lateral distance to the nearest trail point (+ = right)."""
        return self._last_lateral_error

    @property
    def length(self) -> int:
        return len(self._points)

    @property
    def ready(self) -> bool:
        """Whether enough trail exists to steer from.

        Before this is true the follower has no path, and the lateral
        controller must hold straight rather than invent one.
        """
        return len(self._points) >= 2

    def reset(self) -> None:
        self._points.clear()
        self._global_hint = 0
        self._dropped = 0
        self._last_lateral_error = 0.0


class CooperativePath:
    """Predecessor trail received over V2V, with lane-centre fallback."""

    def __init__(
            self,
            carla_map: Any,
            config: LateralConfig,
            predecessor_id: int,
            timeout_s: float,
    ) -> None:
        self._trail = PredecessorTrailPath(config)
        self._lane = LaneCentrePath(carla_map, config)
        self._predecessor_id = predecessor_id
        self._timeout = timeout_s
        self._last_send_time: Optional[float] = None
        self._using_trail = False

    def update(self, messages: Sequence[V2VMessage]) -> None:
        """Add newly delivered GNSS positions from the assigned predecessor."""
        for message in sorted(messages, key=lambda item: item.t_send):
            if message.sender_id != self._predecessor_id or not message.position_valid:
                continue
            if self._last_send_time is not None and message.t_send <= self._last_send_time:
                continue
            # Do not bridge a communication outage with one straight segment.
            # On a bend that chord can cut across lanes. Rebuild from two fresh
            # fixes while the lane centre remains the active path.
            if (
                    self._last_send_time is not None
                    and message.t_send - self._last_send_time > self._timeout
            ):
                self._trail.reset()
            self._trail.record(message.position)
            self._last_send_time = message.t_send

    def lookahead_point(
            self, ego: EgoState, lookahead_distance: float
    ) -> Optional[PathPoint]:
        trail_fresh = (
                self._trail.ready
                and self._last_send_time is not None
                and ego.t - self._last_send_time <= self._timeout
        )
        if trail_fresh:
            point = self._trail.lookahead_point(ego, lookahead_distance)
            if point is not None:
                self._using_trail = True
                return point
        self._using_trail = False
        return self._lane.lookahead_point(ego, lookahead_distance)

    @property
    def cross_track_error(self) -> float:
        path = self._trail if self._using_trail else self._lane
        return path.cross_track_error

    @property
    def length(self) -> int:
        return self._trail.length

    @property
    def ready(self) -> bool:
        return self._trail.ready or self._lane.ready

    def reanchor(self, position: Sequence[float]) -> None:
        if self._using_trail:
            self._trail.reanchor(position)

    def reset(self) -> None:
        self._trail.reset()
        self._lane.reset()
        self._last_send_time = None
        self._using_trail = False


class LaneCentrePath:
    """Lane centreline ahead of the ego, re-queried every tick."""

    def __init__(self, carla_map: Any, config: LateralConfig, horizon_m: float = 2000.0) -> None:
        self._map = carla_map
        self._resolution = config.path_resolution_m
        self._horizon = horizon_m
        self._last_lateral_error = 0.0
        self._ready = False
        self._route: Optional[List[PathPoint]] = None
        self._route_index = 0

    def lookahead_point(
            self, ego: EgoState, lookahead_distance: float
    ) -> Optional[PathPoint]:
        """Point on the lane centreline ``lookahead_distance`` ahead."""
        # Constructing the location is pure Python and must not be inside the try block.
        # An earlier version called an undefined helper here, and the broad `except
        # Exception` below caught the resulting NameError and reported it as "could not
        # project onto the lane graph".
        carla = get_carla()
        location = carla.Location(x=float(ego.xy[0]), y=float(ego.xy[1]), z=0.0)

        if self._route is None:
            try:
                waypoint = self._map.get_waypoint(location, project_to_road=True)
            except (RuntimeError, OSError, AttributeError) as exc:
                # Narrow: these are the failures a real map query can produce
                # (RPC failure, a version without this signature). Anything else is
                # a defect in this module and is allowed to propagate.
                _log.warning("lane graph query failed: %s", exc)
                self._ready = False
                return None

            if waypoint is None:
                self._ready = False
                return None
            self._route = self._build_route(waypoint)
            if not self._route:
                self._ready = False
                return None

        # Cross-track error is measured against the ego's OWN lane centre, from
        # this tick's projection. It is therefore always a true lateral offset
        # and can never be inflated by a stale or discontinuous line.
        points = self._route
        nearest = min(
            range(self._route_index, len(points)),
            key=lambda i: math.dist(points[i], ego.xy),
        )
        distance = math.dist(points[nearest], ego.xy)
        if distance > 8.0:
            _log.error(
                "leader left its validated route by %.1f m; refusing to "
                "steer toward another lane", distance,
            )
            self._ready = False
            return None
        self._route_index = nearest
        centre = points[nearest]
        self._last_lateral_error = signed_lateral_offset(
            ego.xy, ego.heading, centre
        )

        # Refresh before the validated horizon is exhausted.  A fixed 2 km
        # route ended after about 92 s at motorway speed; from then on the
        # nearest cached point was behind the leader, so lateral control was
        # disabled for every remaining tick.  Rebuilding from the vehicle's
        # current projected lane preserves the same lane-continuity checks in
        # ``_build_route`` while allowing runs of arbitrary duration.
        reserve_m = max(50.0, 2.0 * lookahead_distance)
        remaining_points = len(points) - 1 - self._route_index
        if remaining_points * self._resolution <= reserve_m:
            try:
                waypoint = self._map.get_waypoint(location, project_to_road=True)
            except (RuntimeError, OSError, AttributeError) as exc:
                _log.warning("lane graph refresh failed: %s", exc)
                waypoint = None
            refreshed = self._build_route(waypoint) if waypoint is not None else None
            if refreshed:
                self._route = refreshed
                self._route_index = 0
                points = refreshed
                nearest = 0
                centre = points[0]
                self._last_lateral_error = signed_lateral_offset(
                    ego.xy, ego.heading, centre
                )

        target = _segment_lookahead(points, self._route_index, ego.xy,
                                    lookahead_distance)
        self._ready = target is not None
        return target

    def _build_route(self, waypoint: Any) -> Optional[List[PathPoint]]:
        route = [(
            float(waypoint.transform.location.x),
            float(waypoint.transform.location.y),
        )]
        current = waypoint
        travelled = 0.0
        step = max(1.0, min(self._resolution, 2.0))
        while travelled < self._horizon:
            options = current.next(step)
            if not options:
                break
            same_lane = [
                option for option in options
                if option.road_id == current.road_id
                   and option.lane_id == current.lane_id
            ]
            candidates = same_lane or options
            heading = math.radians(current.transform.rotation.yaw)
            chosen = min(
                candidates,
                key=lambda option: abs(normalise_angle(
                    math.radians(option.transform.rotation.yaw) - heading
                )),
            )
            moved = math.hypot(
                chosen.transform.location.x - current.transform.location.x,
                chosen.transform.location.y - current.transform.location.y,
            )
            turn = abs(normalise_angle(
                math.radians(chosen.transform.rotation.yaw) - heading
            ))
            forward = (
                    (chosen.transform.location.x - current.transform.location.x)
                    * math.cos(heading)
                    + (chosen.transform.location.y - current.transform.location.y)
                    * math.sin(heading)
            )
            if (
                    moved < 1e-3
                    or moved > step * _MAX_STEP_RATIO
                    or forward <= 0.0
                    or turn > math.radians(30.0)
            ):
                _log.warning(
                    "validated leader route ended after %.1f m "
                    "(continuous successor unavailable)", travelled,
                )
                break
            travelled += moved
            route.append((
                float(chosen.transform.location.x),
                float(chosen.transform.location.y),
            ))
            current = chosen
        return route if travelled >= step else None

    def _step_forward(self, waypoint: Any, distance: float) -> Optional[PathPoint]:
        """Walk forward along the lane, staying laterally contiguous."""
        current = waypoint
        travelled = 0.0
        step = max(1.0, min(self._resolution, 2.0))

        while travelled < distance:
            options = current.next(step)
            if not options:
                break

            here = current.transform.location
            heading = math.radians(current.transform.rotation.yaw)
            # Contiguous candidates only: a real successor is one step away.
            adjacent = [
                option for option in options
                if math.hypot(option.transform.location.x - here.x,
                              option.transform.location.y - here.y)
                   <= step * _MAX_STEP_RATIO
            ]
            if not adjacent:
                # Every option is a lane hop. Stopping here is correct: the
                # controller holds its heading, which is recoverable, rather
                # than steering towards another carriageway.
                _log.debug("no contiguous lane successor after %.1f m", travelled)
                break

            same = [
                option for option in adjacent
                if option.road_id == current.road_id
                   and option.lane_id == current.lane_id
            ]
            pool = same or adjacent
            chosen = min(
                pool,
                key=lambda o: abs(normalise_angle(
                    math.radians(o.transform.rotation.yaw) - heading)),
            )

            moved = math.hypot(
                chosen.transform.location.x - here.x,
                chosen.transform.location.y - here.y,
            )
            if moved < 1e-3:
                break
            travelled += moved
            current = chosen

        if travelled < step:
            return None
        return (
            float(current.transform.location.x),
            float(current.transform.location.y),
        )

    @property
    def cross_track_error(self) -> float:
        return self._last_lateral_error

    @property
    def ready(self) -> bool:
        return self._ready

    def reset(self) -> None:
        self._last_lateral_error = 0.0
        self._ready = False
        self._route = None
        self._route_index = 0
