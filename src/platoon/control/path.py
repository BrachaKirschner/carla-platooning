"""Path sources for the lateral controller.

Two implementations satisfying :class:`platoon.core.interfaces.PathProvider`:

* :class:`PredecessorTrailPath` -- the follower tracks where the vehicle ahead
  actually drove. This is the platooning behaviour: the follower inherits the
  leader's line through curves, lane changes and merges without needing its
  own route plan, and it degrades gracefully because the path is built from
  observations rather than from a map.

* :class:`LaneCentrePath` -- the leader tracks the map's lane centreline via
  the OpenDRIVE topology. Using the same lateral controller for leader and
  followers means the lateral stack is exercised identically for both, and the
  leader's line is reproducible rather than dependent on CARLA's autopilot.

Both store the path as a **spatially** sampled polyline, not a time series.
Sampling by time would put breadcrumbs on top of each other at low speed and
metres apart at cruise, so the lookahead search would behave differently at
different speeds -- for no reason connected to the control problem.
"""

from __future__ import annotations

import math
from collections import deque
from typing import Any, Deque, List, Optional, Sequence, Tuple

from platoon.config.schema import LateralConfig
from platoon.simulation.carla_api import get_carla
from platoon.core.types import EgoState
from platoon.telemetry.console import get_logger
from platoon.utils.geometry import normalise_angle, signed_lateral_offset

#: A successor further than this multiple of the step is a different lane, not
#: a continuation of this one.
_MAX_STEP_RATIO = 2.5

__all__ = ["PredecessorTrailPath", "LaneCentrePath", "PathPoint"]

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
        #: Search hint as a GLOBAL index -- counted over every point ever
        #: recorded, not over the deque's current contents.
        #:
        #: The deque is bounded, so once it is full every append shifts all
        #: local indices down by one. A hint stored as a local index therefore
        #: drifts forward relative to the data by one position per append, and
        #: because the search only ever moves FORWARD it can never recover: the
        #: follower targets a point progressively further along the trail, and
        #: the cross-track error grows without bound.
        #:
        #: Measured on Town04: the reported error grew monotonically to 101 m
        #: at roughly 5 m per tick -- 100 m/s of apparent lateral motion, which
        #: no vehicle can do. The measurement was running away, not the truck.
        #: Offline the run was short enough that the buffer never filled, so no
        #: test could see it.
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
        """Re-match the trail from scratch against ``position``.

        The per-tick search only moves forward, which is what keeps it O(1);
        the cost is that it cannot recover if the hint is ever wrong. This is
        the escape hatch: a full scan, used only when the lateral controller
        reports an implausible cross-track error. Without it, a wrong match is
        permanent and the follower diverges.
        """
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


class LaneCentrePath:
    """Lane centreline ahead of the ego, re-queried every tick.

    Used by the leader.

    **Design note: this replaces a cached-polyline implementation that failed
    on real CARLA maps.** The previous version walked the lane graph once, cached
    an 80 m polyline, and each tick searched it for the point closest to the
    ego. Three properties of that design made it unsafe on a real map:

    * the cached line was rebuilt only after the ego had travelled 27 m, so it
      was always partly stale;
    * "closest point on the polyline" is ambiguous wherever the line passes near
      itself, or where a rebuild stitched a discontinuity;
    * a successor chosen from ``next()`` can belong to a *parallel* lane, which
      on a divided highway has identical heading and is metres away laterally.

    Measured on Town04 under CARLA 0.9.16, the resulting target jumped ~15 m
    sideways in one rebuild, Pure Pursuit saturated at full lock, and the leader
    left the carriageway. The offline fake has one straight infinite lane, so
    none of these could occur in any test.

    The replacement is the idiom CARLA's own examples use: project the ego onto
    the road **this tick** and step forward along the lane by the lookahead
    distance. It holds no state between ticks, so there is nothing to go stale
    and no search to be ambiguous; and because it always starts from where the
    vehicle actually is, the target cannot be in another lane. It costs one map
    query per tick, which is the price of correctness here.
    """

    def __init__(self, carla_map: Any, config: LateralConfig, horizon_m: float = 80.0) -> None:
        self._map = carla_map
        self._resolution = config.path_resolution_m
        self._horizon = horizon_m
        self._last_lateral_error = 0.0
        self._ready = False

    def lookahead_point(
        self, ego: EgoState, lookahead_distance: float
    ) -> Optional[PathPoint]:
        """Point on the lane centreline ``lookahead_distance`` ahead."""
        # Constructing the location is pure Python and must not be inside the
        # try block.
        #
        # An earlier version called an undefined helper here, and the broad
        # `except Exception` below caught the resulting NameError and reported
        # it as "could not project onto the lane graph". The leader then ran
        # with no path for an entire run and drifted off the road, while the
        # message pointed at the map rather than at the code. A programming
        # error must never be reported as an environmental one.
        carla = get_carla()
        location = carla.Location(x=float(ego.xy[0]), y=float(ego.xy[1]), z=0.0)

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

        # Cross-track error is measured against the ego's OWN lane centre, from
        # this tick's projection. It is therefore always a true lateral offset
        # and can never be inflated by a stale or discontinuous line.
        centre = (
            float(waypoint.transform.location.x),
            float(waypoint.transform.location.y),
        )
        self._last_lateral_error = signed_lateral_offset(
            ego.xy, ego.heading, centre
        )

        target = self._step_forward(waypoint, lookahead_distance)
        self._ready = target is not None
        return target

    def _step_forward(self, waypoint: Any, distance: float) -> Optional[PathPoint]:
        """Walk forward along the lane, staying laterally contiguous.

        Steps are small so that ``next()`` returns true successors rather than
        distant branches, and every step is checked for spatial contiguity: a
        candidate further than a few multiples of the step is a different lane,
        not a continuation of this one. Where the lane genuinely branches the
        straightest option is taken, but only among candidates that are actually
        adjacent.
        """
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

