"""Blueprint resolution and lane-aware platoon spawning.

Two problems are solved here that a naive implementation gets wrong.

**Blueprint portability.** CARLA's truck assets differ between builds and
between the standard and "additional maps" packages. A hard-coded
``vehicle.carlamotors.firetruck`` works on the author's machine and fails on
the marker's. The factory therefore resolves an ordered fallback list and
records what it actually used in the run metadata.

**Lane-following spawn geometry.** Placing followers by subtracting a fixed
offset from the leader's position puts them off the road on any curve. The
factory instead walks *backwards along the lane* using the OpenDRIVE topology,
in small steps, preferring the branch that stays on the same road and lane so
a junction cannot silently divert the platoon into a slip road.

The initial gap is then **measured and corrected** after spawning rather than
assumed: bounding-box extents are only knowable once an actor exists, so the
factory re-places each follower using its true extent and verifies the result.
"""

from __future__ import annotations

import math
from typing import Any, Callable, List, Optional, Sequence

from platoon.config.schema import PlatoonConfig
from platoon.core.enums import PlatoonRole
from platoon.core.exceptions import BlueprintNotFoundError, SpawnError
from platoon.simulation.carla_api import get_carla
from platoon.simulation.world_manager import tm_achievable_speed_kmh
from platoon.utils.geometry import normalise_angle
from platoon.telemetry.console import get_logger
from platoon.vehicles.registry import ActorRegistry
from platoon.vehicles.vehicle import Vehicle

__all__ = ["VehicleFactory"]

_log = get_logger(__name__)

#: Vertical clearance applied at spawn. CARLA rejects spawns that intersect
#: geometry; a small lift lets the vehicle settle onto its suspension instead.
_SPAWN_Z_OFFSET = 0.3

#: Step size for walking the lane graph backwards, metres. Small enough that a
#: junction branch is detected before the platoon is diverted.
_LANE_WALK_STEP = 2.0

#: Step size for the FORWARD viability walk, metres. Deliberately coarser than
#: the backward walk: that one places vehicles and must not step over a branch,
#: while this one only asks "does drivable lane continue for a kilometre or
#: two". At 2 m a 1.7 km requirement costs ~870 RPCs per candidate spawn point,
#: times every candidate on the map.
_FORWARD_WALK_STEP = 10.0

#: Hard ceiling on the number of steps in one forward walk. The requirement
#: scales with the run's duration -- an 80 s scenario at 22 m/s asks for 2 km --
#: so a fixed step size makes the cost of the check grow without bound. Beyond
#: this the step is stretched instead, keeping the walk O(1) in RPCs. Coarser
#: steps can only make the check more optimistic about short gaps in the lane,
#: which is the right way to be wrong for a viability probe.
_FORWARD_WALK_MAX_STEPS = 150

#: Arc length of the lane-segment buckets used to recognise that a forward
#: route has closed into a loop, metres.
_LOOP_BUCKET_M = 25.0

#: How far the walk must have travelled since a lane segment was first seen
#: before returning to it counts as a genuine loop, metres.
#:
#: Without this, loop detection fired on the FIRST step and the forward check
#: became a no-op that passed every spawn point on the map. The bucket is
#: coarse (``_LOOP_BUCKET_M``) and the step is short, so the second waypoint of
#: the walk normally lands in the bucket the first one is already in, and the
#: route was declared a closed loop after 2 m. Measured on Town04/0.9.16: all
#: 46 candidates reported "loop after 2 m" and were credited with the full
#: requirement, so the check that exists to reject a stretch that runs out
#: rejected nothing, and a 30 km/h slip road was selected for an 80 km/h
#: platoon run. Must exceed ``_LOOP_BUCKET_M`` by enough that ordinary forward
#: progress can never alias.
_LOOP_MIN_TRAVEL_M = 100.0

#: OpenDRIVE signal type for a posted speed limit (German StVO 274, which is
#: what CARLA's maps use). Queried per candidate spawn point so the factory can
#: tell a motorway from a slip road before anything is spawned.
_SPEED_LIMIT_SIGN_TYPE = "274"

#: How far ahead a candidate spawn point is searched for a posted limit,
#: metres. A FIXED distance, deliberately: this query runs once per candidate,
#: and tying it to the run's forward requirement made the cost of choosing a
#: spawn point scale with the scenario's duration -- an 80 s run asked for
#: 2.3 km of topology walk per candidate and the scan stopped looking like it
#: was progressing at all.
_POSTED_LIMIT_LOOKAHEAD_M = 200.0

#: Speed-limit suitability ranks, ordered so that plain tuple comparison
#: prefers a road the platoon can actually cruise on. "Unknown" sits between
#: the two: on a build or a map that exposes no speed-limit landmarks every
#: candidate scores the same and selection falls back to geometry alone,
#: exactly as it did before this criterion existed.
_LIMIT_SUPPORTS_TARGET = 0
_LIMIT_UNKNOWN = 1
_LIMIT_TOO_SLOW = 2

#: Provisional half-length used before a follower's true extent is known.
_NOMINAL_EXTENT_X = 3.0

#: A walk step must achieve at least this fraction of its requested distance to
#: count as progress. Below it the lane graph is not advancing.
_MIN_WALK_PROGRESS = 0.25

#: Consecutive non-advancing steps tolerated before the walk is abandoned. A
#: single short step is normal at a road boundary; a run of them is not.
_MAX_STALLED_STEPS = 3

#: Total heading change tolerated across the whole platoon, radians (~20 deg).
#:
#: Spacing is defined bumper-to-bumper along the follower's heading, so on a
#: bend the projected chord is shorter than the arc the vehicles were placed
#: along, and the achieved gap is smaller than the configured one. Measured on
#: Town04 spawn point 0, whose lane turns ~130 degrees through a junction
#: within the platoon's length: follower_1 was placed 28.47 m along the lane
#: and measured a 3.46 m gap, while follower_2 -- on the straight section --
#: measured exactly 20.00 m.
#:
#: A highway platoon is a straight-road construct. Rather than complicate the
#: spacing definition, the factory refuses to spawn across a bend this sharp
#: and says which spawn point to use instead.
_MAX_SPAWN_HEADING_CHANGE = 0.35


class VehicleFactory:
    """Creates platoon vehicles with matched physics and correct geometry."""

    def __init__(
        self,
        world: Any,
        registry: ActorRegistry,
        config: PlatoonConfig,
        forward_required_m: float = 500.0,
    ) -> None:
        self._world = world
        self._registry = registry
        self._config = config
        self._map = world.get_map()
        self._blueprint_library = world.get_blueprint_library()
        self._resolved_blueprints: dict[str, str] = {}
        #: The spawn point actually used, after any auto-selection.
        self._selected_spawn_point: Optional[int] = None
        #: Drivable lane the leader needs ahead of the spawn point, metres.
        #: Set by SimulationManager from the run duration and cruise speed.
        self._forward_required: float = forward_required_m

    # -- blueprints --------------------------------------------------------- #
    def resolve_blueprint(self, preferred: str, fallbacks: Sequence[str] = ()) -> Any:
        """Find a usable blueprint, trying the preferred id then fallbacks."""
        candidates: List[str] = [preferred] + [f for f in fallbacks if f != preferred]
        for candidate in candidates:
            matches = self._blueprint_library.filter(candidate)
            if matches:
                blueprint = matches[0]
                if candidate != preferred:
                    _log.warning(
                        "blueprint %r unavailable on this CARLA build; using %r",
                        preferred, blueprint.id,
                    )
                self._resolved_blueprints[preferred] = str(blueprint.id)
                return blueprint

        available = sorted(bp.id for bp in self._blueprint_library.filter("vehicle.*"))
        raise BlueprintNotFoundError(
            f"none of {candidates} matched a blueprint on this CARLA build.\n"
            f"Available vehicle blueprints: {available}"
        )

    @staticmethod
    def _configure_blueprint(blueprint: Any, role_name: str) -> Any:
        """Set attributes needed for deterministic, identifiable actors."""
        if blueprint.has_attribute("role_name"):
            blueprint.set_attribute("role_name", role_name)
        # Pin the colour: a randomised recommended value would differ between
        # otherwise identical runs and pollute recorded video comparisons.
        if blueprint.has_attribute("color"):
            recommended = blueprint.get_attribute("color").recommended_values
            if recommended:
                blueprint.set_attribute("color", recommended[0])
        return blueprint

    @property
    def resolved_blueprints(self) -> dict[str, str]:
        """Requested-to-actual blueprint mapping, for the run metadata."""
        return dict(self._resolved_blueprints)

    # -- lane geometry ------------------------------------------------------ #
    def _spawn_waypoint(self) -> Any:
        """Waypoint at the configured spawn point, projected onto the lane."""
        carla = get_carla()
        spawn_points = self._map.get_spawn_points()
        if not spawn_points:
            raise SpawnError(
                f"map {self._map.name!r} defines no spawn points; choose a "
                "different map (Town04 and Town06 have highway sections)"
            )
        index = self._config.spawn_point_index
        needed = self._required_lane_length()

        if index < 0:
            # Auto-select: measure the map rather than trust a hard-coded index
            # that cannot be portable across maps and CARLA builds.
            index = self._find_usable_spawn_point(needed)
        elif index >= len(spawn_points):
            raise SpawnError(
                f"spawn_point_index={index} exceeds the {len(spawn_points)} spawn "
                f"points on {self._map.name!r}"
            )
        self._selected_spawn_point = index

        return self._map.get_waypoint(
            spawn_points[index].location,
            project_to_road=True,
            lane_type=carla.LaneType.Driving,
        )

    def _required_lane_length(self) -> float:
        """Straight lane the platoon needs behind the head vehicle, metres."""
        cfg = self._config
        # The true extent is unknown before spawning, so a nominal full length
        # is used with margin; the walk itself is corrected per vehicle.
        nominal_length = 2.0 * _NOMINAL_EXTENT_X + 3.0
        return (cfg.size - 1) * (cfg.initial_gap_m + nominal_length)

    def _measure_forward(self, waypoint: Any, distance: float) -> float:
        """Continuous drivable lane AHEAD of ``waypoint``, metres.

        The platoon is *placed* using the lane behind the head vehicle, but the
        leader *drives* on the lane ahead, and it needs far more of it: 80 s at
        22 m/s is roughly 1.8 km. Selecting a spawn point on the strength of the
        lane behind it alone put the leader onto a stretch that ran out, which
        is why it left the carriageway within seconds on Town04.

        Junctions are permitted here -- a 1.8 km highway route will contain
        them -- but the walk always takes the straightest continuation, matching
        what LaneCentrePath does when it builds the path the leader follows.
        """
        current = waypoint
        travelled = 0.0
        steps = 0
        # A highway loop provides unlimited forward lane, and walking it to an
        # 8 km budget would cost thousands of RPCs. Revisiting a lane segment
        # already seen means the route closes on itself, so the requirement is
        # satisfied however large it is.
        #
        # "Already seen" has to mean seen a LONG WAY BACK. The bucket is 25 m
        # wide and a step is 10 m, so consecutive steps routinely land in the
        # same bucket; treating that as a loop declared every route closed
        # after one step. Recording how far along the walk each bucket was
        # first entered lets a revisit be judged on the distance covered since,
        # which is what "closes on itself" actually means.
        first_seen: dict = {}
        step = max(_FORWARD_WALK_STEP, distance / _FORWARD_WALK_MAX_STEPS)
        max_steps = int(distance / step) + 50

        while travelled < distance and steps < max_steps:
            key = (current.road_id, current.lane_id,
                   int(getattr(current, "s", 0.0) / _LOOP_BUCKET_M))
            previously = first_seen.get(key)
            if previously is not None and travelled - previously >= _LOOP_MIN_TRAVEL_M:
                _log.debug("forward route closes into a loop after %.0f m", travelled)
                return distance
            if previously is None:
                first_seen[key] = travelled

            options = current.next(step)
            if not options:
                break
            same = [o for o in options
                    if o.road_id == current.road_id and o.lane_id == current.lane_id]
            if same:
                chosen = same[0]
            else:
                heading = math.radians(current.transform.rotation.yaw)
                chosen = min(options, key=lambda o: abs(normalise_angle(
                    math.radians(o.transform.rotation.yaw) - heading)))
            moved = math.hypot(
                chosen.transform.location.x - current.transform.location.x,
                chosen.transform.location.y - current.transform.location.y,
            )
            if moved < 1e-3:
                break
            travelled += moved
            current = chosen
            steps += 1
        return travelled

    def _posted_speed_limit_kmh(self, waypoint: Any) -> Optional[float]:
        """Lowest posted limit on the stretch AT this spawn point, km/h.

        Over a fixed, short lookahead rather than the whole route. This runs
        once per candidate spawn point, and ``get_landmarks_of_type`` walks the
        OpenDRIVE topology internally, so its cost is the lookahead's cost:
        asking over the full forward requirement made spawn selection scale
        with the run's DURATION, and an 80 s scenario (2.3 km) hung the scan
        for tens of minutes across a map's worth of candidates.

        The question here is only what kind of road this is -- motorway or slip
        road -- which the next few hundred metres answer. A limit change far
        down the route is the leader's problem at run time, and
        PlatoonPipeline measures the leader's actual speed for exactly that.

        ``None`` means "could not tell" -- an older build without landmark
        support, or a map whose OpenDRIVE posts no limits -- and is ranked
        neutrally rather than treated as a failure.
        """
        try:
            landmarks = waypoint.get_landmarks_of_type(
                _POSTED_LIMIT_LOOKAHEAD_M, _SPEED_LIMIT_SIGN_TYPE
            )
        except Exception:                     # pragma: no cover - build specific
            return None
        limits = []
        for landmark in landmarks or ():
            try:
                value = float(landmark.value)
            except (AttributeError, TypeError, ValueError):
                continue
            if value > 1.0:
                limits.append(value)
        return min(limits) if limits else None

    def _speed_limit_rank(self, limit_kmh: Optional[float]) -> int:
        """Rank a candidate by whether the platoon belongs on that road.

        A highway platooning experiment commands ``target_cruise_kmh``, and a
        stretch posted far below it is a slip road or an urban street: the
        wrong venue for the experiment whatever the geometry says. Town04's
        motorway is the intended one, and auto-selection used to pass over it
        for a 30 km/h section that happened to have a longer straight.

        This is a venue criterion, NOT a claim about the leader's speed. The
        Traffic Manager steers while the leader's own profile drives the
        pedals (see LeaderAgent._tick_autopilot), so a low limit does not by
        itself cap the leader. Whether the leader actually fails to reach its
        commanded speed is measured in PlatoonPipeline, not inferred here.

        The test is not ``limit >= target``: the Traffic Manager is permitted
        to exceed the limit by up to the margin clamp, so a 50 km/h road
        carries an 80 km/h platoon perfectly well.
        """
        if limit_kmh is None:
            return _LIMIT_UNKNOWN
        target = self._config.target_cruise_kmh
        if tm_achievable_speed_kmh(limit_kmh) >= target:
            return _LIMIT_SUPPORTS_TARGET
        return _LIMIT_TOO_SLOW

    def _measure_stretch(self, waypoint: Any, distance: float) -> dict:
        """Measure the lane behind ``waypoint`` without raising.

        Returns arc length, total heading change and whether a junction is
        crossed. Used by :meth:`_find_usable_spawn_point` to test candidates,
        which cannot use ``_walk_back`` because that raises on the first
        unusable one.
        """
        current = waypoint
        arc = 0.0
        turned = 0.0
        junction = False
        remaining = distance
        steps = 0

        while remaining > 1e-3 and steps < 400:
            options = current.previous(min(_LANE_WALK_STEP, remaining))
            if not options:
                return {"arc": arc, "turned": turned, "junction": junction,
                        "complete": False}
            same = [o for o in options
                    if o.road_id == current.road_id and o.lane_id == current.lane_id]
            chosen = same[0] if same else options[0]
            moved = math.hypot(
                chosen.transform.location.x - current.transform.location.x,
                chosen.transform.location.y - current.transform.location.y,
            )
            if moved < 1e-3:
                return {"arc": arc, "turned": turned, "junction": junction,
                        "complete": False}
            turned += abs(normalise_angle(
                math.radians(chosen.transform.rotation.yaw)
                - math.radians(current.transform.rotation.yaw)
            ))
            junction = junction or bool(getattr(chosen, "is_junction", False))
            arc += moved
            remaining -= moved
            current = chosen
            steps += 1

        return {"arc": arc, "turned": turned, "junction": junction, "complete": True}

    def _stretch_is_usable(self, measurement: dict, needed: float) -> bool:
        return (
            measurement["complete"]
            and measurement["arc"] >= needed * 0.99
            and measurement["turned"] <= _MAX_SPAWN_HEADING_CHANGE
            and not measurement["junction"]
        )

    def _find_usable_spawn_point(self, needed: float) -> int:
        """Scan the map for a spawn point with enough straight lane behind it.

        Map geometry is a hard precondition for a platoon: it needs a straight,
        junction-free stretch at least ``(size-1) * (gap + length)`` long. Which
        spawn points satisfy that differs between maps *and* between CARLA
        builds, so a hard-coded index cannot be portable — the shipped default
        of 0 is unusable on Town04 under CARLA 0.9.16, where that lane bends
        ~89 degrees through a junction.

        Rather than require every user to run a diagnostic and edit a config,
        the factory measures the map it is actually given and selects a spawn
        point that works. The choice is logged and recorded in the run metadata,
        so the run remains reproducible and the selection is auditable.
        """
        carla = get_carla()
        spawn_points = self._map.get_spawn_points()
        # Announced because it is the one startup step that can take a
        # noticeable time on a real server: every candidate costs several RPCs
        # and a map has hundreds. Silence here reads as a hang, and twice did.
        _log.info(
            "scanning %d spawn points for %.0f m of straight lane behind and "
            "%.0f m of drivable lane ahead",
            len(spawn_points), needed, self._forward_required,
        )

        # Rank on the CHEAP criteria first, and only then walk the lane ahead,
        # stopping at the first candidate that satisfies it.
        #
        # The forward walk is the only expensive test here -- one RPC per step,
        # over a requirement that scales with the run's duration. Running it
        # for every candidate cost 42 MINUTES of wall-clock on Town04 for an
        # 80 s scenario (2022 m required, ~200 candidates, ~40,000 round
        # trips), and hammering the server for that long killed it outright.
        # Only ONE usable spawn point is ever needed, so the ranking decides
        # the order to try and the walk is done lazily: typically one walk,
        # and never more than the number of candidates ahead of the winner.
        ranked: List[tuple] = []
        for index, point in enumerate(spawn_points):
            waypoint = self._map.get_waypoint(
                point.location, project_to_road=True, lane_type=carla.LaneType.Driving
            )
            measurement = self._measure_stretch(waypoint, needed)
            if not self._stretch_is_usable(measurement, needed):
                continue
            # A road fast enough to cruise on outranks a straighter slow one.
            # Every candidate here already passed the bend and junction gates,
            # so the geometry difference between them is small; the difference
            # between a motorway and a slip road is not. Ranked, never
            # filtered: if nothing on the map qualifies, the best available
            # point is still returned and LeaderAgent warns at run time.
            limit = self._posted_speed_limit_kmh(waypoint)
            ranked.append(
                (self._speed_limit_rank(limit), measurement["turned"],
                 index, waypoint, limit)
            )
        ranked.sort(key=lambda row: row[:3])

        candidates: List[tuple] = []
        for rank, turned, index, waypoint, limit in ranked:
            # The leader drives FORWARD, so the lane ahead is what determines
            # whether the run is viable at all.
            forward = self._measure_forward(waypoint, self._forward_required)
            if forward < self._forward_required * 0.95:
                continue
            candidates.append((rank, turned, -forward, index, limit))
            break

        if not candidates:
            raise SpawnError(
                f"no spawn point on {self._map.name} has both {needed:.1f} m of "
                f"straight, junction-free lane behind it (to place a platoon of "
                f"{self._config.size} at {self._config.initial_gap_m} m spacing) "
                f"and {self._forward_required:.0f} m of drivable lane ahead of it "
                f"(for the leader to drive).\n"
                f"Try a map with longer straights (Town04 and Town06 have "
                f"highway sections), or reduce platoon.size or "
                f"platoon.initial_gap_m.\n"
                f"Run 'python scripts/diagnose_spawn.py --scan' to see the "
                f"measurements for every spawn point."
            )

        candidates.sort()
        best_rank, best_turned, neg_forward, best_index, best_limit = candidates[0]
        _log.info(
            "auto-selected spawn_point_index=%d: %.0f deg of bend over %.1f m "
            "behind, %.0f m of lane ahead (needed %.0f m), road limit %s. "
            "Set platoon.spawn_point_index to pin it.",
            best_index, math.degrees(best_turned), needed,
            -neg_forward, self._forward_required,
            "unknown" if best_limit is None else f"{best_limit:.0f} km/h",
        )
        if best_rank == _LIMIT_TOO_SLOW:
            # Every candidate was too slow, or this is the least-bad of them.
            # Say so at selection time as well as at run time: by the point
            # LeaderAgent notices, the spawn decision has already been made.
            _log.warning(
                "no spawn point on %s is on a road rated for "
                "platoon.target_cruise_kmh=%.0f km/h; the best available is "
                "posted at %.0f km/h. The platoon will run on road not "
                "intended for its cruise speed, which makes the venue a "
                "confound in any result compared against another map. Pick a "
                "map with a motorway (Town04, Town06), pin "
                "platoon.spawn_point_index yourself, or lower the target.",
                self._map.name, self._config.target_cruise_kmh, best_limit,
            )
        return best_index

    def _walk_back(self, waypoint: Any, distance: float) -> Any:
        """Walk backwards along the lane, staying on the same road where possible.

        ``waypoint.previous()`` can return several branches at a junction.
        Preferring the branch with the same ``road_id``/``lane_id`` keeps the
        platoon in a single lane; only when no such branch exists does it fall
        back to the first option, and it says so.

        **Progress is measured, not assumed.** ``previous()`` can return a
        waypoint at (or very near) the current position — at a road boundary,
        inside a junction, or where the lane's ``s`` parameter does not advance.
        Decrementing the distance budget on such a step consumes the budget
        without moving, and every follower is then placed on top of the leader.

        This was observed on CARLA 0.9.16 / Town04: all three vehicles spawned
        at the same point and the reported gap was exactly minus one vehicle
        length, i.e. exactly zero longitudinal separation. The walk now tracks
        achieved displacement and fails with a diagnosis rather than returning
        a waypoint that has not moved.
        """
        remaining = distance
        current = waypoint
        achieved = 0.0
        stalled = 0
        heading_change = 0.0
        junction_seen = False

        while remaining > 1e-3:
            step = min(_LANE_WALK_STEP, remaining)
            options = current.previous(step)
            if not options:
                raise SpawnError(
                    f"the lane ends {achieved:.1f} m behind the spawn point; a "
                    f"platoon of {self._config.size} needs ~{distance:.1f} m of "
                    f"continuous lane.\n"
                    f"Run 'python scripts/diagnose_spawn.py --scan' to find a "
                    f"spawn point with enough lane, then set "
                    f"platoon.spawn_point_index."
                )

            same_lane = [
                option for option in options
                if option.road_id == current.road_id and option.lane_id == current.lane_id
            ]
            if same_lane:
                chosen = same_lane[0]
            else:
                if len(options) > 1:
                    _log.debug(
                        "junction with %d branches while walking back; taking the first",
                        len(options),
                    )
                chosen = options[0]

            moved = math.hypot(
                chosen.transform.location.x - current.transform.location.x,
                chosen.transform.location.y - current.transform.location.y,
            )
            if moved < step * _MIN_WALK_PROGRESS:
                stalled += 1
                if stalled > _MAX_STALLED_STEPS:
                    raise SpawnError(
                        f"the lane graph stopped advancing {achieved:.1f} m behind "
                        f"the spawn point: previous() returned a waypoint "
                        f"{moved:.3f} m away when {step:.1f} m was requested, "
                        f"{stalled} times in a row (road {chosen.road_id}, lane "
                        f"{chosen.lane_id}, junction={chosen.is_junction}).\n"
                        f"Continuing would place every follower on top of the "
                        f"leader.\n"
                        f"Run 'python scripts/diagnose_spawn.py --scan' to find a "
                        f"usable spawn point, then set platoon.spawn_point_index."
                    )
            else:
                stalled = 0

            heading_change += abs(normalise_angle(
                math.radians(chosen.transform.rotation.yaw)
                - math.radians(current.transform.rotation.yaw)
            ))
            junction_seen = junction_seen or bool(
                getattr(chosen, "is_junction", False)
            )

            achieved += moved
            current = chosen
            # Budget the distance ACHIEVED, not the distance requested, so a
            # short step is retried rather than silently swallowed.
            remaining -= max(moved, 1e-3)

        if heading_change > _MAX_SPAWN_HEADING_CHANGE:
            raise SpawnError(
                f"the lane turns {math.degrees(heading_change):.0f} degrees within "
                f"the {distance:.1f} m the platoon occupies"
                + (" and passes through a junction" if junction_seen else "")
                + ".\n"
                f"Spacing is measured bumper-to-bumper along the follower's "
                f"heading, so across a bend this sharp the achieved gap is far "
                f"smaller than the configured one -- the vehicles would spawn "
                f"much closer together than requested.\n"
                f"Run 'python scripts/diagnose_spawn.py --scan' to find a "
                f"straight stretch, then set platoon.spawn_point_index."
            )

        return current

    @staticmethod
    def _lifted(transform: Any) -> Any:
        """Copy a transform lifted clear of the road surface."""
        carla = get_carla()
        return carla.Transform(
            carla.Location(
                x=transform.location.x,
                y=transform.location.y,
                z=transform.location.z + _SPAWN_Z_OFFSET,
            ),
            transform.rotation,
        )

    # -- spawning ----------------------------------------------------------- #
    def _spawn_actor(self, blueprint: Any, transform: Any, label: str) -> Any:
        """Spawn one actor, reporting the usual causes clearly on failure."""
        actor = self._world.try_spawn_actor(blueprint, self._lifted(transform))
        if actor is None:
            raise SpawnError(
                f"could not spawn {label} ({blueprint.id}) at "
                f"({transform.location.x:.1f}, {transform.location.y:.1f}). The "
                "point is occupied -- usually by leaked actors from a previous "
                "run (set carla.reload_map: true) or by too small an "
                "initial_gap_m for these vehicle lengths."
            )
        self._registry.register(actor, label=f"{label}:{blueprint.id}#{actor.id}")
        return actor

    def spawn_platoon(self, settle: Optional[Callable[[], Any]] = None) -> List[Vehicle]:
        """Spawn the full platoon, leader first, along a single lane.

        Args:
            settle: Callable advancing the world one step. **Required in
                synchronous mode**, which is the only mode this project uses.

        CARLA publishes actor state through the world *snapshot*, which only
        advances on ``tick()``. A freshly spawned actor therefore reports the
        origin from ``get_transform()`` until the world has ticked at least
        once, and its collision volume is not registered either — so
        overlapping spawns succeed.

        Measuring geometry before ticking was the defect behind a live failure
        on CARLA 0.9.16: every follower reported a bumper-to-bumper gap of
        exactly minus one vehicle length, because every actor returned the
        origin and the longitudinal separation was exactly zero. The offline
        fake published the spawn transform immediately, so no test could catch
        it; the fake now models the delay and the failure reproduces.

        Returns vehicles ordered front to back: index 0 is the leader.
        """
        def advance() -> None:
            if settle is not None:
                settle()
            else:
                # No callable supplied: fall back to ticking the world
                # directly. Loud rather than silent, because measuring
                # geometry without a tick returns the origin.
                try:
                    self._world.tick()
                except Exception as exc:  # pragma: no cover - version dependent
                    raise SpawnError(
                        "could not advance the world after spawning "
                        f"({exc}). Actor transforms are only published on "
                        "tick, so spawn geometry cannot be verified without "
                        "one. Pass a settle callable to spawn_platoon()."
                    ) from exc
        cfg = self._config
        head = self._spawn_waypoint()

        leader_bp = self._configure_blueprint(
            self.resolve_blueprint(cfg.leader_blueprint, cfg.blueprint_fallbacks),
            "platoon_leader",
        )
        follower_bp_template = cfg.follower_blueprint

        leader_actor = self._spawn_actor(leader_bp, head.transform, "leader")
        leader = Vehicle(
            actor=leader_actor,
            role=PlatoonRole.LEADER,
            platoon_index=0,
            platoon_id=cfg.platoon_id,
            name="leader",
        )
        vehicles: List[Vehicle] = [leader]
        _log.info(
            "spawned leader %s (id=%d, length=%.2f m)",
            leader.type_id, leader.id, leader.length,
        )

        # Cumulative centre-to-centre distance behind the leader.
        cumulative = 0.0
        previous_extent = leader.extent_x

        for index in range(1, cfg.size):
            blueprint = self._configure_blueprint(
                self.resolve_blueprint(follower_bp_template, cfg.blueprint_fallbacks),
                f"platoon_follower_{index}",
            )
            # Centre-to-centre = gap + half-length of each neighbour. The
            # follower's own extent is not yet knowable, so a nominal value is
            # used and corrected immediately after spawn.
            cumulative += cfg.initial_gap_m + previous_extent + _NOMINAL_EXTENT_X
            waypoint = self._walk_back(head, cumulative)

            actor = self._spawn_actor(blueprint, waypoint.transform, f"follower_{index}")
            follower = Vehicle(
                actor=actor,
                role=PlatoonRole.FOLLOWER,
                platoon_index=index,
                platoon_id=cfg.platoon_id,
                name=f"follower_{index}",
            )

            # Correct for the difference between the nominal and true extent,
            # so the achieved gap matches the configured one rather than
            # drifting by half a vehicle length per platoon position. The
            # bounding box IS available before a tick; only the transform is
            # not, so this correction is computed from waypoints alone.
            correction = follower.extent_x - _NOMINAL_EXTENT_X
            if abs(correction) > 0.05:
                cumulative += correction
                corrected = self._walk_back(head, cumulative)
                actor.set_transform(self._lifted(corrected.transform))
                _log.debug(
                    "follower_%d: corrected spawn pose by %.2f m for its true "
                    "half-length %.2f m", index, correction, follower.extent_x,
                )

            vehicles.append(follower)
            previous_extent = follower.extent_x
            _log.info(
                "spawned follower_%d %s (id=%d, length=%.2f m)",
                index, follower.type_id, follower.id, follower.length,
            )

        if cfg.enforce_identical_physics:
            self._match_physics(vehicles)

        # Publish the spawns before ANY geometry is measured. Two ticks: the
        # first registers the actors, the second lets `set_transform` above
        # take effect, since it is also applied through the simulation step.
        advance()
        advance()

        self._verify_spawn_geometry(vehicles)
        return vehicles

    # -- physics matching --------------------------------------------------- #
    def _match_physics(self, vehicles: Sequence[Vehicle]) -> None:
        """Force every follower to the leader's physics parameters.

        The brief lists "trucks must have similar engine and brake performance"
        as a precondition. Copying the leader's ``VehiclePhysicsControl``
        *enforces* it, turning an assumption into a guarantee. Without this, a
        follower with weaker brakes would make the emergency-braking results a
        measurement of asset mismatch rather than of the controller.
        """
        if len(vehicles) < 2:
            return
        try:
            reference = vehicles[0].get_physics_control()
        except Exception as exc:  # pragma: no cover - version dependent
            _log.warning("could not read the leader's physics control: %s", exc)
            return

        matched = 0
        for vehicle in vehicles[1:]:
            try:
                vehicle.apply_physics_control(reference)
                matched += 1
            except Exception as exc:  # pragma: no cover
                _log.warning("could not match physics on %s: %s", vehicle.name, exc)

        _log.info(
            "physics matched across %d/%d followers (mass=%.0f kg)",
            matched, len(vehicles) - 1, getattr(reference, "mass", float("nan")),
        )

    # -- verification ------------------------------------------------------- #
    def _verify_spawn_geometry(self, vehicles: Sequence[Vehicle]) -> None:
        """Measure and report the achieved gaps.

        Reporting the achieved rather than the requested geometry means the
        run metadata describes what was actually simulated. A large deviation
        indicates lane curvature or an asset-length surprise, and is worth
        seeing at spawn time rather than inferring from odd Phase 1 results.
        """
        target = self._config.initial_gap_m
        for index in range(1, len(vehicles)):
            gap = vehicles[index].gap_to(vehicles[index - 1])
            error = gap - target
            level = _log.warning if abs(error) > 1.0 else _log.info
            level(
                "initial gap follower_%d -> %s: %.2f m (target %.2f m, error %+.2f m)",
                index, vehicles[index - 1].name, gap, target, error,
            )
            if gap <= 0.0:
                raise SpawnError(
                    f"follower_{index} overlaps the vehicle ahead (gap={gap:.2f} m). "
                    f"Increase platoon.initial_gap_m above {abs(gap) + target:.1f} m."
                )

    def spawn_geometry_report(self, vehicles: Sequence[Vehicle]) -> dict:
        """Serialisable spawn summary for the run metadata."""
        return {
            "blueprints": self.resolved_blueprints,
            "spawn_point_index": self._selected_spawn_point,
            "spawn_point_auto_selected": self._config.spawn_point_index < 0,
            "vehicles": [
                {
                    "name": v.name,
                    "id": v.id,
                    "type_id": v.type_id,
                    "index": v.platoon_index,
                    "role": str(v.role),
                    "length_m": round(v.length, 3),
                    "width_m": round(v.width, 3),
                    "physics": v.physics_summary(),
                }
                for v in vehicles
            ],
            "initial_gaps_m": [
                round(vehicles[i].gap_to(vehicles[i - 1]), 3)
                for i in range(1, len(vehicles))
            ],
        }
