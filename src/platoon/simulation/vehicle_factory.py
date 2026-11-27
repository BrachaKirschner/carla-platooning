"""Vehicle blueprint selection and lane-aware platoon spawning."""

from __future__ import annotations

import math
from typing import Any, Callable, List, Optional, Sequence

from platoon.config.schema import PlatoonConfig
from platoon.core.enums import PlatoonRole
from platoon.core.exceptions import BlueprintNotFoundError, SpawnError
from platoon.simulation.carla_api import get_carla
from platoon.simulation.world_manager import tm_achievable_speed_kmh
from platoon.telemetry.console import get_logger
from platoon.utils.geometry import normalise_angle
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

#: Step size for the forward viability walk, metres. Placement uses the finer
#: backward step because it needs more accurate geometry.
_FORWARD_WALK_STEP = 10.0

#: Maximum number of waypoint steps used for one forward check.
_FORWARD_WALK_MAX_STEPS = 150

#: Chord measurements on long bends are slightly shorter than the requested
#: waypoint distance. This tolerance prevents that approximation from
#: rejecting a route that reaches the step budget without ending.
_FORWARD_ACCEPTANCE_RATIO = 0.95

#: Size of the OpenDRIVE ``s`` buckets used for forward-loop detection.
_LOOP_BUCKET_M = 25.0

#: Minimum travel before a repeated lane bucket is treated as a loop.
_LOOP_MIN_TRAVEL_M = 100.0

#: OpenDRIVE signal type used by CARLA maps for speed-limit signs.
_SPEED_LIMIT_SIGN_TYPE = "274"

#: How far ahead a candidate spawn point is searched for a posted limit, metres.
_POSTED_LIMIT_LOOKAHEAD_M = 200.0

#: Speed-limit ranks used only to order otherwise usable automatic candidates.
_LIMIT_SUPPORTS_TARGET = 0
_LIMIT_UNKNOWN = 1
_LIMIT_TOO_SLOW = 2

#: Conservative half-length used for the initial spawn. The longest configured
#: fallback is the 4.2 m half-length fire truck; the actor is then moved to its
#: exact position after its bounding box is available.
_PROVISIONAL_EXTENT_X = 5.0

#: Conservative length used to screen automatic spawn points. It covers a
#: predecessor and a provisionally placed follower at the maximum assumed
#: half-length.
_ESTIMATED_VEHICLE_LENGTH_M = 2.0 * _PROVISIONAL_EXTENT_X

_DISTANCE_TOLERANCE_M = 1e-3
_POSITION_TOLERANCE_M = 0.05

#: A walk step must achieve at least this fraction of its requested distance to
#: count as progress. Below it the lane graph is not advancing.
_MIN_WALK_PROGRESS = 0.25

#: Consecutive non-advancing steps tolerated before the walk is abandoned. A
#: single short step is normal at a road boundary; a run of them is not.
_MAX_STALLED_STEPS = 3

#: Total heading change tolerated across the platoon, radians (about 20 degrees).
_MAX_SPAWN_HEADING_CHANGE = 0.35


class VehicleFactory:
    """Create platoon vehicles and check their initial spacing."""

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
        self._warned_fallbacks: set[tuple[str, str]] = set()
        self._selected_spawn_point: Optional[int] = None
        self._initial_gaps: Optional[list[float]] = None
        self._spawn_started = False
        if not math.isfinite(forward_required_m) or forward_required_m <= 0.0:
            raise ValueError("forward_required_m must be a positive finite value")
        self._forward_required = float(forward_required_m)

    # blueprints
    def resolve_blueprint(self, preferred: str, fallbacks: Sequence[str] = ()) -> Any:
        """Find a usable blueprint, trying the preferred id then fallbacks."""
        candidates = list(dict.fromkeys((preferred, *fallbacks)))
        for candidate in candidates:
            matches = sorted(
                (
                    blueprint
                    for blueprint in self._blueprint_library.filter(candidate)
                    if str(blueprint.id).startswith("vehicle.")
                ),
                key=lambda blueprint: str(blueprint.id),
            )
            if matches:
                blueprint = matches[0]
                warning_key = (preferred, str(blueprint.id))
                if candidate != preferred and warning_key not in self._warned_fallbacks:
                    _log.warning(
                        "blueprint %r unavailable on this CARLA build; using %r",
                        preferred, blueprint.id,
                    )
                    self._warned_fallbacks.add(warning_key)
                self._resolved_blueprints[preferred] = str(blueprint.id)
                return blueprint

        available = sorted(bp.id for bp in self._blueprint_library.filter("vehicle.*"))
        raise BlueprintNotFoundError(
            f"none of {candidates} matched a blueprint on this CARLA build.\n"
            f"Available vehicle blueprints: {available}"
        )

    @staticmethod
    def _configure_blueprint(blueprint: Any, role_name: str) -> Any:
        """Set the actor role and choose a consistent available color."""
        if blueprint.has_attribute("role_name"):
            blueprint.set_attribute("role_name", role_name)
        if blueprint.has_attribute("color"):
            recommended = blueprint.get_attribute("color").recommended_values
            if recommended:
                blueprint.set_attribute("color", recommended[0])
        return blueprint

    @property
    def resolved_blueprints(self) -> dict[str, str]:
        """Requested-to-actual blueprint mapping, for the run metadata."""
        return dict(self._resolved_blueprints)

    # lane geometry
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
        waypoint = self._map.get_waypoint(
            spawn_points[index].location,
            project_to_road=True,
            lane_type=carla.LaneType.Driving,
        )
        if waypoint is None:
            raise SpawnError(
                f"spawn_point_index={index} on {self._map.name!r} cannot be "
                "projected onto a driving lane"
            )
        if bool(getattr(waypoint, "is_junction", False)):
            raise SpawnError(
                f"spawn_point_index={index} on {self._map.name!r} is inside a "
                "junction; choose a point on an unbranched lane"
            )
        self._selected_spawn_point = index
        return waypoint

    def _required_lane_length(self) -> float:
        """Straight lane the platoon needs behind the head vehicle, metres."""
        cfg = self._config
        return (cfg.size - 1) * (
            cfg.initial_gap_m + _ESTIMATED_VEHICLE_LENGTH_M
        )

    @staticmethod
    def _waypoint_key(waypoint: Any) -> tuple[int, int, int, int] | None:
        """Return a lane-position key when the waypoint exposes valid ``s``."""
        try:
            s = float(waypoint.s)
            if not math.isfinite(s):
                return None
            return (
                int(waypoint.road_id),
                int(getattr(waypoint, "section_id", 0)),
                int(waypoint.lane_id),
                math.floor(s / _LOOP_BUCKET_M),
            )
        except (AttributeError, TypeError, ValueError, OverflowError):
            return None

    @staticmethod
    def _choose_continuation(current: Any, options: Sequence[Any]) -> Any:
        """Choose the straightest deterministic continuation of the same lane."""
        same_lane = [
            option
            for option in options
            if option.road_id == current.road_id
            and option.lane_id == current.lane_id
        ]
        candidates = same_lane or list(options)
        heading = math.radians(current.transform.rotation.yaw)
        return min(
            candidates,
            key=lambda option: (
                abs(
                    normalise_angle(
                        math.radians(option.transform.rotation.yaw) - heading
                    )
                ),
                int(option.road_id),
                int(getattr(option, "section_id", 0)),
                int(option.lane_id),
                float(getattr(option, "s", 0.0)),
            ),
        )

    def _measure_forward(self, waypoint: Any, distance: float) -> tuple[float, bool]:
        """Return approximate forward distance and whether the route is usable."""
        current = waypoint
        travelled = 0.0
        first_seen: dict[tuple[int, int, int, int], float] = {}
        step = max(_FORWARD_WALK_STEP, distance / _FORWARD_WALK_MAX_STEPS)

        for _ in range(_FORWARD_WALK_MAX_STEPS):
            if travelled + _DISTANCE_TOLERANCE_M >= distance:
                break
            key = self._waypoint_key(current)
            if key is not None:
                previously = first_seen.get(key)
                if (
                    previously is not None
                    and travelled - previously >= _LOOP_MIN_TRAVEL_M
                ):
                    # A repeated lane position is enough for spawn screening;
                    # it is not a general proof that every route stays on the loop.
                    _log.debug("forward route repeats after %.0f m", travelled)
                    return distance, True
                if previously is None:
                    first_seen[key] = travelled

            requested = min(step, distance - travelled)
            options = current.next(requested)
            if not options:
                return travelled, False
            chosen = self._choose_continuation(current, options)
            moved = math.hypot(
                chosen.transform.location.x - current.transform.location.x,
                chosen.transform.location.y - current.transform.location.y,
            )
            if not math.isfinite(moved) or moved < _DISTANCE_TOLERANCE_M:
                return travelled, False
            travelled += moved
            current = chosen
        if travelled + _DISTANCE_TOLERANCE_M >= distance:
            return travelled, True
        # A continuous walk can fall slightly short because planar chords are
        # shorter than the waypoint distances requested along a bend.
        return travelled, travelled >= distance * _FORWARD_ACCEPTANCE_RATIO

    def _posted_speed_limit_kmh(self, waypoint: Any) -> Optional[float]:
        """Lowest valid speed-limit sign found ahead, in km/h."""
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
            unit = str(getattr(landmark, "unit", "km/h")).lower()
            if math.isfinite(value) and value > 0.0 and unit in ("km/h", "kmh"):
                limits.append(value)
        return min(limits) if limits else None

    def _speed_limit_rank(self, limit_kmh: Optional[float]) -> int:
        """Rank a candidate using the speed-limit signs found ahead."""
        if limit_kmh is None:
            return _LIMIT_UNKNOWN
        target = self._config.target_cruise_kmh
        if tm_achievable_speed_kmh(limit_kmh) >= target:
            return _LIMIT_SUPPORTS_TARGET
        return _LIMIT_TOO_SLOW

    def _measure_stretch(self, waypoint: Any, distance: float) -> dict:
        """Measure the lane behind ``waypoint`` without raising.

        Returns approximate planar distance, total heading change and whether
        a junction is crossed. Used by :meth:`_find_usable_spawn_point` to test
        candidates, which cannot use ``_walk_back`` because that raises on the
        first unusable one.
        """
        current = waypoint
        measured = 0.0
        turned = 0.0
        junction = bool(getattr(current, "is_junction", False))
        remaining = distance
        max_steps = (
            math.ceil(distance / (_LANE_WALK_STEP * _MIN_WALK_PROGRESS))
            + _MAX_STALLED_STEPS
        )

        for _ in range(max_steps):
            if remaining <= _DISTANCE_TOLERANCE_M:
                break
            options = current.previous(min(_LANE_WALK_STEP, remaining))
            if not options:
                return {"distance": measured, "turned": turned, "junction": junction,
                        "complete": False}
            chosen = self._choose_continuation(current, options)
            moved = math.hypot(
                chosen.transform.location.x - current.transform.location.x,
                chosen.transform.location.y - current.transform.location.y,
            )
            if not math.isfinite(moved) or moved < _DISTANCE_TOLERANCE_M:
                return {"distance": measured, "turned": turned, "junction": junction,
                        "complete": False}
            turned += abs(normalise_angle(
                math.radians(chosen.transform.rotation.yaw)
                - math.radians(current.transform.rotation.yaw)
            ))
            junction = junction or bool(getattr(chosen, "is_junction", False))
            measured += moved
            remaining -= moved
            current = chosen

        return {
            "distance": measured,
            "turned": turned,
            "junction": junction,
            "complete": remaining <= _DISTANCE_TOLERANCE_M,
        }

    def _stretch_is_usable(self, measurement: dict, needed: float) -> bool:
        return (
            measurement["complete"]
            and measurement["distance"] + _DISTANCE_TOLERANCE_M >= needed
            and measurement["turned"] <= _MAX_SPAWN_HEADING_CHANGE
            and not measurement["junction"]
        )

    def _find_usable_spawn_point(self, needed: float) -> int:
        """Scan the map for a spawn point with enough straight lane behind it."""
        carla = get_carla()
        spawn_points = self._map.get_spawn_points()
        _log.info(
            "scanning %d spawn points for %.0f m of straight lane behind and "
            "%.0f m of drivable lane ahead",
            len(spawn_points), needed, self._forward_required,
        )

        # Rank the inexpensive checks first, then measure forward continuity
        # until one candidate passes.
        ranked: List[tuple] = []
        for index, point in enumerate(spawn_points):
            waypoint = self._map.get_waypoint(
                point.location, project_to_road=True, lane_type=carla.LaneType.Driving
            )
            if waypoint is None:
                continue
            measurement = self._measure_stretch(waypoint, needed)
            if not self._stretch_is_usable(measurement, needed):
                continue
            limit = self._posted_speed_limit_kmh(waypoint)
            ranked.append(
                (self._speed_limit_rank(limit), measurement["turned"],
                 index, waypoint, limit)
            )
        ranked.sort(key=lambda row: row[:3])

        selected: Optional[tuple] = None
        for rank, turned, index, waypoint, limit in ranked:
            forward, route_usable = self._measure_forward(
                waypoint, self._forward_required
            )
            if not route_usable:
                continue
            selected = (rank, turned, forward, index, limit)
            break

        if selected is None:
            raise SpawnError(
                f"no spawn point on {self._map.name} has both {needed:.1f} m of "
                f"straight, junction-free lane behind it (to place a platoon of "
                f"{self._config.size} at {self._config.initial_gap_m} m spacing) "
                f"and {self._forward_required:.0f} m of drivable lane ahead of it "
                f"(for the leader to drive).\n"
                f"Try a map with longer straights (Town04 and Town06 have "
                f"highway sections), or reduce platoon.size or "
                f"platoon.initial_gap_m.\n"
                f"Inspect the map's spawn points and pin a usable one with "
                f"platoon.spawn_point_index."
            )

        best_rank, best_turned, forward, best_index, best_limit = selected
        _log.info(
            "auto-selected spawn_point_index=%d: %.0f deg of bend over %.1f m "
            "behind, %.0f m of lane ahead (needed %.0f m), road limit %s. "
            "Set platoon.spawn_point_index to pin it.",
            best_index, math.degrees(best_turned), needed,
            forward, self._forward_required,
            "unknown" if best_limit is None else f"{best_limit:.0f} km/h",
        )
        if best_rank == _LIMIT_TOO_SLOW:
            _log.warning(
                "selected spawn point %d has a %.0f km/h sign ahead; with the "
                "configured Traffic Manager margin this is below the %.0f km/h "
                "cruise target",
                best_index,
                best_limit,
                self._config.target_cruise_kmh,
            )
        return best_index

    def _walk_back(self, waypoint: Any, distance: float) -> Any:
        """Walk backwards along the lane, staying on the same road where possible."""
        remaining = distance
        current = waypoint
        achieved = 0.0
        stalled = 0
        heading_change = 0.0
        junction_seen = bool(getattr(current, "is_junction", False))
        max_steps = (
            math.ceil(distance / (_LANE_WALK_STEP * _MIN_WALK_PROGRESS))
            + _MAX_STALLED_STEPS
        )

        for _ in range(max_steps):
            if remaining <= _DISTANCE_TOLERANCE_M:
                break
            step = min(_LANE_WALK_STEP, remaining)
            options = current.previous(step)
            if not options:
                raise SpawnError(
                    f"the lane ends {achieved:.1f} m behind the spawn point; a "
                    f"platoon of {self._config.size} needs ~{distance:.1f} m of "
                    f"continuous lane.\n"
                    f"Inspect the map's spawn points to find a "
                    f"spawn point with enough lane, then set "
                    f"platoon.spawn_point_index."
                )

            chosen = self._choose_continuation(current, options)

            moved = math.hypot(
                chosen.transform.location.x - current.transform.location.x,
                chosen.transform.location.y - current.transform.location.y,
            )
            if not math.isfinite(moved):
                raise SpawnError("the lane graph returned a non-finite waypoint position")

            heading_change += abs(normalise_angle(
                math.radians(chosen.transform.rotation.yaw)
                - math.radians(current.transform.rotation.yaw)
            ))
            junction_seen = junction_seen or bool(
                getattr(chosen, "is_junction", False)
            )
            if junction_seen:
                raise SpawnError(
                    f"the {distance:.1f} m spawn stretch passes through a junction; "
                    "choose a point on an unbranched lane"
                )
            if heading_change > _MAX_SPAWN_HEADING_CHANGE:
                raise SpawnError(
                    f"the lane turns {math.degrees(heading_change):.0f} degrees "
                    f"within the {distance:.1f} m the platoon occupies.\n"
                    "This bend is too sharp for reliable initial gap placement.\n"
                    "Inspect the map's spawn points to find a "
                    "straight stretch, then set platoon.spawn_point_index."
                )

            if moved < step * _MIN_WALK_PROGRESS:
                stalled += 1
                if stalled >= _MAX_STALLED_STEPS:
                    raise SpawnError(
                        f"the lane graph stopped advancing {achieved:.1f} m behind "
                        f"the spawn point: previous() returned a waypoint "
                        f"{moved:.3f} m away when {step:.1f} m was requested, "
                        f"{stalled} times in a row (road {chosen.road_id}, lane "
                        f"{chosen.lane_id}, junction={chosen.is_junction}).\n"
                        f"Inspect the map's spawn points to find a "
                        f"usable spawn point, then set platoon.spawn_point_index."
                    )
            else:
                stalled = 0

            achieved += moved
            current = chosen
            remaining -= moved
        if remaining > _DISTANCE_TOLERANCE_M:
            raise SpawnError(
                f"the lane graph did not complete the {distance:.1f} m backward "
                f"walk within {max_steps} steps"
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

    # spawning
    def _spawn_actor(self, blueprint: Any, transform: Any, label: str) -> Any:
        """Spawn one actor, reporting the usual causes clearly on failure."""
        actor = self._world.try_spawn_actor(blueprint, self._lifted(transform))
        if actor is None:
            raise SpawnError(
                f"could not spawn {label} ({blueprint.id}) at "
                f"({transform.location.x:.1f}, {transform.location.y:.1f}). The "
                "pose may intersect another actor or map geometry. Clean up the "
                "previous run and check the selected spawn point and gap."
            )
        try:
            self._registry.register(actor, label=f"{label}:{blueprint.id}#{actor.id}")
        except BaseException:
            try:
                actor.destroy()
            except Exception:
                pass
            raise
        return actor

    def spawn_platoon(self, settle: Optional[Callable[[], Any]] = None) -> List[Vehicle]:
        """Spawn the full platoon, leader first, along a single lane."""
        if self._spawn_started:
            raise SpawnError("a VehicleFactory can only spawn one platoon")
        self._spawn_started = True

        def advance() -> None:
            if settle is not None:
                settle()
            else:
                try:
                    self._world.tick()
                except Exception as exc:  # pragma: no cover - version dependent
                    raise SpawnError(
                        "could not advance the world after spawning "
                        f"({exc}). Pass a settle callable to spawn_platoon() "
                        "when the simulation clock owns world ticks."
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
        if not all(
            math.isfinite(value) and value > 0.0
            for value in (leader.length, leader.width)
        ) or not all(
            math.isfinite(value)
            for value in (leader.front_overhang, leader.rear_overhang)
        ):
            raise SpawnError(
                "leader has invalid planar bounding-box geometry"
            )
        _log.info(
            "spawned leader %s (id=%d, length=%.2f m)",
            leader.type_id, leader.id, leader.length,
        )

        # Cumulative actor-origin distance behind the leader.
        cumulative = 0.0
        previous_rear = leader.rear_overhang

        for index in range(1, cfg.size):
            blueprint = self._configure_blueprint(
                self.resolve_blueprint(follower_bp_template, cfg.blueprint_fallbacks),
                f"platoon_follower_{index}",
            )
            # Spawn conservatively, then correct for the actor's front overhang.
            cumulative += (
                cfg.initial_gap_m + previous_rear + _PROVISIONAL_EXTENT_X
            )
            waypoint = self._walk_back(head, cumulative)

            actor = self._spawn_actor(blueprint, waypoint.transform, f"follower_{index}")
            follower = Vehicle(
                actor=actor,
                role=PlatoonRole.FOLLOWER,
                platoon_index=index,
                platoon_id=cfg.platoon_id,
                name=f"follower_{index}",
            )

            if not all(
                math.isfinite(value) and value > 0.0
                for value in (follower.length, follower.width)
            ) or not all(
                math.isfinite(value)
                for value in (follower.front_overhang, follower.rear_overhang)
            ):
                raise SpawnError(
                    f"follower_{index} has invalid planar bounding-box geometry"
                )
            correction = follower.front_overhang - _PROVISIONAL_EXTENT_X
            cumulative += correction
            corrected = self._walk_back(head, cumulative)
            actor.set_transform(self._lifted(corrected.transform))
            if abs(correction) > _POSITION_TOLERANCE_M:
                _log.debug(
                    "follower_%d: corrected spawn pose by %.2f m for its true "
                    "front overhang %.2f m", index, correction, follower.front_overhang,
                )

            vehicles.append(follower)
            previous_rear = follower.rear_overhang
            _log.info(
                "spawned follower_%d %s (id=%d, length=%.2f m)",
                index, follower.type_id, follower.id, follower.length,
            )

        if cfg.enforce_identical_physics:
            self._match_physics(vehicles)

        # Advance twice so spawned and repositioned actors are visible in the
        # world snapshot before geometry is measured.
        advance()
        advance()

        self._verify_spawn_geometry(vehicles)
        return vehicles

    # physics matching
    def _match_physics(self, vehicles: Sequence[Vehicle]) -> None:
        """Apply the leader's physics control to every follower."""
        if len(vehicles) < 2:
            return
        try:
            reference = vehicles[0].get_physics_control()
        except Exception as exc:  # pragma: no cover - version dependent
            raise SpawnError(
                f"could not read the leader's physics control: {exc}"
            ) from exc

        for vehicle in vehicles[1:]:
            try:
                vehicle.apply_physics_control(reference)
            except Exception as exc:  # pragma: no cover
                raise SpawnError(
                    f"could not apply the leader's physics control to "
                    f"{vehicle.name}: {exc}"
                ) from exc

        _log.info(
            "applied leader physics to %d followers (mass=%.0f kg)",
            len(vehicles) - 1,
            getattr(reference, "mass", float("nan")),
        )

    # verification
    def _verify_spawn_geometry(self, vehicles: Sequence[Vehicle]) -> None:
        """Measure and report the achieved gaps.

        The stored values are used by :meth:`spawn_geometry_report`, so later
        vehicle movement does not change the initial metadata.
        """
        target = self._config.initial_gap_m
        gaps: list[float] = []
        for index in range(1, len(vehicles)):
            gap = vehicles[index].gap_to(vehicles[index - 1])
            if not math.isfinite(gap):
                raise SpawnError(
                    f"initial gap for follower_{index} is not finite ({gap!r})"
                )
            gaps.append(gap)
            error = gap - target
            level = _log.warning if abs(error) > 1.0 else _log.info
            level(
                "initial gap follower_%d -> %s: %.2f m (target %.2f m, error %+.2f m)",
                index, vehicles[index - 1].name, gap, target, error,
            )
            if gap <= 0.0:
                raise SpawnError(
                    f"follower_{index} has non-positive longitudinal clearance "
                    f"to the vehicle ahead (gap={gap:.2f} m); check the spawn "
                    "point, vehicle geometry, and initial gap"
                )
        self._initial_gaps = gaps

    def spawn_geometry_report(self, vehicles: Sequence[Vehicle]) -> dict:
        """Serializable spawn summary for the run metadata."""
        if self._initial_gaps is None:
            raise SpawnError("spawn geometry has not been verified")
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
            "initial_gaps_m": [round(gap, 3) for gap in self._initial_gaps],
        }
