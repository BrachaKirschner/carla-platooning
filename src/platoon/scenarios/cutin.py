"""Cut-in scenario: a foreign vehicle takes the gap."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, List, Optional

from platoon.config.schema import CutInConfig
from platoon.core.types import ControlCommand
from platoon.utils.geometry import normalise_angle
from platoon.telemetry.console import get_logger
from platoon.vehicles.vehicle import Vehicle

__all__ = ["CutInScenario"]

_log = get_logger(__name__)


@dataclass
class CutInState:
    """Progress of the manoeuvre, for telemetry and assertions."""

    spawned: bool = False
    merging: bool = False
    completed: bool = False
    spawn_time: Optional[float] = None
    merge_start: Optional[float] = None
    merge_end: Optional[float] = None
    lateral_offset: float = 0.0
    #: When the intruder first came within the follower's lateral gate, i.e.
    #: the first instant at which it could possibly be the relevant target.
    #: Detection latency is measured from here.
    entered_lane: Optional[float] = None


class CutInScenario:
    """Spawns a vehicle in the adjacent lane and merges it into the gap.

    The intruder is driven by an explicit trajectory rather than by CARLA's
    TrafficManager, for the same reason as the leader: a
    reproducible experiment needs the disturbance to be identical in every
    repetition, and the TrafficManager guarantees nothing of the sort.
    """

    def __init__(
        self,
        config: CutInConfig,
        world: Any,
        registry: Any,
        target_follower: Vehicle,
        predecessor: Vehicle,
        mapper_config: Any = None,
    ) -> None:
        """
        Args:
            config: Timing and geometry of the manoeuvre.
            world: The CARLA world.
            registry: Actor registry, so the intruder is destroyed on teardown.
            target_follower: The follower whose gap will be taken.
            predecessor: The vehicle currently ahead of that follower.
        """
        self._cfg = config
        from platoon.config.schema import MapperConfig

        self._cfg_mapper = mapper_config or MapperConfig()
        self._world = world
        self._registry = registry
        self._follower = target_follower
        self._predecessor = predecessor
        self._vehicle: Optional[Vehicle] = None
        # The intruder uses the SAME calibrated inverse model as the platoon.
        # A hand-rolled throttle heuristic was used first and it could not hold
        # cruise: 0.3 throttle yields -0.26 m/s^2 at 22 m/s once drag is
        # accounted for, so the "cut-in" vehicle quietly fell 130 m behind and
        # the scenario tested nothing. Reusing the mapper is both correct and
        # the reason it was built as a separate component.
        self._mapper: Optional[Any] = None
        self._state = CutInState()
        self._start_time: Optional[float] = None
        self._lateral = config.lane_offset_m
        self._merge_start_lateral: Optional[float] = None
        self._target_ahead: Optional[float] = None

    def _adjacent_lane_transform(self, ahead: float, carla: Any) -> Optional[Any]:
        """Return a spawn pose on a real, same-direction adjacent lane."""
        road_map = self._world.get_map()
        follower_tf = self._follower.actor.get_transform()
        try:
            base = road_map.get_waypoint(
                follower_tf.location,
                project_to_road=True,
                lane_type=carla.LaneType.Driving,
            )
        except (AttributeError, TypeError):
            return None
        if not hasattr(base, "get_left_lane"):
            return None

        candidates = []
        for getter_name in ("get_left_lane", "get_right_lane"):
            getter = getattr(base, getter_name, None)
            lane = getter() if getter is not None else None
            if lane is None or lane.lane_type != carla.LaneType.Driving:
                continue
            heading_delta = abs(normalise_angle(math.radians(
                lane.transform.rotation.yaw - follower_tf.rotation.yaw
            )))
            if heading_delta > math.radians(45.0):
                continue
            candidates.append((heading_delta, lane))
        if not candidates:
            raise RuntimeError(
                "cut-in scenario requires a same-direction adjacent driving "
                "lane at the event location"
            )

        _, lane = min(candidates, key=lambda item: item[0])
        dx = lane.transform.location.x - follower_tf.location.x
        dy = lane.transform.location.y - follower_tf.location.y
        yaw = math.radians(follower_tf.rotation.yaw)
        signed_offset = -dx * math.sin(yaw) + dy * math.cos(yaw)
        self._lateral = signed_offset

        continuations = lane.next(ahead)
        if continuations:
            lane = min(
                continuations,
                key=lambda wp: abs(normalise_angle(math.radians(
                    wp.transform.rotation.yaw - follower_tf.rotation.yaw
                ))),
            )
        transform = lane.transform
        transform.location.z += 0.3
        _log.info(
            "selected adjacent driving lane road=%s lane=%s offset=%.2f m "
            "spawn=(%.1f, %.1f) yaw=%.1f deg",
            lane.road_id, lane.lane_id, signed_offset,
            transform.location.x, transform.location.y,
            transform.rotation.yaw,
        )
        return transform

    # lifecycle
    def _spawn(self, now: float) -> None:
        """Place the intruder in the adjacent lane, alongside the gap."""
        from platoon.core.enums import PlatoonRole
        from platoon.simulation.carla_api import get_carla

        carla = get_carla()
        library = self._world.get_blueprint_library()
        matches = library.filter(self._cfg.blueprint)
        if not matches:
            matches = library.filter("vehicle.*")
        if not matches:  # pragma: no cover - defensive
            _log.error("no vehicle blueprint available for the cut-in")
            return
        blueprint = matches[0]
        if blueprint.has_attribute("role_name"):
            blueprint.set_attribute("role_name", "cutin_vehicle")

        # Positioned alongside the follower, offset into the next lane and
        # slightly ahead, so the merge is a lateral move rather than an
        # overtake -- the case the platoon cannot simply out-accelerate.
        follower_tf = self._follower.actor.get_transform()
        yaw = math.radians(follower_tf.rotation.yaw)
        # Positioned as a FRACTION of the current gap, not by a raw offset.
        # A centre-to-centre offset of 12 m left only a 5.4 m bumper-to-bumper
        # gap once both vehicles' half-lengths were removed -- close enough
        # that the merge was effectively a collision rather than a cut-in.
        current_gap = self._follower.gap_to(self._predecessor)
        if not math.isfinite(current_gap) or current_gap <= 0.0:
            current_gap = self._cfg.longitudinal_offset_m
        ahead = (
            self._follower.front_overhang
            + self._cfg.gap_fraction * current_gap
        )
        transform = self._adjacent_lane_transform(ahead, carla)
        if transform is None:
            transform = carla.Transform(
                carla.Location(
                    x=follower_tf.location.x + ahead * math.cos(yaw)
                    - self._lateral * math.sin(yaw),
                    y=follower_tf.location.y + ahead * math.sin(yaw)
                    + self._lateral * math.cos(yaw),
                    z=follower_tf.location.z + 0.3,
                ),
                follower_tf.rotation,
            )

        actor = self._world.try_spawn_actor(blueprint, transform)
        if actor is None:
            _log.warning("cut-in vehicle could not be spawned; slot occupied")
            return
        self._registry.register(actor, label=f"cutin:{blueprint.id}#{actor.id}")
        self._vehicle = Vehicle(
            actor=actor, role=PlatoonRole.TRAFFIC, platoon_index=-1,
            platoon_id=0, name="cutin",
        )
        # CARLA may return the previous snapshot's default transform during
        # the same frame in which an actor is spawned.  Use the authoritative
        # transform passed to ``try_spawn_actor`` for geometry and initial
        # velocity; reading actor.get_transform() here once launched the car
        # along world +x instead of along its lane and caused an immediate
        # side impact with the target follower.
        dx = transform.location.x - follower_tf.location.x
        dy = transform.location.y - follower_tf.location.y
        longitudinal = dx * math.cos(yaw) + dy * math.sin(yaw)
        lateral = -dx * math.sin(yaw) + dy * math.cos(yaw)
        self._target_ahead = longitudinal
        self._state.lateral_offset = lateral
        _log.info(
            "cut-in spawn clearance: longitudinal=%.2f m lateral=%.2f m, "
            "centre distance=%.2f m, bumper distance=%.2f m",
            longitudinal, lateral, math.hypot(dx, dy),
            math.hypot(dx, dy)
            - self._follower.front_overhang
            - self._vehicle.rear_overhang,
        )
        # Matched to the platoon's speed so the manoeuvre is a merge, not a
        # closing overtake.
        spawn_heading = math.radians(transform.rotation.yaw)
        actor.set_target_velocity(carla.Vector3D(
            x=self._follower.speed * math.cos(spawn_heading),
            y=self._follower.speed * math.sin(spawn_heading),
            z=0.0,
        ))
        from platoon.control.mapper import ControlMapper

        self._mapper = ControlMapper(self._cfg_mapper)
        self._state.spawned = True
        self._state.spawn_time = now
        _log.info("cut-in vehicle spawned alongside %s", self._follower.name)

    def tick(self, now: float) -> Optional[CutInState]:
        """Advance the manoeuvre. Returns the state, or ``None`` if inactive."""
        if not self._cfg.enabled:
            return None
        if self._start_time is None:
            self._start_time = now

        elapsed = now - self._start_time
        if not self._state.spawned:
            if elapsed >= self._cfg.spawn_time_s:
                self._spawn(now)
            return self._state

        if self._vehicle is None:
            return self._state

        merge_at = self._cfg.spawn_time_s + self._cfg.merge_delay_s
        if elapsed < merge_at:
            self._hold_lane(now)
            return self._state

        if not self._state.merging:
            self._state.merging = True
            self._state.merge_start = now
            _log.warning("cut-in merge beginning into the gap ahead of %s",
                         self._follower.name)

        self._merge(now, elapsed - merge_at)
        return self._state

    # motion
    def _hold_lane(self, now: float) -> None:
        """Track the platoon's speed in the adjacent lane."""
        self._drive(target_lateral=self._lateral)

    def _merge(self, now: float, since_merge: float) -> None:
        """Move laterally into the platoon's lane over the merge duration."""
        fraction = min(1.0, since_merge / max(self._cfg.merge_duration_s, 1e-6))
        # Smoothstep rather than linear: a linear lateral profile implies a
        # step in lateral velocity at both ends, which no vehicle executes and
        # which would make the radar's azimuth trace unrepresentative.
        eased = fraction * fraction * (3.0 - 2.0 * fraction)
        # Preserve the side selected from CARLA's lane topology.  The adjacent
        # lane may lie on either side of the platoon.
        if self._merge_start_lateral is None:
            self._merge_start_lateral = self._lateral
        self._lateral = self._merge_start_lateral * (1.0 - eased)
        actual_lateral = self._drive(target_lateral=self._lateral)
        self._state.lateral_offset = actual_lateral
        if (
            self._state.entered_lane is None
            and abs(actual_lateral) <= self._cfg.lane_half_width_m
        ):
            self._state.entered_lane = now
            _log.warning("cut-in vehicle has entered the platoon's lane")

        if fraction >= 1.0 and not self._state.completed:
            self._state.completed = True
            self._state.merge_end = now
            _log.info("cut-in merge complete")

    def _drive(self, target_lateral: float) -> float:
        """Hold the reserved longitudinal slot and track a lateral offset.

        Returns the measured lateral offset.  Scenario milestones must be
        based on vehicle motion, never on the command profile.
        """
        assert self._vehicle is not None
        transform = self._vehicle.actor.get_transform()

        # Lateral offset relative to the follower's lane centre line.
        follower_tf = self._follower.actor.get_transform()
        dx = transform.location.x - follower_tf.location.x
        dy = transform.location.y - follower_tf.location.y
        follower_yaw = math.radians(follower_tf.rotation.yaw)
        longitudinal = dx * math.cos(follower_yaw) + dy * math.sin(follower_yaw)
        lateral = -dx * math.sin(follower_yaw) + dy * math.cos(follower_yaw)
        # Lateral law: proportional on cross-track error, damped by heading.
        #
        # The sign follows CARLA's left-handed frame: +y is the vehicle's
        # right, and positive steer turns right. To reduce a positive lateral
        # offset the vehicle must turn LEFT, so a negative error (target below
        # current offset) must produce negative steer -- i.e. steer tracks the
        # error directly, with no sign inversion. The inverted form steered the
        # intruder AWAY from the lane, saturated at hard lock and drove it in a
        # circle 180 m off course, which is why the scenario detected nothing.
        error = target_lateral - lateral
        # Heading damping. Cross-track error alone is a pure integrator through
        # the vehicle's kinematics, so a proportional law on it oscillates or
        # overshoots. Damping on the heading difference makes the approach
        # asymptotic -- the standard Stanley-style construction.
        heading_error = normalise_angle(
            math.radians(transform.rotation.yaw)
            - math.radians(follower_tf.rotation.yaw)
        )
        steer = self._cfg.steer_gain * error - self._cfg.heading_gain * heading_error
        steer = max(-0.3, min(0.3, steer))

        # Holding an absolute nominal speed is not enough: small plant-model
        # errors accumulate for several seconds and can move the intruder from
        # the middle of the gap into a truck before it crosses the lane line.
        # Regulate its reserved along-track slot relative to the target
        # follower, with a bounded correction around the follower's speed.
        slot_error = (self._target_ahead or longitudinal) - longitudinal
        target_speed = self._follower.speed + max(-2.0, min(2.0, 0.5 * slot_error))
        speed_error = target_speed - self._vehicle.speed
        desired_accel = max(-3.0, min(1.5, 1.0 * speed_error))
        state = self._vehicle.get_ground_truth(0.0)
        self._vehicle.apply_control(
            self._mapper.to_command(desired_accel, steer, state, 0.05)
        )
        return lateral

    # accessors
    @property
    def vehicle(self) -> Optional[Vehicle]:
        return self._vehicle

    @property
    def state(self) -> CutInState:
        return self._state

    @property
    def active(self) -> bool:
        return self._state.spawned and not self._state.completed

    def gap_to_follower(self) -> float:
        """Current bumper-to-bumper gap from the follower to the intruder."""
        if self._vehicle is None:
            return math.inf
        return self._follower.gap_to(self._vehicle)
