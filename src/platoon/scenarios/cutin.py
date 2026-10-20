"""Cut-in scenario: a foreign vehicle takes the gap.

The manoeuvre that breaks the assumption every previous phase relied on. Phases
1-4 all assumed the vehicle ahead is *the* predecessor: a known platoon member,
transmitting its acceleration, matched in physics, and cooperating. A cut-in
violates all four at once.

What makes it hard is not detecting a new object — radar sees it immediately.
It is that three subsystems must agree about *which* vehicle is now ahead:

* the **associator** must re-target, and its track-continuity stage will
  correctly see the intruder as a new track rather than a discontinuity in the
  old one (which is why continuity was built in Phase 2);
* the **fusion layer** will find the V2V predecessor id no longer matching the
  radar target, which is exactly what the cross-check residual added in Phase 3
  detects;
* the **FSM** must open a gap it did not plan for, against a vehicle whose
  behaviour is entirely unknown.

The intruder is a real spawned actor, not a synthetic radar return. A synthetic
target would exercise the association logic while bypassing the physics — the
follower's radar would see something its controller could never actually
collide with, and the safety result would be meaningless.
"""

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
    TrafficManager, for the same reason the leader is (PHASE1 §2.7): a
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

    # -- lifecycle ----------------------------------------------------------- #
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
            self._follower.extent_x
            + self._cfg.gap_fraction * current_gap
        )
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
        # Matched to the platoon's speed so the manoeuvre is a merge, not a
        # closing overtake.
        self._vehicle.set_target_velocity(self._follower.speed)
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

    # -- motion -------------------------------------------------------------- #
    def _hold_lane(self, now: float) -> None:
        """Track the platoon's speed in the adjacent lane."""
        self._drive(target_lateral=self._cfg.lane_offset_m)

    def _merge(self, now: float, since_merge: float) -> None:
        """Move laterally into the platoon's lane over the merge duration."""
        fraction = min(1.0, since_merge / max(self._cfg.merge_duration_s, 1e-6))
        # Smoothstep rather than linear: a linear lateral profile implies a
        # step in lateral velocity at both ends, which no vehicle executes and
        # which would make the radar's azimuth trace unrepresentative.
        eased = fraction * fraction * (3.0 - 2.0 * fraction)
        self._lateral = self._cfg.lane_offset_m * (1.0 - eased)
        self._state.lateral_offset = self._lateral
        if (
            self._state.entered_lane is None
            and abs(self._lateral) <= self._cfg.lane_half_width_m
        ):
            self._state.entered_lane = now
            _log.warning("cut-in vehicle has entered the platoon's lane")
        self._drive(target_lateral=self._lateral)

        if fraction >= 1.0 and not self._state.completed:
            self._state.completed = True
            self._state.merge_end = now
            _log.info("cut-in merge complete")

    def _drive(self, target_lateral: float) -> None:
        """Hold speed and steer towards the target lateral offset."""
        assert self._vehicle is not None
        transform = self._vehicle.actor.get_transform()

        # Lateral offset relative to the follower's lane centre line.
        follower_tf = self._follower.actor.get_transform()
        dx = transform.location.x - follower_tf.location.x
        dy = transform.location.y - follower_tf.location.y
        lateral = -dx * math.sin(math.radians(follower_tf.rotation.yaw)) + dy * math.cos(
            math.radians(follower_tf.rotation.yaw)
        )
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

        # Speed held at the platoon's, so the intruder neither escapes nor
        # rear-ends the vehicle it merges behind. The demand is an
        # ACCELERATION, inverted to pedals by the calibrated mapper -- the same
        # separation the platoon's own controllers use.
        speed_error = self._cfg.speed_kmh / 3.6 - self._vehicle.speed
        desired_accel = max(-3.0, min(1.5, 1.0 * speed_error))
        state = self._vehicle.get_ground_truth(0.0)
        self._vehicle.apply_control(
            self._mapper.to_command(desired_accel, steer, state, 0.05)
        )

    # -- accessors ----------------------------------------------------------- #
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
