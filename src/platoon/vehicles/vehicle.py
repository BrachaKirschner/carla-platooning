"""Typed wrapper around a CARLA vehicle actor.

This is the project's ``VehicleInterface``: the single boundary where domain
types meet CARLA types. Everything above it speaks :class:`EgoState` and
:class:`ControlCommand`; everything below speaks ``carla.Transform`` and
``carla.VehicleControl``.

Three unit conversions are handled here once, rather than being rediscovered
in every consumer:

* **Yaw is degrees in CARLA, radians everywhere else.** Mixing them produces
  a steering controller that is wrong by a factor of 57.
* **Angular velocity is deg/s in CARLA.**
* **Acceleration is a world-frame vector in CARLA**, but controllers need the
  scalar *longitudinal* component. The body-x projection is done here so that
  no two consumers can project it differently.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional

from platoon.core.enums import DataSource, PlatoonRole
from platoon.core.types import ControlCommand, EgoState
from platoon.simulation.carla_api import get_carla
from platoon.telemetry.console import get_logger
from platoon.utils.geometry import bumper_to_bumper_gap, longitudinal_projection

__all__ = ["Vehicle"]

_log = get_logger(__name__)


class Vehicle:
    """A platoon member: CARLA actor plus role, index and sensor ownership."""

    def __init__(
        self,
        actor: Any,
        role: PlatoonRole,
        platoon_index: int,
        platoon_id: int = 1,
        name: str = "",
    ) -> None:
        self._actor = actor
        self._role = role
        self._platoon_index = platoon_index
        self._platoon_id = platoon_id
        self._name = name or f"{role}_{platoon_index}"
        self._sensors: Dict[str, Any] = {}

        # Half-length along the body-x axis, cached: it is constant for the
        # actor's lifetime and is read on every gap computation.
        try:
            self._extent_x = float(actor.bounding_box.extent.x)
            self._extent_y = float(actor.bounding_box.extent.y)
        except AttributeError:  # pragma: no cover - stand-in actors
            self._extent_x = 2.5
            self._extent_y = 1.2

        self._last_command = ControlCommand.neutral()

    # -- identity ----------------------------------------------------------- #
    @property
    def actor(self) -> Any:
        return self._actor

    @property
    def id(self) -> int:
        return int(self._actor.id)

    @property
    def name(self) -> str:
        return self._name

    @property
    def role(self) -> PlatoonRole:
        return self._role

    @property
    def platoon_index(self) -> int:
        """Position in the platoon; 0 is the leader."""
        return self._platoon_index

    @property
    def platoon_id(self) -> int:
        return self._platoon_id

    @property
    def is_leader(self) -> bool:
        return self._role is PlatoonRole.LEADER

    @property
    def extent_x(self) -> float:
        """Bounding-box half-length, metres. Full length is ``2 * extent_x``."""
        return self._extent_x

    @property
    def length(self) -> float:
        return 2.0 * self._extent_x

    @property
    def width(self) -> float:
        return 2.0 * self._extent_y

    @property
    def type_id(self) -> str:
        try:
            return str(self._actor.type_id)
        except AttributeError:  # pragma: no cover
            return "unknown"

    @property
    def is_alive(self) -> bool:
        try:
            return bool(self._actor.is_alive)
        except AttributeError:  # pragma: no cover
            return True

    # -- state -------------------------------------------------------------- #
    def get_ground_truth(self, sim_time: float) -> EgoState:
        """Exact kinematic state from the simulator.

        Ground truth is used for two things only: bootstrapping Phase 1 before
        sensors exist, and serving as the reference against which estimator
        error is measured from Phase 2 onward. It must never reach a controller
        once sensing is in place, or the reported results would describe a
        system that cannot exist.
        """
        transform = self._actor.get_transform()
        velocity = self._actor.get_velocity()
        acceleration = self._actor.get_acceleration()
        angular = self._actor.get_angular_velocity()

        heading = math.radians(transform.rotation.yaw)
        vx, vy, vz = float(velocity.x), float(velocity.y), float(velocity.z)
        speed = math.hypot(vx, vy)

        # Longitudinal (body-x) component of the world-frame acceleration.
        accel = longitudinal_projection(
            (float(acceleration.x), float(acceleration.y)), heading
        )

        return EgoState(
            t=sim_time,
            position=(
                float(transform.location.x),
                float(transform.location.y),
                float(transform.location.z),
            ),
            heading=heading,
            speed=speed,
            velocity=(vx, vy, vz),
            accel=accel,
            yaw_rate=math.radians(float(angular.z)),
            source=int(DataSource.GROUND_TRUTH),
        )

    def gap_to(self, leader: "Vehicle") -> float:
        """Ground-truth bumper-to-bumper gap to a vehicle ahead.

        Used to score the estimator, and as the Phase 1 measurement before
        sensors exist. Negative values indicate overlap and are preserved.
        """
        self_tf = self._actor.get_transform()
        lead_tf = leader.actor.get_transform()
        return bumper_to_bumper_gap(
            follower_position=(float(self_tf.location.x), float(self_tf.location.y)),
            follower_heading=math.radians(self_tf.rotation.yaw),
            follower_extent_x=self._extent_x,
            leader_position=(float(lead_tf.location.x), float(lead_tf.location.y)),
            leader_extent_x=leader.extent_x,
        )

    @property
    def speed(self) -> float:
        """Scalar planar speed, m/s."""
        velocity = self._actor.get_velocity()
        return math.hypot(float(velocity.x), float(velocity.y))

    # -- actuation ---------------------------------------------------------- #
    def apply_control(self, command: ControlCommand) -> None:
        """Send a command to the actor, resolving throttle/brake conflicts.

        Arbitration lives here, at the single actuation boundary: if both
        pedals are commanded, brake wins and throttle is zeroed. Letting both
        through produces a vehicle that fights itself and a jerk trace that is
        impossible to interpret.
        """
        carla = get_carla()
        throttle, brake = command.throttle, command.brake
        if brake > 0.0 and throttle > 0.0:
            _log.debug(
                "%s: simultaneous throttle=%.2f and brake=%.2f; brake takes priority",
                self._name, throttle, brake,
            )
            throttle = 0.0

        self._actor.apply_control(
            carla.VehicleControl(
                throttle=float(throttle),
                steer=float(command.steer),
                brake=float(brake),
                hand_brake=bool(command.hand_brake),
                reverse=bool(command.reverse),
                manual_gear_shift=False,
            )
        )
        self._last_command = ControlCommand(
            throttle=throttle,
            brake=brake,
            steer=command.steer,
            hand_brake=command.hand_brake,
            reverse=command.reverse,
        )

    @property
    def last_command(self) -> ControlCommand:
        """The command most recently applied, for telemetry."""
        return self._last_command

    def set_target_velocity(self, speed_ms: float) -> None:
        """Inject an initial velocity along the vehicle's heading.

        Lets a scenario begin at cruise instead of spending 30 s accelerating
        from rest, which keeps runs short and removes an irrelevant transient
        from the KPI window.
        """
        carla = get_carla()
        transform = self._actor.get_transform()
        heading = math.radians(transform.rotation.yaw)
        self._actor.set_target_velocity(
            carla.Vector3D(
                x=speed_ms * math.cos(heading),
                y=speed_ms * math.sin(heading),
                z=0.0,
            )
        )

    def set_autopilot(self, enabled: bool, traffic_manager_port: int = 8000) -> None:
        """Toggle CARLA's TrafficManager autopilot for this actor."""
        self._actor.set_autopilot(enabled, traffic_manager_port)

    def set_simulate_physics(self, enabled: bool) -> None:
        self._actor.set_simulate_physics(enabled)

    # -- physics ------------------------------------------------------------ #
    def get_physics_control(self) -> Any:
        return self._actor.get_physics_control()

    def apply_physics_control(self, physics: Any) -> None:
        self._actor.apply_physics_control(physics)

    def physics_summary(self) -> Dict[str, Any]:
        """Key physics parameters, archived to evidence the matching claim.

        Attributes are read defensively: the ``VehiclePhysicsControl`` field
        set differs across CARLA versions, and a missing attribute must not
        abort a run.
        """
        try:
            physics = self._actor.get_physics_control()
        except Exception:  # pragma: no cover - stand-in actors
            return {}
        summary: Dict[str, Any] = {}
        for attr in ("mass", "max_rpm", "moi", "drag_coefficient",
                     "damping_rate_full_throttle", "final_ratio"):
            value = getattr(physics, attr, None)
            if value is not None:
                summary[attr] = float(value)
        wheels = getattr(physics, "wheels", None)
        if wheels:
            summary["wheel_count"] = len(wheels)
            summary["max_brake_torque"] = [
                float(getattr(w, "max_brake_torque", 0.0)) for w in wheels
            ]
            summary["tire_friction"] = [
                float(getattr(w, "tire_friction", 0.0)) for w in wheels
            ]
        return summary

    # -- sensors ------------------------------------------------------------ #
    def attach_sensor(self, name: str, sensor: Any) -> None:
        self._sensors[name] = sensor

    def get_sensor(self, name: str) -> Optional[Any]:
        return self._sensors.get(name)

    @property
    def sensors(self) -> Dict[str, Any]:
        return dict(self._sensors)

    def __repr__(self) -> str:  # pragma: no cover - diagnostic
        return (
            f"Vehicle(name={self._name!r}, id={self.id}, role={self._role}, "
            f"index={self._platoon_index}, type={self.type_id})"
        )
