"""Typed wrapper around a CARLA vehicle actor."""

from __future__ import annotations

import math
from typing import Any, Dict, Tuple

from platoon.core.enums import DataSource, PlatoonRole
from platoon.core.types import ControlCommand, EgoState
from platoon.simulation.carla_api import get_carla
from platoon.telemetry.console import get_logger
from platoon.utils.geometry import bumper_to_bumper_gap, longitudinal_projection

__all__ = ["Vehicle"]

_log = get_logger(__name__)


class Vehicle:
    """A CARLA vehicle actor with its platoon identity."""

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

        # Bounding-box geometry is fixed for the actor's lifetime.
        try:
            bounding_box = actor.bounding_box
            self._extent_x = float(bounding_box.extent.x)
            self._extent_y = float(bounding_box.extent.y)
            box_location = getattr(bounding_box, "location", None)
            box_rotation = getattr(bounding_box, "rotation", None)
            self._box_offset_x = float(getattr(box_location, "x", 0.0))
            self._box_offset_y = float(getattr(box_location, "y", 0.0))
            self._box_yaw = math.radians(float(getattr(box_rotation, "yaw", 0.0)))
        except AttributeError:  # pragma: no cover - stand-in actors
            self._extent_x = 2.5
            self._extent_y = 1.2
            self._box_offset_x = 0.0
            self._box_offset_y = 0.0
            self._box_yaw = 0.0

        # Projection of the box onto the vehicle's forward axis. This remains
        # a planar approximation; pitch, roll and height do not affect spacing.
        self._longitudinal_extent = (
            abs(self._extent_x * math.cos(self._box_yaw))
            + abs(self._extent_y * math.sin(self._box_yaw))
        )

        self._last_command = ControlCommand.neutral()

    # identity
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
        """Half-length along the bounding box's local x-axis, metres."""
        return self._extent_x

    @property
    def length(self) -> float:
        return 2.0 * self._longitudinal_extent

    @property
    def width(self) -> float:
        return 2.0 * self._extent_y

    @property
    def front_overhang(self) -> float:
        """Distance from the actor origin to the front of its planar box."""
        return self._box_offset_x + self._longitudinal_extent

    @property
    def rear_overhang(self) -> float:
        """Distance from the actor origin to the rear of its planar box."""
        return self._longitudinal_extent - self._box_offset_x

    @property
    def type_id(self) -> str:
        try:
            return str(self._actor.type_id)
        except AttributeError:  # pragma: no cover
            return "unknown"

    @property
    def is_alive(self) -> bool:
        return bool(getattr(self._actor, "is_alive", False))

    # state
    def get_ground_truth(self, sim_time: float) -> EgoState:
        """Return the simulator-reported kinematic state at ``sim_time``."""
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

    def _bounding_box_pose(self, transform: Any) -> Tuple[Tuple[float, float], float]:
        """Return the planar box centre and vehicle heading in world coordinates."""
        actor_heading = math.radians(float(transform.rotation.yaw))
        cos_h, sin_h = math.cos(actor_heading), math.sin(actor_heading)
        centre = (
            float(transform.location.x)
            + self._box_offset_x * cos_h
            - self._box_offset_y * sin_h,
            float(transform.location.y)
            + self._box_offset_x * sin_h
            + self._box_offset_y * cos_h,
        )
        return centre, actor_heading

    def gap_to(self, leader: "Vehicle") -> float:
        """Return the bumper-to-bumper gap to an assigned vehicle ahead.

        Spawn checks and the ground-truth estimator use this measurement.
        Negative values indicate overlap and are preserved.
        """
        self_tf = self._actor.get_transform()
        lead_tf = leader.actor.get_transform()
        self_position, self_heading = self._bounding_box_pose(self_tf)
        leader_position, leader_heading = leader._bounding_box_pose(lead_tf)
        return bumper_to_bumper_gap(
            follower_position=self_position,
            follower_heading=self_heading,
            follower_extent_x=self._longitudinal_extent,
            leader_position=leader_position,
            leader_extent_x=leader._longitudinal_extent,
            leader_heading=leader_heading,
        )

    @property
    def speed(self) -> float:
        """Scalar planar speed, m/s."""
        velocity = self._actor.get_velocity()
        return math.hypot(float(velocity.x), float(velocity.y))

    # actuation
    def apply_control(self, command: ControlCommand) -> None:
        """Apply a command, giving the brake priority over the throttle."""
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
        """Set an initial planar velocity along the vehicle's current yaw."""
        speed_ms = float(speed_ms)
        if not math.isfinite(speed_ms) or speed_ms < 0.0:
            raise ValueError(f"speed_ms must be finite and non-negative, got {speed_ms!r}")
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

    # physics
    def get_physics_control(self) -> Any:
        return self._actor.get_physics_control()

    def apply_physics_control(self, physics: Any) -> None:
        self._actor.apply_physics_control(physics)

    def physics_summary(self) -> Dict[str, Any]:
        """Return selected physics parameters for run metadata.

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
            try:
                number = float(value)
            except (TypeError, ValueError):
                continue
            if math.isfinite(number):
                summary[attr] = number
        wheels = getattr(physics, "wheels", None)
        if wheels:
            summary["wheel_count"] = len(wheels)
            for source_name, summary_name in (
                ("max_brake_torque", "max_brake_torque"),
                ("tire_friction", "tire_friction"),
            ):
                values = []
                for wheel in wheels:
                    try:
                        value = float(getattr(wheel, source_name))
                    except (AttributeError, TypeError, ValueError):
                        break
                    if not math.isfinite(value):
                        break
                    values.append(value)
                if len(values) == len(wheels):
                    summary[summary_name] = values
        return summary

    def __repr__(self) -> str:  # pragma: no cover - diagnostic
        return (
            f"Vehicle(name={self._name!r}, id={self.id}, role={self._role}, "
            f"index={self._platoon_index}, type={self.type_id})"
        )
