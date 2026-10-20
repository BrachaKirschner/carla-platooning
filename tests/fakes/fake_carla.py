"""An in-memory stand-in for the ``carla`` Python module.

Implements exactly the subset of the CARLA API this project consumes, with
enough fidelity to exercise the real code paths: synchronous ticking with a
fixed timestep, blueprint filtering, lane-following waypoint queries, actor
spawning with occupancy checks, batch destruction, and world-settings
restoration.

Why this is worth building rather than mocking ad hoc:

* The whole Phase 0 stack -- connection, world setup, spawning, teardown,
  determinism checks, telemetry -- is validated on any machine, with no
  simulator and no GPU, in under a second.
* Failure modes that are painful to reproduce against a real server (frame
  skips, timestep divergence, occupied spawn points) can be *injected* on
  demand, so the error-handling paths are actually tested rather than merely
  written.

The vehicle model is a first-order longitudinal integrator. It is not a
substitute for CARLA's physics and is never used for results -- only to make
the control-loop plumbing observable in tests.

The road is a straight lane along +x at y=0, which is representative of the
highway stretch the project targets.
"""

from __future__ import annotations

import itertools
import math
from typing import Any, Dict, List, Optional, Tuple

__version__ = "0.9.15-fake"

# --------------------------------------------------------------------------- #
# Geometry primitives
# --------------------------------------------------------------------------- #


class Vector3D:
    __slots__ = ("x", "y", "z")

    def __init__(self, x: float = 0.0, y: float = 0.0, z: float = 0.0) -> None:
        self.x, self.y, self.z = float(x), float(y), float(z)

    def __repr__(self) -> str:
        return f"Vector3D({self.x:.3f}, {self.y:.3f}, {self.z:.3f})"


class Location(Vector3D):
    def distance(self, other: "Location") -> float:
        return math.sqrt(
            (self.x - other.x) ** 2 + (self.y - other.y) ** 2 + (self.z - other.z) ** 2
        )


class Rotation:
    """Angles in degrees, matching CARLA's convention."""

    __slots__ = ("pitch", "yaw", "roll")

    def __init__(self, pitch: float = 0.0, yaw: float = 0.0, roll: float = 0.0) -> None:
        self.pitch, self.yaw, self.roll = float(pitch), float(yaw), float(roll)

    def get_forward_vector(self) -> Vector3D:
        yaw = math.radians(self.yaw)
        pitch = math.radians(self.pitch)
        return Vector3D(
            math.cos(pitch) * math.cos(yaw),
            math.cos(pitch) * math.sin(yaw),
            math.sin(pitch),
        )


class Transform:
    __slots__ = ("location", "rotation")

    def __init__(
        self, location: Optional[Location] = None, rotation: Optional[Rotation] = None
    ) -> None:
        self.location = location or Location()
        self.rotation = rotation or Rotation()

    def get_forward_vector(self) -> Vector3D:
        return self.rotation.get_forward_vector()


class BoundingBox:
    __slots__ = ("extent", "location")

    def __init__(self, extent: Vector3D) -> None:
        self.extent = extent
        self.location = Location()


class LaneType:
    Driving = "Driving"
    Any = "Any"


class RadarDetection:
    """Mirrors ``carla.RadarDetection``."""

    __slots__ = ("depth", "azimuth", "altitude", "velocity")

    def __init__(self, depth: float, azimuth: float, altitude: float, velocity: float) -> None:
        self.depth, self.azimuth = float(depth), float(azimuth)
        self.altitude, self.velocity = float(altitude), float(velocity)


class RadarMeasurement:
    """Mirrors ``carla.RadarMeasurement``: an iterable of detections."""

    def __init__(self, frame: int, timestamp: float, detections) -> None:
        self.frame = frame
        self.timestamp = timestamp
        self.transform = Transform()
        self._detections = list(detections)

    def __iter__(self):
        return iter(self._detections)

    def __len__(self) -> int:
        return len(self._detections)

    def get_detection_count(self) -> int:
        return len(self._detections)


class LidarMeasurement:
    """Mirrors ``carla.LidarMeasurement``: ``raw_data`` is a flat float32
    buffer of ``(x, y, z, intensity)`` quadruples, exactly as the real
    sensor's is documented. Building it this way, rather than exposing the
    points as a ready-made list, means :class:`platoon.sensors.lidar.LidarSensor`
    exercises the identical ``numpy.frombuffer`` parsing path here and against
    the real simulator."""

    def __init__(self, frame: int, timestamp: float, points) -> None:
        import array

        self.frame = frame
        self.timestamp = timestamp
        self.transform = Transform()
        buf = array.array("f")
        for point in points:
            buf.extend(point)
        self.raw_data = buf.tobytes()
        self._count = len(buf) // 4

    def __len__(self) -> int:
        return self._count


class IMUMeasurement:
    def __init__(self, frame, timestamp, accelerometer, gyroscope, compass):
        self.frame, self.timestamp = frame, timestamp
        self.accelerometer, self.gyroscope, self.compass = accelerometer, gyroscope, compass


class GnssMeasurement:
    def __init__(self, frame, timestamp, latitude, longitude, altitude):
        self.frame, self.timestamp = frame, timestamp
        self.latitude, self.longitude, self.altitude = latitude, longitude, altitude


class WeatherParameters:
    """Presets are plain sentinels; only identity and name matter here."""

    ClearNoon = "ClearNoon"
    CloudyNoon = "CloudyNoon"
    WetNoon = "WetNoon"
    ClearSunset = "ClearSunset"
    HardRainNoon = "HardRainNoon"
    MidRainyNoon = "MidRainyNoon"


class VehicleControl:
    __slots__ = ("throttle", "steer", "brake", "hand_brake", "reverse",
                 "manual_gear_shift", "gear")

    def __init__(
        self,
        throttle: float = 0.0,
        steer: float = 0.0,
        brake: float = 0.0,
        hand_brake: bool = False,
        reverse: bool = False,
        manual_gear_shift: bool = False,
        gear: int = 0,
    ) -> None:
        self.throttle = float(throttle)
        self.steer = float(steer)
        self.brake = float(brake)
        self.hand_brake = bool(hand_brake)
        self.reverse = bool(reverse)
        self.manual_gear_shift = bool(manual_gear_shift)
        self.gear = int(gear)


class WheelPhysicsControl:
    def __init__(self, tire_friction: float = 3.5, max_brake_torque: float = 1500.0) -> None:
        self.tire_friction = tire_friction
        self.max_brake_torque = max_brake_torque
        self.damping_rate = 0.25
        self.max_steer_angle = 70.0
        self.radius = 37.0


class VehiclePhysicsControl:
    def __init__(self, mass: float = 12000.0) -> None:
        self.mass = mass
        self.max_rpm = 2500.0
        self.moi = 1.0
        self.drag_coefficient = 0.3
        self.damping_rate_full_throttle = 0.15
        self.final_ratio = 4.0
        self.wheels = [WheelPhysicsControl() for _ in range(4)]


# --------------------------------------------------------------------------- #
# Blueprints
# --------------------------------------------------------------------------- #
class _Attribute:
    def __init__(self, value: str, recommended: Optional[List[str]] = None) -> None:
        self._value = value
        self.recommended_values = recommended or []

    def __str__(self) -> str:
        return self._value


class ActorBlueprint:
    def __init__(self, blueprint_id: str, extent_x: float = 3.0) -> None:
        self.id = blueprint_id
        self.extent_x = extent_x
        self._attributes: Dict[str, _Attribute] = {
            "role_name": _Attribute("autopilot"),
            "color": _Attribute("0,0,0", ["255,0,0", "0,0,255"]),
        }
        if blueprint_id.startswith("sensor."):
            # Attribute set mirrors the real sensor blueprints, so the factory's
            # has_attribute()/set_attribute() calls take the same paths.
            for name, value in (
                ("horizontal_fov", "30"), ("vertical_fov", "30"), ("range", "100"),
                ("points_per_second", "1500"), ("sensor_tick", "0.0"),
                ("noise_seed", "0"), ("channels", "32"),
                ("rotation_frequency", "10"), ("upper_fov", "10"),
                ("lower_fov", "-30"), ("dropoff_general_rate", "0.45"),
                ("noise_stddev", "0.0"), ("noise_alt_stddev", "0.0"),
                ("noise_lat_stddev", "0.0"), ("noise_lon_stddev", "0.0"),
                ("noise_accel_stddev_x", "0.0"), ("noise_accel_stddev_y", "0.0"),
                ("noise_accel_stddev_z", "0.0"), ("noise_gyro_stddev_x", "0.0"),
                ("noise_gyro_stddev_y", "0.0"), ("noise_gyro_stddev_z", "0.0"),
                ("noise_gyro_bias_x", "0.0"), ("noise_gyro_bias_y", "0.0"),
                ("noise_gyro_bias_z", "0.0"),
            ):
                self._attributes[name] = _Attribute(value)

    def has_attribute(self, name: str) -> bool:
        return name in self._attributes

    def get_attribute(self, name: str) -> _Attribute:
        return self._attributes[name]

    def set_attribute(self, name: str, value: str) -> None:
        self._attributes[name] = _Attribute(str(value))


class BlueprintLibrary:
    #: (id, half-length). Half-lengths approximate the real CARLA assets.
    _CATALOGUE: Tuple[Tuple[str, float], ...] = (
        ("vehicle.carlamotors.firetruck", 4.2),
        ("vehicle.carlamotors.carlacola", 3.1),
        ("vehicle.tesla.cybertruck", 3.1),
        ("vehicle.ford.ambulance", 3.4),
        ("vehicle.mercedes.sprinter", 2.9),
        ("vehicle.tesla.model3", 2.4),
        ("vehicle.audi.tt", 2.1),
        ("sensor.other.radar", 0.1),
        ("sensor.lidar.ray_cast", 0.1),
        ("sensor.other.gnss", 0.1),
        ("sensor.other.imu", 0.1),
        ("sensor.other.collision", 0.1),
    )

    def __init__(self, available: Optional[Tuple[str, ...]] = None) -> None:
        self._blueprints = [
            ActorBlueprint(bid, extent)
            for bid, extent in self._CATALOGUE
            if available is None or bid in available
        ]

    def filter(self, pattern: str) -> List[ActorBlueprint]:
        """Glob-style filter, matching CARLA's semantics."""
        import fnmatch

        return [bp for bp in self._blueprints if fnmatch.fnmatch(bp.id, pattern)]

    def find(self, blueprint_id: str) -> ActorBlueprint:
        for bp in self._blueprints:
            if bp.id == blueprint_id:
                return bp
        raise IndexError(f"blueprint not found: {blueprint_id}")


# --------------------------------------------------------------------------- #
# Map and waypoints
# --------------------------------------------------------------------------- #
#: Radius of the curved section of the test road, metres.
#:
#: A real highway sweeper is 400-800 m; 500 m at 22 m/s gives 0.044 rad/s of
#: yaw rate and about 1.0 m/s^2 of lateral acceleration, which is a firm but
#: entirely ordinary motorway bend. It is deliberately not gentle: the point is
#: that the lateral controller must actually work.
ROAD_RADIUS_M = 500.0

#: Arc length at which the road stops being straight and starts curving.
ROAD_STRAIGHT_M = 220.0


def road_pose(s: float) -> tuple:
    """Pose at arc length ``s`` along the reference lane: ``(x, y, yaw_deg)``.

    **The single most important change to this fake.** It previously modelled
    one perfectly straight infinite lane, so across the entire test suite the
    steering output, the road curvature and the cross-track error were
    identically zero. Every lateral defect the project hit on real CARLA -- a
    path hopping to a parallel lane, a search hint drifting out of a bounded
    buffer, a guard that latched steering off -- was invisible by construction,
    because a controller that never has to steer cannot steer wrongly.

    The road is now straight for ``ROAD_STRAIGHT_M`` and then curves at a
    constant radius. Parameterising by arc length keeps it exact and
    deterministic: ``next``/``previous`` move along ``s``, so a step of
    ``d`` metres advances exactly ``d`` metres of road however sharp the bend,
    and curvature is analytic rather than sampled.
    """
    if s <= ROAD_STRAIGHT_M:
        return s, 0.0, 0.0
    theta = (s - ROAD_STRAIGHT_M) / ROAD_RADIUS_M
    centre_y = ROAD_RADIUS_M
    x = ROAD_STRAIGHT_M + ROAD_RADIUS_M * math.sin(theta)
    y = centre_y - ROAD_RADIUS_M * math.cos(theta)
    return x, y, math.degrees(theta)


def road_arc_length(x: float, y: float, hint: Optional[float] = None) -> float:
    """Inverse of :func:`road_pose`: arc length nearest to ``(x, y)``.

    Used to project an arbitrary position onto the road, which is what
    ``Map.get_waypoint`` must do.

    The bend is a circle, so position is periodic in arc length with period
    ``2*pi*ROAD_RADIUS_M`` -- every lap returns to the same ``(x, y)``, and
    ``atan2`` only ever recovers an angle modulo ``2*pi``. Clamping a negative
    angle to zero (the previous behaviour) folded the entire far half of each
    lap onto ``ROAD_STRAIGHT_M``: a vehicle a few metres past halfway around
    was reported as having only just reached the bend, a discontinuity of
    hundreds of metres in a single tick. Measured in ``run_phase4.py``: a
    leader travelling the 200 s string-stability scenario passes that point at
    ~81 s, and the resulting cross-track error (up to 999.9 m, the display
    clamp) broke the lateral controller for the rest of the run.

    Unwrapping the angle into ``[0, 2*pi)`` fixes that discontinuity but not
    the underlying periodicity: a position exactly one full lap further on is
    geometrically identical and cannot be told apart without more
    information. ``hint`` -- the caller's own last known arc length -- breaks
    the tie by choosing whichever lap number lands closest to it, exactly the
    principle already used for the predecessor-trail search hint in
    ``control/path.py``. Callers that drive forward in small per-tick steps
    always have a hint close to the true value, so this is reliable in
    practice though not exact for an arbitrary jump.

    **Lap disambiguation only activates once a hint past one full lap proves
    it is needed.** ``VehicleFactory`` resolves many unrelated one-off
    locations while auto-selecting a spawn point (``get_spawn_points()``
    never exceeds ``ROAD_STRAIGHT_M`` plus under two-thirds of a lap), and
    ``Map._arc_hint`` is shared with whichever query ran last. Without this
    guard, the hint left behind by scanning the far end of that range folded
    the *next*, unrelated query for an earlier candidate onto the wrong lap --
    reproduced directly: resolving spawn point 2 (s=100) right after a scan
    that last touched s=1950 returned s=3241.6 (100 plus one full lap), which
    placed the leader more than a lap away from the followers walked back from
    the same nominal point. Every position below one lap is unambiguous on its
    own (``atan2`` already unwraps to a full ``[0, 2*pi)`` turn), so no hint is
    needed there at all; requiring the hint itself to already exceed one lap
    before trusting it preserves genuine multi-lap continuity (a leader that
    has actually driven around more than once) while leaving single-lap
    one-off queries immune to whatever an unrelated caller queried last.
    """
    if x <= ROAD_STRAIGHT_M and abs(y) < ROAD_RADIUS_M * 0.5:
        # Not clamped to zero: the reference lane extends behind the road's
        # nominal origin (down to -2000 m, per Waypoint.previous()), and a
        # platoon spawned at the very first spawn point needs that lane to
        # place its followers. Clamping here silently snapped every position
        # behind the origin back onto it, so `previous()` measured zero
        # progress on its very first step and `_measure_stretch` reported an
        # unusable 0.0 m of lane behind spawn point 0 -- even though 2000 m of
        # straight road was actually there.
        candidate = x
    else:
        dx = x - ROAD_STRAIGHT_M
        dy = y - ROAD_RADIUS_M
        theta = math.atan2(dx, -dy)
        if theta < 0.0:
            theta += 2.0 * math.pi
        candidate = ROAD_STRAIGHT_M + ROAD_RADIUS_M * theta
    period = 2.0 * math.pi * ROAD_RADIUS_M
    if hint is None or hint < period:
        return candidate
    laps = round((hint - candidate) / period)
    return candidate + laps * period


class Landmark:
    """An OpenDRIVE signal, as ``Waypoint.get_landmarks_of_type`` returns them.

    Only the fields the project reads are modelled: ``value`` carries the
    posted number and ``type`` its StVO code ("274" is a speed limit).
    """

    def __init__(self, value: float, type: str = "274", unit: str = "km/h") -> None:
        self.value = value
        self.type = type
        self.unit = unit


class Waypoint:
    """A pose on the test road: straight, then a constant-radius bend.

    See :func:`road_pose`. Lanes are offset laterally from the reference line,
    so parallel lanes exist and a path-following bug can select the wrong one --
    which is exactly what happened on Town04 and could not happen here before.
    """

    #: Lane width, metres. Lane -1 is the reference; -2 is to its right.
    LANE_WIDTH = 3.5

    def __init__(self, x: float, y: float = 0.0, road_id: int = 1,
                 lane_id: int = -1, s: Optional[float] = None) -> None:
        self.road_id = road_id
        self.lane_id = lane_id
        self.is_junction = False
        if s is None:
            s = road_arc_length(x, y)
        self.s = s
        centre_x, centre_y, yaw = road_pose(s)
        # Offset into this lane, perpendicular to the road heading.
        offset = (lane_id + 1) * self.LANE_WIDTH
        normal = math.radians(yaw + 90.0)
        self.transform = Transform(
            Location(centre_x + offset * math.cos(normal),
                     centre_y + offset * math.sin(normal), 0.0),
            Rotation(0.0, yaw, 0.0),
        )

    #: When true, ``previous()`` returns a waypoint at the SAME position,
    #: reproducing the CARLA 0.9.16 / Town04 behaviour that placed every
    #: follower on top of the leader. Class-level so a test can switch it on
    #: without threading a flag through the map.
    stall_previous = False

    #: Spawn points with an x below this are modelled as bending through a
    #: junction, reproducing a map whose early spawn points are unusable.
    bend_below_x = None

    #: Posted speed limit reported by ``get_landmarks_of_type``, km/h.
    #:
    #: ``None`` models a build or map that exposes no speed-limit landmarks at
    #: all, which is the case the factory must rank neutrally rather than
    #: treat as a failure. Otherwise waypoints with an x below
    #: ``slow_limit_below_x`` report ``slow_limit_kmh`` and the rest report
    #: ``fast_limit_kmh``, reproducing Town04, where the auto-selected spawn
    #: point sat on a 30 km/h section while 90 km/h carriageway existed
    #: elsewhere on the same map.
    speed_limits_available = False
    slow_limit_below_x = None
    slow_limit_kmh = 30.0
    fast_limit_kmh = 90.0

    def get_landmarks_of_type(
        self, distance: float, type_id: str, stop_at_junction: bool = False
    ) -> List["Landmark"]:
        """Speed-limit signs within ``distance`` ahead, as CARLA reports them."""
        if not Waypoint.speed_limits_available:
            # Not every build exposes landmarks; the real API raises or
            # returns nothing, and the factory must cope with both.
            return []
        if type_id != "274":
            return []
        limit = Waypoint.fast_limit_kmh
        if (
            Waypoint.slow_limit_below_x is not None
            and self.transform.location.x < Waypoint.slow_limit_below_x
        ):
            limit = Waypoint.slow_limit_kmh
        return [Landmark(value=limit, type=type_id)]

    def previous(self, distance: float) -> List["Waypoint"]:
        """Waypoints ``distance`` metres behind, i.e. towards -x."""
        if (
            Waypoint.bend_below_x is not None
            and self.transform.location.x < Waypoint.bend_below_x
        ):
            angle = math.radians(self.transform.rotation.yaw)
            nxt = Waypoint(
                self.transform.location.x - distance * math.cos(angle),
                self.transform.location.y - distance * math.sin(angle),
                self.road_id, self.lane_id,
            )
            nxt.transform.rotation.yaw = self.transform.rotation.yaw + 10.0
            nxt.is_junction = True
            return [nxt]
        if Waypoint.stall_previous:
            return [Waypoint(0.0, 0.0, self.road_id, self.lane_id, s=self.s)]
        new_x = self.transform.location.x - distance
        # The lane is finite; beyond its start no waypoint exists, which
        # exercises the factory's "lane too short" error path.
        if new_x < -2000.0:
            return []
        return [Waypoint(new_x, self.transform.location.y, self.road_id, self.lane_id)]

    def next(self, distance: float) -> List["Waypoint"]:
        """Successors ``distance`` metres ahead, along the road's arc length.

        Returns the continuation in this lane first, then the ADJACENT lane.
        Offering a parallel lane is deliberate: on a divided highway the
        adjacent carriageway has identical heading, and a path builder that
        selects on heading alone will happily hop into it. That defect reached
        real CARLA precisely because this fake only ever returned one option.
        """
        s = self.s + distance
        same = Waypoint(0.0, 0.0, self.road_id, self.lane_id, s=s)
        parallel = Waypoint(0.0, 0.0, self.road_id, self.lane_id - 1, s=s)
        return [same, parallel]


class Map:
    def __init__(self, name: str = "Town04") -> None:
        self.name = f"Carla/Maps/{name}"
        #: Last resolved arc length, disambiguating which lap of the closed
        #: loop a query lands on. There is one leader per run querying the
        #: map each tick, so a single hint on the map is sufficient; see
        #: :func:`road_arc_length`.
        self._arc_hint: Optional[float] = None

    def get_spawn_points(self) -> List[Transform]:
        """Spawn points spaced along the road, all on the reference lane."""
        return [
            Transform(
                Location(*road_pose(50.0 * i)[:2], 0.0),
                Rotation(0.0, road_pose(50.0 * i)[2], 0.0),
            )
            for i in range(40)
        ]


    def get_waypoint(
        self,
        location: Location,
        project_to_road: bool = True,
        lane_type: str = LaneType.Driving,
    ) -> Waypoint:
        # Project onto the ROAD, which is straight then curved.
        #
        # This previously returned `Waypoint(location.x, 0.0)`, discarding the
        # y coordinate entirely and treating x as arc length. That is only
        # correct on a straight lane along +x, and it silently mis-projected
        # every position on the curve: a point at arc length 500 m came back as
        # 464 m, so the leader's lookahead target was computed from the wrong
        # place on the road and could end up behind the vehicle.
        if project_to_road:
            arc = road_arc_length(float(location.x), float(location.y), hint=self._arc_hint)
            self._arc_hint = arc
            return Waypoint(0.0, 0.0, 1, -1, s=max(0.0, arc))
        return Waypoint(location.x, location.y)


# --------------------------------------------------------------------------- #
# Actors
# --------------------------------------------------------------------------- #
#: Whether to model CARLA's snapshot delay (see ``Actor.get_transform``).
#: Exposed so a test can disable it deliberately; it is on by default because
#: the real simulator behaves this way.
_MODEL_SNAPSHOT_DELAY = True


def set_snapshot_delay(enabled: bool) -> None:
    """Enable or disable modelling of CARLA's post-spawn snapshot delay."""
    global _MODEL_SNAPSHOT_DELAY
    _MODEL_SNAPSHOT_DELAY = enabled


class Actor:
    def __init__(self, blueprint: ActorBlueprint, transform: Transform, world: "World") -> None:
        # IDs are issued per WORLD, not per process. A process-global counter
        # meant two identical runs in one process produced different actor IDs,
        # and anything seeded from an ID diverged with them -- silently breaking
        # the determinism guarantee in precisely the batch-sweep case that needs
        # it most.
        self.id = world._next_actor_id()
        self.type_id = blueprint.id
        self.is_alive = True
        self.attributes = {"role_name": str(blueprint.get_attribute("role_name"))}
        self.bounding_box = BoundingBox(Vector3D(blueprint.extent_x, 1.2, 1.5))

        self._world = world
        self._transform = transform
        # CARLA publishes actor state through the world SNAPSHOT, which only
        # advances on tick(). In synchronous mode a freshly spawned actor
        # therefore reports the origin until the world has ticked at least
        # once. Modelling that is what makes this fake able to catch the
        # class of bug where production code measures geometry before
        # ticking -- which it previously could not, because it published the
        # spawn transform immediately.
        self._published = world.tick_count if world is not None else 0
        self._autopilot = False
        #: When autopilot is on, a caller that also applies its own control is
        #: taking the pedals back and using the TM for steering only. Modelling
        #: this is necessary: otherwise the fake ignores the caller's throttle
        #: whenever autopilot is enabled and the split cannot be tested offline.
        self._autopilot_owns_pedals = True
        self._desired_speed_ms: Optional[float] = None
        self._velocity = Vector3D()
        self._acceleration = Vector3D()
        self._angular_velocity = Vector3D()
        self._control = VehicleControl()
        self._physics = VehiclePhysicsControl()
        self._physics_enabled = True
        self._autopilot = False
        #: Continuity hint for the autopilot lane-following surrogate's own
        #: arc-length projection; see :func:`road_arc_length`.
        self._arc_hint: Optional[float] = None

    # -- state queries ------------------------------------------------------ #
    def get_transform(self) -> Transform:
        if (
            _MODEL_SNAPSHOT_DELAY
            and self._world is not None
            and self._world.tick_count <= self._published
        ):
            # Not yet published: CARLA returns the origin for an actor that has
            # not appeared in a world snapshot.
            return Transform()
        return self._transform

    def set_transform(self, transform: Transform) -> None:
        self._transform = transform

    def get_location(self) -> Location:
        return self._transform.location

    def get_velocity(self) -> Vector3D:
        return self._velocity

    def get_acceleration(self) -> Vector3D:
        return self._acceleration

    def get_angular_velocity(self) -> Vector3D:
        return self._angular_velocity

    # -- actuation ---------------------------------------------------------- #
    def apply_control(self, control: VehicleControl) -> None:
        if self._autopilot:
            # The caller is driving the pedals itself.
            self._autopilot_owns_pedals = False
        self._control = control

    def get_control(self) -> VehicleControl:
        return self._control

    def set_target_velocity(self, velocity: Vector3D) -> None:
        self._velocity = velocity

    def set_autopilot(self, enabled: bool, port: int = 8000) -> None:
        """Delegate control to the Traffic Manager.

        Modelled rather than ignored: with `set_autopilot` as a no-op, a leader
        under autopilot never moved and no offline test could exercise the code
        path at all. The fake holds the commanded speed and drives along its
        lane, which is what the real Traffic Manager does on a straight road.
        """
        self._autopilot = enabled
        if enabled and self._desired_speed_ms is None:
            velocity = self.get_velocity()
            self._desired_speed_ms = math.hypot(velocity.x, velocity.y)

    @property
    def autopilot(self) -> bool:
        return bool(getattr(self, "_autopilot", False))

    def get_speed_limit(self) -> float:
        """Road speed limit in km/h. Town04 is not uniformly 90."""
        return getattr(self, "_speed_limit", 60.0)

    def set_desired_speed_ms(self, speed: float) -> None:
        self._desired_speed_ms = max(0.0, float(speed))

    @property
    def desired_speed_ms(self) -> Optional[float]:
        return self._desired_speed_ms

    def set_simulate_physics(self, enabled: bool) -> None:
        self._physics_enabled = enabled

    def get_physics_control(self) -> VehiclePhysicsControl:
        return self._physics

    def apply_physics_control(self, physics: VehiclePhysicsControl) -> None:
        self._physics = physics

    def destroy(self) -> bool:
        if not self.is_alive:
            return False
        self.is_alive = False
        self._world._remove_actor(self)
        return True

    # -- integration -------------------------------------------------------- #
    #: Longitudinal coefficients. Deliberately DIFFERENT from the mapper's
    #: schema defaults so the feedforward model starts mismatched: the residual
    #: inner loop and the calibration script then have a real error to remove,
    #: and a test asserting "calibration improves tracking" is meaningful
    #: rather than tautological.
    A_MAX_0 = 2.8
    SPECIFIC_POWER = 24.0
    ROLL_C0 = 0.20
    DRAG_C2 = 0.0008
    BRAKE_AUTHORITY = 7.0
    WHEELBASE = 4.0
    MAX_STEER_RAD = 0.6

    def _accel_for(self, throttle: float, brake: float, speed: float) -> float:
        """Speed-dependent longitudinal response.

        Torque limited at low speed, power limited above it, minus rolling and
        aerodynamic resistance -- the same structure a real drivetrain has, and
        the reason a constant throttle-to-acceleration gain cannot work.
        """
        tractive = min(self.A_MAX_0, self.SPECIFIC_POWER / max(abs(speed), 0.5))
        coast = -(self.ROLL_C0 + self.DRAG_C2 * speed * speed)
        if brake > 0.0:
            return coast - brake * self.BRAKE_AUTHORITY
        return coast + throttle * tractive

    def _step(self, dt: float) -> None:
        """Kinematic bicycle model with a nonlinear longitudinal response.

        Not a substitute for CARLA's physics and never used for results -- it
        exists so the control loop produces observable, physically plausible
        motion in offline tests. Steering must actually curve the vehicle, or
        the Pure Pursuit integration test would assert nothing.
        """
        if not self._physics_enabled:
            return

        heading = math.radians(self._transform.rotation.yaw)
        speed = math.hypot(self._velocity.x, self._velocity.y)

        if self._autopilot and self._autopilot_owns_pedals:
            # Traffic-Manager surrogate: converge on the commanded speed and
            # hold the lane. The fake's lane is straight, so holding the lane is
            # holding the heading. This is a stand-in for CARLA's own
            # controller, and no result is derived from it -- it exists so the
            # autopilot code path is exercised offline instead of silently
            # producing a stationary leader.
            target = self._desired_speed_ms
            if target is None:
                target = speed
            accel = max(-4.0, min(2.0, 1.2 * (target - speed)))
            new_speed = max(0.0, speed + accel * dt)

            # Follow the ROAD. CARLA's Traffic Manager does lane-keeping; a
            # surrogate that holds its heading would drive straight through
            # every bend and reintroduce the straight-lane assumption this
            # fake was rebuilt to remove.
            here = self._transform.location
            arc = road_arc_length(here.x, here.y, hint=self._arc_hint)
            self._arc_hint = arc
            ahead_x, ahead_y, road_yaw = road_pose(arc + max(2.0, new_speed * 0.5))
            heading = math.atan2(ahead_y - here.y, ahead_x - here.x)
            self._transform.rotation.yaw = math.degrees(heading)

            self._velocity = Vector3D(
                new_speed * math.cos(heading), new_speed * math.sin(heading), 0.0
            )
            self._accel = Vector3D(
                (new_speed - speed) / dt * math.cos(heading),
                (new_speed - speed) / dt * math.sin(heading), 0.0,
            )
            self._transform.location.x += new_speed * math.cos(heading) * dt
            self._transform.location.y += new_speed * math.sin(heading) * dt
            self._angular_velocity = Vector3D(0.0, 0.0, 0.0)
            return

        # --- lateral dynamics: kinematic bicycle model ----------------------
        #
        # The fake previously STORED the steer command and never applied it, so
        # every vehicle travelled in a perfectly straight line whatever the
        # controller asked for. Pure Pursuit could not be wrong because its
        # output had no effect. This is why a lateral defect that stopped the
        # platoon dead on Town04 passed 328 offline tests.
        #
        # delta = steer * max_steer_rad; yaw_rate = v * tan(delta) / wheelbase.
        max_steer = 0.7
        wheelbase = 4.0
        delta = max(-1.0, min(1.0, self._control.steer)) * max_steer
        yaw_rate = (speed / wheelbase) * math.tan(delta) if speed > 0.05 else 0.0
        heading += yaw_rate * dt
        self._transform.rotation.yaw = math.degrees(heading)
        self._angular_velocity = Vector3D(0.0, 0.0, math.degrees(yaw_rate))

        accel = self._accel_for(self._control.throttle, self._control.brake, speed)
        new_speed = max(0.0, speed + accel * dt)
        realised_accel = (new_speed - speed) / dt

        # Bicycle-model yaw rate about the rear axle.
        steer_angle = self._control.steer * self.MAX_STEER_RAD
        yaw_rate = (new_speed / self.WHEELBASE) * math.tan(steer_angle)
        new_heading = heading + yaw_rate * dt

        self._acceleration = Vector3D(
            realised_accel * math.cos(new_heading),
            realised_accel * math.sin(new_heading),
            0.0,
        )
        self._velocity = Vector3D(
            new_speed * math.cos(new_heading), new_speed * math.sin(new_heading), 0.0
        )
        self._angular_velocity = Vector3D(0.0, 0.0, math.degrees(yaw_rate))
        self._transform = Transform(
            Location(
                self._transform.location.x + self._velocity.x * dt,
                self._transform.location.y + self._velocity.y * dt,
                self._transform.location.z,
            ),
            Rotation(0.0, math.degrees(new_heading), 0.0),
        )


class SensorActor(Actor):
    """A sensor attached to a parent vehicle.

    Synthesises measurements each world tick and delivers them through the
    registered ``listen`` callback, exactly as CARLA does, so the queue-based
    ``SensorBase`` wrapper is exercised on its real code path.
    """

    def __init__(self, blueprint, transform, world, parent):
        super().__init__(blueprint, transform, world)
        self.parent = parent
        self.is_listening = False
        self._callback = None
        self._relative = transform
        # Attributes carried from the blueprint, so the factory's configuration
        # is genuinely applied rather than ignored.
        self._attrs = {k: str(v) for k, v in blueprint._attributes.items()}

    def listen(self, callback) -> None:
        self._callback = callback
        self.is_listening = True

    def stop(self) -> None:
        self.is_listening = False

    def _attr(self, name: str, default: float) -> float:
        try:
            return float(self._attrs[name])
        except (KeyError, ValueError):
            return default

    def get_transform(self) -> Transform:
        """World pose of the sensor, from the parent's pose plus the mount."""
        parent_tf = self.parent.get_transform()
        yaw = math.radians(parent_tf.rotation.yaw)
        dx, dy = self._relative.location.x, self._relative.location.y
        return Transform(
            Location(
                parent_tf.location.x + dx * math.cos(yaw) - dy * math.sin(yaw),
                parent_tf.location.y + dx * math.sin(yaw) + dy * math.cos(yaw),
                parent_tf.location.z + self._relative.location.z,
            ),
            parent_tf.rotation,
        )

    def _emit(self, frame: int, elapsed: float) -> None:
        if not self.is_listening or self._callback is None:
            return
        data = self._measure(frame, elapsed)
        if data is not None:
            self._callback(data)

    def _measure(self, frame: int, elapsed: float):  # pragma: no cover - base
        return None

    def _step(self, dt: float) -> None:
        """Sensors are carried by their parent; they have no dynamics."""
        return


class FakeRadar(SensorActor):
    """Ray-casting radar producing vehicle returns AND realistic clutter.

    Clutter is the point. A radar model that returns only the predecessor makes
    the association module untestable -- it would pass trivially while the real
    failure (locking onto a guard rail on a curve) goes undetected. This model
    therefore emits:

      * multiple returns per vehicle, spread across its rear face, so the
        clustering stage has something to cluster;
      * continuous guard-rail returns down both lane edges, which are the
        dominant static clutter on a highway and the exact objects a naive
        "nearest return" heuristic locks onto through a bend;
      * periodic overhead gantry returns, which a purely lateral gate admits.

    Static returns are given the radial velocity a stationary object has
    relative to a moving sensor, so the associator's ground-speed clutter
    rejection is exercised on physically correct data.
    """

    #: Longitudinal spacing of guard-rail posts, metres.
    RAIL_SPACING = 4.0
    #: Lateral distance of the rails from the lane centre, metres.
    RAIL_OFFSET = 5.5
    #: Longitudinal spacing of overhead gantries, metres.
    GANTRY_SPACING = 60.0
    #: Returns generated across a vehicle's rear face.
    RETURNS_PER_VEHICLE = 5

    #: Sign of the radial-velocity field. CARLA's convention has differed
    #: between releases, so the fake makes it switchable and the sensor
    #: wrapper must MEASURE it rather than assume. Default -1 means "closing
    #: gives a negative value", the opposite of the naive guess.
    velocity_sign = -1.0

    #: Measurement noise. A NOISELESS radar makes the whole estimation stack
    #: untestable: the Kalman filter, the dropout handling and the RMS-error
    #: criterion would all pass trivially while contributing nothing. These
    #: magnitudes are representative of an automotive FMCW radar -- range is
    #: measured precisely, radial velocity even more so via Doppler, and
    #: azimuth is the weak axis, which is exactly why lateral gating is the
    #: fragile stage rather than ranging.
    range_noise_std = 0.08          # m
    velocity_noise_std = 0.04       # m/s
    azimuth_noise_std = 0.006       # rad, ~0.35 deg
    #: Probability that a genuine return is missed on a given frame.
    dropout_probability = 0.02

    #: Seeded per sensor so runs stay bit-reproducible: noise that changes
    #: between runs would destroy the determinism guarantee Phase 0 enforces.
    def _rng(self):
        if not hasattr(self, "_rng_state"):
            import hashlib
            import random

            # Seeded from the PARENT'S ROLE, not the actor id: role names are
            # assigned deterministically per platoon slot ("platoon_follower_1"),
            # so the same vehicle gets the same noise stream in every run.
            # Hashing with blake2b rather than hash() because the latter is
            # salted per process and would reintroduce the very problem this
            # avoids.
            # Role AND the blueprint's noise_seed. Role alone made every
            # repetition of an experiment draw the same noise, so repetitions
            # measured nothing -- caught by a Phase 6 ablation reporting a
            # +/-0.000 confidence interval. Role alone is still needed so the
            # seed does not depend on actor ids, which are not stable.
            role = self.parent.attributes.get("role_name", "unknown")
            seed = self._attrs.get("noise_seed", "0")
            digest = hashlib.blake2b(
                f"radar:{role}:{seed}".encode("utf-8"), digest_size=8
            ).digest()
            self._rng_state = random.Random(int.from_bytes(digest, "big"))
        return self._rng_state

    def _measure(self, frame: int, elapsed: float):
        world = self._world
        tf = self.get_transform()
        yaw = math.radians(tf.rotation.yaw)
        fov_h = math.radians(self._attr("horizontal_fov", 15.0)) / 2.0
        fov_v = math.radians(self._attr("vertical_fov", 5.0)) / 2.0
        max_range = self._attr("range", 120.0)

        ego_v = self.parent.get_velocity()
        ego_speed_vec = (ego_v.x, ego_v.y)

        detections = []

        def add(px: float, py: float, pz: float, vx: float, vy: float) -> None:
            dx, dy = px - tf.location.x, py - tf.location.y
            forward = dx * math.cos(yaw) + dy * math.sin(yaw)
            right = -dx * math.sin(yaw) + dy * math.cos(yaw)
            if forward <= 0.5:
                return
            depth = math.hypot(forward, right)
            if depth > max_range:
                return
            azimuth = math.atan2(right, forward)
            if abs(azimuth) > fov_h:
                return
            dz = pz - tf.location.z
            altitude = math.atan2(dz, depth)
            if abs(altitude) > fov_v:
                return
            # Radial component of the relative velocity, along the line of sight.
            rvx, rvy = vx - ego_speed_vec[0], vy - ego_speed_vec[1]
            ux, uy = dx / max(depth, 1e-6), dy / max(depth, 1e-6)
            radial = rvx * ux + rvy * uy

            rng = self._rng()
            if rng.random() < self.dropout_probability:
                return
            depth += rng.gauss(0.0, self.range_noise_std)
            azimuth += rng.gauss(0.0, self.azimuth_noise_std)
            radial += rng.gauss(0.0, self.velocity_noise_std)

            detections.append(
                RadarDetection(depth, azimuth, altitude,
                               self.velocity_sign * radial)
            )

        # --- vehicle returns ------------------------------------------------
        for actor in world.get_actors():
            if actor is self.parent or not actor.type_id.startswith("vehicle."):
                continue
            atf = actor.get_transform()
            av = actor.get_velocity()
            ayaw = math.radians(atf.rotation.yaw)
            half_w = actor.bounding_box.extent.y
            rear = actor.bounding_box.extent.x
            for i in range(self.RETURNS_PER_VEHICLE):
                frac = -1.0 + 2.0 * i / (self.RETURNS_PER_VEHICLE - 1)
                # Points across the rear face of the vehicle.
                ox = -rear * math.cos(ayaw) - frac * half_w * math.sin(ayaw)
                oy = -rear * math.sin(ayaw) + frac * half_w * math.cos(ayaw)
                add(atf.location.x + ox, atf.location.y + oy,
                    atf.location.z + 1.0, av.x, av.y)

        # --- static clutter -------------------------------------------------
        start = math.floor(tf.location.x / self.RAIL_SPACING) * self.RAIL_SPACING
        for i in range(int(max_range / self.RAIL_SPACING) + 2):
            x = start + i * self.RAIL_SPACING
            for side in (-1.0, 1.0):
                add(x, side * self.RAIL_OFFSET, tf.location.z, 0.0, 0.0)

        start = math.floor(tf.location.x / self.GANTRY_SPACING) * self.GANTRY_SPACING
        for i in range(int(max_range / self.GANTRY_SPACING) + 2):
            add(start + i * self.GANTRY_SPACING, 0.0, tf.location.z + 0.15, 0.0, 0.0)

        return RadarMeasurement(frame, elapsed, detections)


class FakeLidar(SensorActor):
    """Ray-casting lidar producing vehicle rear-face points AND ground/rail clutter.

    Mirrors :class:`FakeRadar`'s design intent for a different sensor: a
    model returning only the predecessor's rear face would make the
    height-band clutter gate untestable, since there would be nothing at the
    wrong height to reject. This model therefore emits:

      * a dense grid across each vehicle's rear face and sides, so the
        clustering stage has a real cluster to find, not a single point;
      * a road-surface plane, the clutter lidar sees in enormous volume and
        radar's ground-speed rejection has no counterpart for -- height
        gating exists specifically to reject this;
      * guard-rail posts with real vertical extent, some of which sits above
        the height gate, so lateral gating is still exercised as the actual
        defence against them, exactly as it is for radar.

    Points carry no velocity, matching the real sensor and forcing
    :class:`~platoon.estimation.association.LidarTargetAssociator` to be
    exercised on its own terms rather than on borrowed radar data.
    """

    RAIL_SPACING = 4.0
    RAIL_OFFSET = 5.5
    RAIL_HEIGHT = 0.6
    GROUND_SPACING = 2.5
    #: Grid of returns across a vehicle's rear face: rows (height) x columns.
    RETURN_ROWS = 4
    RETURN_COLS = 3

    #: Lidar ranges more precisely than an automotive radar; a smaller figure
    #: than FakeRadar's is deliberate, not copied.
    range_noise_std = 0.03      # m
    dropout_probability = 0.0

    def _rng(self):
        if not hasattr(self, "_rng_state"):
            import hashlib
            import random

            # Same seeding rationale as FakeRadar: role + blueprint noise_seed,
            # hashed with blake2b rather than Python's salted hash(), so noise
            # is reproducible across runs but distinct per vehicle and per
            # repetition.
            role = self.parent.attributes.get("role_name", "unknown")
            seed = self._attrs.get("noise_seed", "0")
            digest = hashlib.blake2b(
                f"lidar:{role}:{seed}".encode("utf-8"), digest_size=8
            ).digest()
            self._rng_state = random.Random(int.from_bytes(digest, "big"))
        return self._rng_state

    def _measure(self, frame: int, elapsed: float):
        world = self._world
        tf = self.get_transform()
        yaw = math.radians(tf.rotation.yaw)
        max_range = self._attr("range", 100.0)
        fov_upper = math.radians(self._attr("upper_fov", 10.0))
        fov_lower = math.radians(self._attr("lower_fov", -25.0))
        rng = self._rng()

        points: List[Tuple[float, float, float, float]] = []

        def add(px: float, py: float, pz: float) -> None:
            dx, dy = px - tf.location.x, py - tf.location.y
            forward = dx * math.cos(yaw) + dy * math.sin(yaw)
            right = -dx * math.sin(yaw) + dy * math.cos(yaw)
            depth = math.hypot(forward, right)
            if depth < 0.3 or depth > max_range:
                return
            dz = pz - tf.location.z
            vertical_angle = math.atan2(dz, max(depth, 1e-6))
            if not (fov_lower <= vertical_angle <= fov_upper):
                return
            if rng.random() < self.dropout_probability:
                return
            forward += rng.gauss(0.0, self.range_noise_std)
            right += rng.gauss(0.0, self.range_noise_std)
            points.append((forward, right, dz, 1.0))

        # --- vehicle returns: a grid across the rear face and sides --------
        for actor in world.get_actors():
            if actor is self.parent or not actor.type_id.startswith("vehicle."):
                continue
            atf = actor.get_transform()
            ayaw = math.radians(atf.rotation.yaw)
            half_w = actor.bounding_box.extent.y
            rear = actor.bounding_box.extent.x
            half_h = getattr(actor.bounding_box.extent, "z", 0.9)
            for row in range(self.RETURN_ROWS):
                height_frac = row / max(self.RETURN_ROWS - 1, 1)
                pz = atf.location.z - half_h + 2.0 * half_h * height_frac
                for col in range(self.RETURN_COLS):
                    frac = -1.0 + 2.0 * col / max(self.RETURN_COLS - 1, 1)
                    ox = -rear * math.cos(ayaw) - frac * half_w * math.sin(ayaw)
                    oy = -rear * math.sin(ayaw) + frac * half_w * math.cos(ayaw)
                    add(atf.location.x + ox, atf.location.y + oy, pz)

        # --- road surface, the dominant static clutter ----------------------
        # The vehicle origin is assumed to sit at road level, which is this
        # fake's own convention for ground-vehicle actors throughout.
        ground_z = self.parent.get_transform().location.z
        start = math.floor((tf.location.x - max_range) / self.GROUND_SPACING) * self.GROUND_SPACING
        n = int(2 * max_range / self.GROUND_SPACING) + 2
        for i in range(n):
            gx = start + i * self.GROUND_SPACING
            for side in (-1.0, 0.0, 1.0):
                add(gx, side * self.RAIL_OFFSET * 0.5, ground_z)

        # --- guard rails, with real vertical extent --------------------------
        start = math.floor((tf.location.x - max_range) / self.RAIL_SPACING) * self.RAIL_SPACING
        n = int(2 * max_range / self.RAIL_SPACING) + 2
        for i in range(n):
            rx = start + i * self.RAIL_SPACING
            for side in (-1.0, 1.0):
                add(rx, side * self.RAIL_OFFSET, ground_z)
                add(rx, side * self.RAIL_OFFSET, ground_z + self.RAIL_HEIGHT)

        return LidarMeasurement(frame, elapsed, points)


class FakeImu(SensorActor):
    def _measure(self, frame: int, elapsed: float):
        a = self.parent.get_acceleration()
        w = self.parent.get_angular_velocity()
        yaw = math.radians(self.parent.get_transform().rotation.yaw)
        return IMUMeasurement(
            frame, elapsed,
            Vector3D(a.x, a.y, a.z),
            Vector3D(math.radians(w.x), math.radians(w.y), math.radians(w.z)),
            yaw,
        )


class FakeGnss(SensorActor):
    #: Degrees of latitude per metre, near enough for a local tangent plane.
    DEG_PER_M = 1.0 / 111320.0

    def _measure(self, frame: int, elapsed: float):
        loc = self.parent.get_transform().location
        return GnssMeasurement(
            frame, elapsed,
            latitude=loc.y * self.DEG_PER_M,
            longitude=loc.x * self.DEG_PER_M,
            altitude=loc.z,
        )


_SENSOR_CLASSES = {
    "sensor.other.radar": FakeRadar,
    "sensor.lidar.ray_cast": FakeLidar,
    "sensor.other.imu": FakeImu,
    "sensor.other.gnss": FakeGnss,
}


# --------------------------------------------------------------------------- #
# World
# --------------------------------------------------------------------------- #
class WorldSettings:
    def __init__(self) -> None:
        self.synchronous_mode = False
        self.fixed_delta_seconds: Optional[float] = None
        self.no_rendering_mode = False
        self.substepping = True
        self.max_substep_delta_time = 0.01
        self.max_substeps = 10
        self.deterministic_ragdolls = False

    def copy(self) -> "WorldSettings":
        clone = WorldSettings()
        clone.__dict__.update(self.__dict__)
        return clone


class Timestamp:
    __slots__ = ("frame", "elapsed_seconds", "delta_seconds", "platform_timestamp")

    def __init__(
        self, frame: int, elapsed: float, delta: float, platform: float = 0.0
    ) -> None:
        self.frame = frame
        self.elapsed_seconds = elapsed
        self.delta_seconds = delta
        self.platform_timestamp = platform


class WorldSnapshot:
    def __init__(self, timestamp: Timestamp) -> None:
        self.timestamp = timestamp
        self.frame = timestamp.frame


class World:
    """A tickable world with a straight highway lane."""

    def __init__(self, map_name: str = "Town04", available_blueprints=None) -> None:
        self._settings = WorldSettings()
        self._map = Map(map_name)
        self._blueprints = BlueprintLibrary(available_blueprints)
        self._actors: List[Actor] = []
        self._frame = 1000
        self._elapsed = 0.0
        self._weather = WeatherParameters.ClearNoon
        self._id_counter = itertools.count(100)
        # Set before any Actor is constructed: actors read it to record the
        # tick at which they were spawned.
        self.tick_count = 0
        self._spectator = Actor(ActorBlueprint("spectator", 0.1), Transform(), self)  # noqa: E501

        #: Fault injection, for testing the determinism guards.
        self.inject_frame_skip_at: Optional[int] = None
        self.inject_timestep_error_at: Optional[int] = None
        self.occupied_positions: List[Tuple[float, float]] = []

    def _next_actor_id(self) -> int:
        return next(self._id_counter)

    # -- settings ----------------------------------------------------------- #
    def get_settings(self) -> WorldSettings:
        return self._settings.copy()

    def apply_settings(self, settings: WorldSettings) -> int:
        self._settings = settings.copy()
        return self._frame

    def set_weather(self, weather: Any) -> None:
        self._weather = weather

    def get_weather(self) -> Any:
        return self._weather

    # -- queries ------------------------------------------------------------ #
    def get_map(self) -> Map:
        return self._map

    def get_blueprint_library(self) -> BlueprintLibrary:
        return self._blueprints

    def get_spectator(self) -> Actor:
        return self._spectator

    def get_actors(self) -> List[Actor]:
        return list(self._actors)

    def get_snapshot(self) -> WorldSnapshot:
        delta = self._settings.fixed_delta_seconds or 0.0
        if self.inject_timestep_error_at == self.tick_count:
            delta *= 1.5
        return WorldSnapshot(Timestamp(self._frame, self._elapsed, delta))

    # -- spawning ----------------------------------------------------------- #
    def try_spawn_actor(
        self, blueprint: ActorBlueprint, transform: Transform, attach_to: Any = None
    ) -> Optional[Actor]:
        if attach_to is None:
            for ox, oy in self.occupied_positions:
                if math.hypot(transform.location.x - ox, transform.location.y - oy) < 3.0:
                    return None
        sensor_class = _SENSOR_CLASSES.get(blueprint.id)
        if sensor_class is not None:
            if attach_to is None:
                return None
            actor = sensor_class(blueprint, transform, self, attach_to)
        elif blueprint.id.startswith("sensor."):
            actor = SensorActor(blueprint, transform, self, attach_to)
        else:
            actor = Actor(blueprint, transform, self)
        self._actors.append(actor)
        return actor

    def spawn_actor(
        self, blueprint: ActorBlueprint, transform: Transform, attach_to: Any = None
    ) -> Actor:
        actor = self.try_spawn_actor(blueprint, transform, attach_to)
        if actor is None:
            raise RuntimeError("spawn failed: collision at spawn position")
        return actor

    def _remove_actor(self, actor: Actor) -> None:
        if actor in self._actors:
            self._actors.remove(actor)

    # -- ticking ------------------------------------------------------------ #
    def wait_for_tick(self, timeout: float = 10.0) -> "WorldSnapshot":
        """Advance one frame in ASYNCHRONOUS mode.

        Real CARLA ticks continuously on the server; the client blocks until
        the next frame is published. This fake has no background thread, so
        it advances one frame directly. The only production caller is
        ``CarlaConnection._clean_leaked_actors``, which needs exactly this: a
        frame boundary for a queued ``apply_batch_sync`` destruction to take
        effect before the cleaned world is handed back. No prior test exercised
        this path -- it has no offline coverage otherwise, since every other
        caller ticks in synchronous mode.
        """
        if self._settings.synchronous_mode:
            raise RuntimeError("wait_for_tick() is for asynchronous mode; use tick()")
        self._frame += 1
        self._elapsed += self._settings.fixed_delta_seconds or 0.05
        return self.get_snapshot()

    def tick(self, timeout: float = 10.0) -> int:
        if not self._settings.synchronous_mode:
            raise RuntimeError("tick() requires synchronous mode")
        dt = self._settings.fixed_delta_seconds or 0.05
        for actor in list(self._actors):
            actor._step(dt)
        self.tick_count += 1
        step = 2 if self.inject_frame_skip_at == self.tick_count else 1
        self._frame += step
        self._elapsed += dt
        # Sensors are emitted AFTER physics has advanced, so a measurement
        # always describes the world state of the frame it is stamped with --
        # the same ordering CARLA guarantees in synchronous mode.
        for actor in list(self._actors):
            if isinstance(actor, SensorActor):
                actor._emit(self._frame, self._elapsed)
        return self._frame


# --------------------------------------------------------------------------- #
# Traffic manager, commands and client
# --------------------------------------------------------------------------- #
class TrafficManager:
    def __init__(self, port: int = 8000) -> None:
        self.port = port
        self.synchronous = False
        self.seed: Optional[int] = None

    def global_percentage_speed_difference(self, percent: float) -> None:
        self.global_speed_difference = float(percent)

    def set_global_distance_to_leading_vehicle(self, distance: float) -> None:
        self.global_distance = float(distance)

    def ignore_vehicles_percentage(self, actor, percent: float) -> None:
        actor._ignore_vehicles = float(percent)

    def ignore_walkers_percentage(self, actor, percent: float) -> None:
        actor._ignore_walkers = float(percent)

    def set_route(self, actor, route) -> None:
        """Impose a junction-by-junction route, as CARLA 0.9.13+ does."""
        actor._tm_route = list(route)

    def ignore_lights_percentage(self, actor, percent: float) -> None:
        actor._ignore_lights = float(percent)

    def ignore_signs_percentage(self, actor, percent: float) -> None:
        actor._ignore_signs = float(percent)

    def auto_lane_change(self, actor, enabled: bool) -> None:
        actor._auto_lane_change = bool(enabled)

    def distance_to_leading_vehicle(self, actor, distance: float) -> None:
        actor._tm_distance = float(distance)

    def set_desired_speed(self, actor, speed_kmh: float) -> None:
        """Impose an absolute desired speed, as CARLA 0.9.14+ does."""
        actor.set_desired_speed_ms(float(speed_kmh) / 3.6)

    def vehicle_percentage_speed_difference(self, actor, percent: float) -> None:
        """Older API: a percentage difference from the road speed limit."""
        limit = max(1.0, actor.get_speed_limit())
        actor.set_desired_speed_ms(limit * (1.0 - percent / 100.0) / 3.6)

    def set_synchronous_mode(self, enabled: bool) -> None:
        self.synchronous = enabled

    def set_random_device_seed(self, seed: int) -> None:
        self.seed = seed


class _DestroyActor:
    def __init__(self, actor_id: int) -> None:
        self.actor_id = actor_id


class command:  # noqa: N801 - mirrors carla.command
    DestroyActor = _DestroyActor


class _CommandResponse:
    def __init__(self, error: str = "") -> None:
        self.error = error

    def has_error(self) -> bool:
        return bool(self.error)


class Client:
    """A client bound to a single in-memory world."""

    #: Set to raise on construction, exercising the retry path.
    fail_connections = 0

    def __init__(self, host: str = "127.0.0.1", port: int = 2000, worker_threads: int = 0) -> None:
        if Client.fail_connections > 0:
            Client.fail_connections -= 1
            raise RuntimeError("time-out contacting the simulator (fake)")
        self.host = host
        self.port = port
        self._timeout = 10.0
        self._world = World()
        self._traffic_managers: Dict[int, TrafficManager] = {}

    def set_timeout(self, seconds: float) -> None:
        self._timeout = seconds

    def get_server_version(self) -> str:
        return __version__

    def get_client_version(self) -> str:
        return __version__

    def get_world(self) -> World:
        return self._world

    def load_world(self, map_name: str) -> World:
        self._world = World(map_name)
        return self._world

    def reload_world(self, reset_settings: bool = True) -> World:
        self._world = World(self._world.get_map().name.split("/")[-1])
        return self._world

    def get_available_maps(self) -> List[str]:
        return [f"/Game/Carla/Maps/Town{i:02d}" for i in (1, 2, 3, 4, 5, 6, 7, 10)]

    def get_trafficmanager(self, port: int = 8000) -> TrafficManager:
        if port not in self._traffic_managers:
            self._traffic_managers[port] = TrafficManager(port)
        return self._traffic_managers[port]

    def apply_batch_sync(self, commands: List[Any], due_tick_cue: bool = False) -> List[Any]:
        responses = []
        for cmd in commands:
            actor = next(
                (a for a in self._world.get_actors() if a.id == cmd.actor_id), None
            )
            if actor is None:
                responses.append(_CommandResponse("actor not found"))
            else:
                actor.is_alive = False
                self._world._remove_actor(actor)
                responses.append(_CommandResponse())
        return responses
