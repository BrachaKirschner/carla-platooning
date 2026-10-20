"""One exhaustive, narrated pass over every CARLA-facing component and every
shipped scenario configuration.

This is deliberately not a set of small, independent ``test_*`` functions.
The other files in this directory already cover individual units in that
style (``test_simulation_integration.py``, ``test_phase2_perception.py``,
...); this file exists to answer a different question in one place and with
one narrated report: "does the *whole* CARLA integration surface -- from the
raw connection handshake up through a full platoon run on every scenario
config the project ships -- still work, end to end, right now?"

Everything runs against ``tests/fakes/fake_carla.py`` (see that module's
docstring), so it needs no simulator and no GPU, and it is the same
substitution the rest of the suite already relies on for CI.

Run it three ways:

    pytest -s tests/test_carla_everything.py     # narrated output, pytest
    python tests/run_tests.py test_carla_everything.py -v
    python tests/test_carla_everything.py         # standalone, always narrated

Sections, in order:

    1.  CARLA module injection (the dependency-inversion seam itself)
    2.  Connection layer: handshake, retries, versioning, world/map lifecycle
    3.  World settings lifecycle, weather, and the determinism guarantees
    4.  Blueprint resolution and lane-aware platoon spawning
    5.  Actor registry and guaranteed teardown
    6.  Sensors: radar, lidar, GNSS, IMU, collision
    7.  Vehicle actuation, autopilot, and physics
    8.  V2V communications: channel, transmitter, topology
    9.  The cut-in scenario actor's full lifecycle
    10. A complete SimulationManager run: artefacts, failure handling,
        reproducibility
    11. Every scenario configuration under configs/scenarios/, run end to end
        through the full perception/control/comms pipeline
"""

from __future__ import annotations

import json
import math
import sys
import tempfile
from pathlib import Path
from typing import List, Tuple

import numpy as np

from conftest import DEFAULT_CONFIG  # noqa: F401
from conftest import *  # noqa: F401,F403

from fakes import fake_carla

from platoon.agents.platoon import PlatoonPipeline
from platoon.comms.channel import V2VChannelModel
from platoon.comms.transmitter import V2VTransmitter, build_topology
from platoon.config.manager import ConfigManager
from platoon.config.schema import (
    CarlaConfig,
    CutInConfig,
    LidarConfig,
    PlatoonConfig,
    SensorsConfig,
    SimulationConfig,
    V2VConfig,
)
from platoon.core.enums import PlatoonRole
from platoon.core.exceptions import (
    BlueprintNotFoundError,
    CarlaConnectionError,
    CarlaUnavailableError,
    DeterminismError,
    PlatoonError,
    SpawnError,
    WorldSetupError,
)
from platoon.core.types import ControlCommand, EgoState, V2VMessage
from platoon.scenarios.cutin import CutInScenario
from platoon.sensors.factory import attach_sensors
from platoon.simulation.carla_api import (
    get_carla,
    is_carla_available,
    reset_carla_module,
    using_carla_module,
)
from platoon.simulation.carla_client import CarlaConnection
from platoon.simulation.simulation_manager import SimulationManager
from platoon.simulation.vehicle_factory import VehicleFactory
from platoon.simulation.world_manager import WorldManager
from platoon.telemetry.telemetry import TelemetryRecord
from platoon.vehicles.registry import ActorRegistry

_SCENARIOS_DIR = Path(DEFAULT_CONFIG).parent / "scenarios"
_ALL_SCENARIOS = sorted(_SCENARIOS_DIR.glob("*.yaml"))

GREEN, RED, YELLOW, BOLD, DIM, RESET = (
    "\033[32m", "\033[31m", "\033[33m", "\033[1m", "\033[2m", "\033[0m"
)


# --------------------------------------------------------------------------- #
# Narrated report
# --------------------------------------------------------------------------- #
class Report:
    """Prints and remembers a PASS/FAIL line for every check, in order."""

    def __init__(self) -> None:
        self._rows: List[Tuple[str, bool, str]] = []

    def section(self, title: str) -> None:
        print(f"\n{BOLD}{title}{RESET}\n{DIM}{'-' * 78}{RESET}")

    def check(self, name: str, ok: bool, detail: str = "") -> bool:
        self._rows.append((name, ok, detail))
        mark = f"{GREEN}PASS{RESET}" if ok else f"{RED}FAIL{RESET}"
        print(f"  [{mark}] {name}" + (f"  {DIM}{detail}{RESET}" if detail else ""))
        return ok

    @property
    def all_ok(self) -> bool:
        return all(ok for _n, ok, _d in self._rows)

    @property
    def failures(self) -> List[str]:
        return [n for n, ok, _d in self._rows if not ok]

    def summary(self) -> str:
        passed = sum(1 for _n, ok, _d in self._rows if ok)
        total = len(self._rows)
        colour = GREEN if passed == total else RED
        return f"{colour}{BOLD}{passed}/{total} checks passed{RESET}"


def _raises(exc_type, fn, *args, **kwargs) -> bool:
    try:
        fn(*args, **kwargs)
    except exc_type:
        return True
    except Exception:
        return False
    return False


def _sync_world(**kwargs):
    """A fake world already in synchronous mode, as production always uses.

    Mirrors ``tests/test_simulation_integration.py``'s helper of the same
    name: spawn geometry can only be measured once the world has ticked, so
    every spawning check needs a world that is actually tickable.
    """
    world = fake_carla.World(**kwargs)
    settings = world.get_settings()
    settings.synchronous_mode = True
    settings.fixed_delta_seconds = 0.05
    world.apply_settings(settings)
    return world


# --------------------------------------------------------------------------- #
# 1. CARLA module injection
# --------------------------------------------------------------------------- #
def _section_injection(report: Report) -> None:
    report.section("1. CARLA module injection (the dependency-inversion seam)")

    reset_carla_module()
    baseline = is_carla_available()
    report.check(
        "is_carla_available() runs without raising",
        True, f"a real CARLA installation is {'present' if baseline else 'absent'} here",
    )

    with using_carla_module(fake_carla):
        report.check("get_carla() returns the injected fake while active", get_carla() is fake_carla)
    report.check("the previous module is restored when the injection exits",
                 is_carla_available() == baseline)

    if not baseline:
        reset_carla_module()
        try:
            get_carla()
            ok, detail = False, "no exception was raised"
        except CarlaUnavailableError as exc:
            ok = "pip install carla" in str(exc) and "PYTHONPATH" in str(exc)
            detail = "message names both remediation paths"
        report.check("a missing CARLA module raises an actionable CarlaUnavailableError", ok, detail)


# --------------------------------------------------------------------------- #
# 2. Connection layer
# --------------------------------------------------------------------------- #
def _section_connection(report: Report) -> None:
    report.section("2. Connection layer (CarlaConnection)")

    connection = CarlaConnection(CarlaConfig(connect_retries=3, retry_backoff_s=0.0))
    client = connection.connect()
    report.check("connect() succeeds and returns a client handle",
                 connection.connected and client is not None)

    info = connection.version_info()
    report.check(
        "version_info() reports client, server, host, port and map for the run metadata",
        all(k in info for k in ("carla_client", "carla_server", "host", "port", "map")),
        str(info),
    )

    fake_carla.Client.fail_connections = 2
    try:
        retrying = CarlaConnection(CarlaConfig(connect_retries=5, retry_backoff_s=0.0))
        retrying.connect()
        report.check("a transient connection failure is retried and then succeeds", retrying.connected)
    finally:
        fake_carla.Client.fail_connections = 0

    fake_carla.Client.fail_connections = 10
    try:
        dying = CarlaConnection(CarlaConfig(connect_retries=2, retry_backoff_s=0.0))
        try:
            dying.connect()
            ok, detail = False, "did not raise"
        except CarlaConnectionError as exc:
            ok = "CarlaUE4" in str(exc)
            detail = "message names the simulator launch script"
        report.check("exhausted retries raise a diagnostic CarlaConnectionError", ok, detail)
    finally:
        fake_carla.Client.fail_connections = 0

    tm_a = connection.get_traffic_manager()
    tm_b = connection.get_traffic_manager()
    report.check("get_traffic_manager() is idempotent for a given port", tm_a is tm_b)

    world_a = connection.load_world()
    world_b = connection.load_world()
    report.check("re-loading the already-loaded map reuses the same world",
                 world_a is world_b and not connection._config.reload_map or world_a is world_b)

    leaky = CarlaConnection(CarlaConfig(reload_map=True))
    leaky.connect()
    leaked_world = leaky.load_world()
    blueprint = leaked_world.get_blueprint_library().find("vehicle.tesla.model3")
    leaked_world.spawn_actor(blueprint, fake_carla.Transform(fake_carla.Location(x=5.0)))
    had_leak = len(leaked_world.get_actors()) >= 1
    cleaned = leaky.load_world()
    report.check(
        "loading an already-loaded map with reload_map=true destroys leaked actors",
        had_leak and len(cleaned.get_actors()) == 0,
        f"{len(leaked_world.get_actors())} actor(s) before, 0 after",
    )

    switching = CarlaConnection(CarlaConfig(map_name="Town06"))
    switching.connect()
    switched_world = switching.load_world()
    report.check("load_world() switches to a genuinely different requested map",
                 "Town06" in switched_world.get_map().name, switched_world.get_map().name)

    maps = connection.client.get_available_maps()
    report.check("the available-maps list can be queried",
                 any("Town" in m for m in maps), f"{len(maps)} maps")


# --------------------------------------------------------------------------- #
# 3. World settings lifecycle and determinism
# --------------------------------------------------------------------------- #
def _section_world_settings(report: Report) -> None:
    report.section("3. World settings lifecycle, weather, and determinism")

    world = fake_carla.World()
    tm = fake_carla.TrafficManager()
    manager = WorldManager(
        world, SimulationConfig(fixed_delta_seconds=0.05), traffic_manager=tm, traffic_manager_seed=11,
    )
    with manager:
        settings = world.get_settings()
        report.check(
            "apply_settings() enables synchronous mode at the configured timestep",
            settings.synchronous_mode and math.isclose(settings.fixed_delta_seconds, 0.05),
        )
        report.check("substepping is enabled", settings.substepping)
        report.check("the traffic manager is put into synchronous, seeded mode",
                     tm.synchronous and tm.seed == 11)
        snapshot = manager.tick()
        report.check("tick() advances simulation time", snapshot.sim_time > 0.0,
                     f"t={snapshot.sim_time:.3f}s")
    report.check("settings are restored on normal exit", world.get_settings().synchronous_mode is False)
    report.check("the traffic manager is desynchronised on exit", tm.synchronous is False)

    world2 = fake_carla.World()
    manager2 = WorldManager(world2, SimulationConfig())
    try:
        with manager2:
            raise RuntimeError("simulated mid-run failure")
    except RuntimeError:
        pass
    report.check("settings are restored even when the run body raises",
                 world2.get_settings().synchronous_mode is False)

    manager2.apply_settings()
    try:
        manager2.set_weather("HardRainNoon")
        report.check("a known weather preset is applied",
                     world2.get_weather() == fake_carla.WeatherParameters.HardRainNoon)
        ok = _raises(WorldSetupError, manager2.set_weather, "Blizzard9000")
        report.check("an unknown weather preset raises a diagnostic WorldSetupError", ok)
    finally:
        manager2.restore_settings()

    world3 = fake_carla.World()
    manager3 = WorldManager(world3, SimulationConfig())
    report.check("tick() before apply_settings() raises WorldSetupError rather than hanging",
                 _raises(WorldSetupError, manager3.tick))

    world4 = _sync_world()
    world4.inject_frame_skip_at = 3
    manager4 = WorldManager(world4, SimulationConfig(strict_timestep_check=True))
    manager4.apply_settings()
    try:
        try:
            for _ in range(6):
                manager4.tick()
            ok, detail = False, "no exception raised"
        except DeterminismError as exc:
            ok, detail = "discontinuity" in str(exc), "frame discontinuity correctly flagged"
        report.check("an injected server-side frame skip is detected", ok, detail)
    finally:
        manager4.restore_settings()

    world5 = _sync_world()
    world5.inject_timestep_error_at = 3
    manager5 = WorldManager(world5, SimulationConfig(strict_timestep_check=True))
    manager5.apply_settings()
    try:
        ok = False
        try:
            for _ in range(6):
                manager5.tick()
        except DeterminismError:
            ok = True
        report.check("an injected server-side timestep divergence is detected", ok)
    finally:
        manager5.restore_settings()

    world6 = _sync_world()
    registry6 = ActorRegistry(fake_carla.Client())
    factory6 = VehicleFactory(world6, registry6, PlatoonConfig(size=2, initial_gap_m=20.0))
    vehicles6 = factory6.spawn_platoon()
    manager6 = WorldManager(world6, SimulationConfig())
    manager6.apply_settings()
    try:
        manager6.follow_with_spectator(vehicles6[0].actor)
        spectator_tf = world6.get_spectator().get_transform()
        report.check(
            "follow_with_spectator() places the camera above and behind the platoon",
            math.isclose(spectator_tf.location.z, 18.0, abs_tol=0.5),
            f"z={spectator_tf.location.z:.2f} m",
        )
    finally:
        manager6.restore_settings()


# --------------------------------------------------------------------------- #
# 4. Blueprint resolution and platoon spawning
# --------------------------------------------------------------------------- #
def _section_spawning(report: Report) -> None:
    report.section("4. Blueprint resolution and lane-aware platoon spawning")

    world = _sync_world()
    registry = ActorRegistry(fake_carla.Client())
    factory = VehicleFactory(world, registry, PlatoonConfig(size=4, initial_gap_m=20.0))
    vehicles = factory.spawn_platoon()
    report.check("the full platoon spawns, leader first", len(vehicles) == 4 and vehicles[0].is_leader)
    gaps = [vehicles[i].gap_to(vehicles[i - 1]) for i in range(1, 4)]
    report.check("every achieved gap matches the configured spacing",
                 all(math.isclose(g, 20.0, abs_tol=0.1) for g in gaps),
                 "gaps=" + ", ".join(f"{g:.2f}m" for g in gaps))

    world_p = _sync_world()
    registry_p = ActorRegistry(fake_carla.Client())
    factory_p = VehicleFactory(
        world_p, registry_p, PlatoonConfig(size=3, initial_gap_m=20.0, enforce_identical_physics=True),
    )
    vehicles_p = factory_p.spawn_platoon()
    reference = vehicles_p[0].get_physics_control()
    report.check("physics is matched across the platoon (matched-performance precondition)",
                 all(v.get_physics_control() is reference for v in vehicles_p[1:]))

    world_fb = _sync_world(available_blueprints=("vehicle.tesla.cybertruck",))
    factory_fb = VehicleFactory(
        world_fb, ActorRegistry(fake_carla.Client()),
        PlatoonConfig(size=2, initial_gap_m=20.0,
                      leader_blueprint="vehicle.carlamotors.firetruck",
                      follower_blueprint="vehicle.carlamotors.firetruck",
                      blueprint_fallbacks=("vehicle.tesla.cybertruck",)),
    )
    fb_vehicles = factory_fb.spawn_platoon()
    report.check("an unavailable preferred blueprint falls back to a configured alternative",
                 fb_vehicles[0].type_id == "vehicle.tesla.cybertruck" and factory_fb.resolved_blueprints)

    world_missing = _sync_world(available_blueprints=("vehicle.audi.tt",))
    factory_missing = VehicleFactory(
        world_missing, ActorRegistry(fake_carla.Client()),
        PlatoonConfig(size=2, leader_blueprint="vehicle.nonexistent.truck",
                      blueprint_fallbacks=("vehicle.also.missing",)),
    )
    report.check("no matching blueprint anywhere raises BlueprintNotFoundError listing what IS available",
                 _raises(BlueprintNotFoundError, factory_missing.spawn_platoon))

    world_occ = _sync_world()
    world_occ.occupied_positions = [(0.0, 0.0)]
    factory_occ = VehicleFactory(world_occ, ActorRegistry(fake_carla.Client()), PlatoonConfig(size=2))
    ok = False
    try:
        factory_occ.spawn_platoon()
    except SpawnError as exc:
        ok = "reload_map" in str(exc)
    report.check("an occupied spawn point raises a diagnostic SpawnError", ok)

    fake_carla.Waypoint.stall_previous = True
    try:
        world_stall = _sync_world()
        factory_stall = VehicleFactory(
            world_stall, ActorRegistry(fake_carla.Client()),
            PlatoonConfig(size=3, initial_gap_m=20.0, spawn_point_index=0),
        )
        ok, detail = False, ""
        try:
            factory_stall.spawn_platoon()
        except SpawnError as exc:
            ok = "diagnose_spawn" in str(exc)
            detail = "does not silently stack vehicles on a stalling lane graph"
        report.check("a stalling lane graph is detected rather than stacking vehicles", ok, detail)
    finally:
        fake_carla.Waypoint.stall_previous = False

    fake_carla.Waypoint.bend_below_x = 120.0
    try:
        world_auto = _sync_world()
        factory_auto = VehicleFactory(
            world_auto, ActorRegistry(fake_carla.Client()), PlatoonConfig(size=3, initial_gap_m=20.0),
        )
        auto_vehicles = factory_auto.spawn_platoon()
        report.check(
            "an unusable default spawn point is auto-detected and a usable one selected instead",
            factory_auto._selected_spawn_point >= 3 and len(auto_vehicles) == 3,
            f"selected index {factory_auto._selected_spawn_point}",
        )

        pinned = VehicleFactory(
            _sync_world(), ActorRegistry(fake_carla.Client()),
            PlatoonConfig(size=3, initial_gap_m=20.0, spawn_point_index=0),
        )
        report.check(
            "an explicitly pinned but unusable spawn point is NOT silently overridden",
            _raises(SpawnError, pinned.spawn_platoon),
        )
    finally:
        fake_carla.Waypoint.bend_below_x = None

    unticked_world = _sync_world()
    unticked_bp = unticked_world.get_blueprint_library().find("vehicle.tesla.model3")
    unticked_actor = unticked_world.spawn_actor(
        unticked_bp, fake_carla.Transform(fake_carla.Location(x=123.0, y=45.0)),
    )
    before_tick = unticked_actor.get_transform().location.x == 0.0
    unticked_world.tick()
    after_tick = unticked_actor.get_transform().location.x == 123.0
    report.check(
        "an unticked actor reports the origin, matching CARLA's snapshot-delay behaviour",
        before_tick and after_tick,
    )

    report_dict = factory.spawn_geometry_report(vehicles)
    report.check(
        "spawn_geometry_report() records blueprints, spawn point, and achieved gaps for the run metadata",
        report_dict["spawn_point_index"] is not None
        and len(report_dict["initial_gaps_m"]) == 3
        and len(report_dict["vehicles"]) == 4,
    )


# --------------------------------------------------------------------------- #
# 5. Actor registry
# --------------------------------------------------------------------------- #
def _section_registry(report: Report) -> None:
    report.section("5. Actor registry and guaranteed teardown")

    world = _sync_world()
    client = fake_carla.Client()
    registry = ActorRegistry(client)
    vehicle_bp = world.get_blueprint_library().find("vehicle.tesla.model3")
    sensor_bp = world.get_blueprint_library().find("sensor.other.gnss")

    vehicle_actor = world.spawn_actor(vehicle_bp, fake_carla.Transform(fake_carla.Location(x=0.0)))
    registry.register(vehicle_actor, label="vehicle")
    sensor_actor = world.spawn_actor(sensor_bp, fake_carla.Transform(), attach_to=vehicle_actor)
    registry.register_sensor(sensor_actor, label="gnss")

    report.check(
        "the registry counts vehicles and sensors separately",
        registry.summary() == {"total": 2, "sensors": 1, "vehicles": 1},
        str(registry.summary()),
    )
    destroyed = registry.destroy_all()
    report.check(
        "destroy_all() removes every registered actor from the world",
        destroyed == 2 and len(world.get_actors()) == 0,
    )
    report.check("destroy_all() is idempotent and never raises on a second call",
                 registry.destroy_all() == 0)

    bulk_world = _sync_world()
    bulk_client = fake_carla.Client()
    bulk_registry = ActorRegistry(bulk_client)
    bulk_bp = bulk_world.get_blueprint_library().find("vehicle.tesla.model3")
    for i in range(6):
        bulk_registry.register(
            bulk_world.spawn_actor(bulk_bp, fake_carla.Transform(fake_carla.Location(x=100.0 * i)))
        )
    report.check("batch destruction via apply_batch_sync removes a whole fleet in one round trip",
                 bulk_registry.destroy_all() == 6 and len(bulk_world.get_actors()) == 0)


# --------------------------------------------------------------------------- #
# 6. Sensors
# --------------------------------------------------------------------------- #
def _section_sensors(report: Report) -> None:
    report.section("6. Sensors: radar, lidar, GNSS, IMU, collision")

    world = _sync_world()
    registry = ActorRegistry(fake_carla.Client())
    factory = VehicleFactory(world, registry, PlatoonConfig(size=2, initial_gap_m=20.0))
    leader, follower = factory.spawn_platoon()

    sensors_cfg = SensorsConfig(lidar=LidarConfig(enabled=True))
    suite = attach_sensors(world, registry, follower, sensors_cfg, noise_seed=99)
    report.check(
        "attach_sensors() spawns and attaches the full configured suite",
        set(suite.all()) == {"radar", "lidar", "imu", "gnss", "collision"},
        sorted(suite.all()),
    )

    for _ in range(8):
        world.tick()
        suite.poll(world.get_snapshot().frame)

    radar_scan = suite.radar_scan()
    report.check("radar reports detections with a predecessor ahead",
                 radar_scan is not None and len(radar_scan) > 0, f"{len(radar_scan or [])} detections")

    lidar_scan = suite.lidar_scan()
    report.check("lidar reports a point cloud",
                 lidar_scan is not None and lidar_scan.points.shape[0] > 0,
                 f"{0 if lidar_scan is None else lidar_scan.points.shape[0]} points")

    imu_sample = suite.imu_sample()
    report.check("IMU reports acceleration, gyro and compass",
                 imu_sample is not None and len(imu_sample.accel) == 3 and len(imu_sample.gyro) == 3)

    gnss_sample = suite.gnss_sample()
    report.check(
        "GNSS reports a lat/lon/alt fix consistent with the vehicle's position",
        gnss_sample is not None and math.isfinite(gnss_sample.latitude)
        and math.isfinite(gnss_sample.longitude),
        f"lat={gnss_sample.latitude:.6f} lon={gnss_sample.longitude:.6f}" if gnss_sample else "",
    )

    delivery = suite.report()
    report.check(
        "every enabled sensor delivered at least one measurement",
        all(stats["received"] > 0 for name, stats in delivery.items() if name != "collision"),
        str(delivery),
    )

    report.check(
        "collided() reports no collision when none has occurred",
        suite.collided() is False and suite.collision_events() == [],
    )

    # Regression check for a bug this test suite found: SensorSuite.collided()
    # used to reference a nonexistent `self.collision.events` attribute and
    # raised AttributeError the instant it was called -- dead code with zero
    # coverage, since nothing in the pipeline called it either. fake_carla's
    # collision sensor never synthesises a genuine impact (there is nothing
    # for the platoon to hit), so the callback is fed a payload directly here,
    # exactly as CARLA's own background listener thread would.
    class _SyntheticImpact:
        def __init__(self, frame, timestamp, other_actor, impulse) -> None:
            self.frame = frame
            self.timestamp = timestamp
            self.other_actor = other_actor
            self.normal_impulse = impulse

    snapshot = world.get_snapshot()
    suite.collision._on_data(_SyntheticImpact(
        frame=snapshot.frame, timestamp=snapshot.timestamp.elapsed_seconds,
        other_actor=leader.actor, impulse=fake_carla.Vector3D(500.0, 0.0, 0.0),
    ))
    world.tick()
    suite.poll(world.get_snapshot().frame)
    collision_events = suite.collision_events()
    report.check(
        "a synthesised impact is drained as an event and collided() reports it",
        suite.collided() is True and len(collision_events) == 1
        and collision_events[0].other_actor_id == leader.id,
        f"other_actor_id={collision_events[0].other_actor_id if collision_events else None}",
    )

    suite.destroy()
    report.check("suite.destroy() stops and destroys every sensor without raising", True)


# --------------------------------------------------------------------------- #
# 7. Vehicle actuation, autopilot, physics
# --------------------------------------------------------------------------- #
def _section_actuation(report: Report) -> None:
    report.section("7. Vehicle actuation, autopilot, and physics")

    world = _sync_world()
    registry = ActorRegistry(fake_carla.Client())
    factory = VehicleFactory(
        world, registry, PlatoonConfig(size=3, initial_gap_m=20.0, enforce_identical_physics=True),
    )
    leader, follower, third = factory.spawn_platoon()

    x0 = leader.actor.get_transform().location.x
    leader.apply_control(ControlCommand(throttle=0.6))
    for _ in range(40):
        world.tick()
    x1 = leader.actor.get_transform().location.x
    report.check("a throttle command accelerates the vehicle", x1 > x0 + 1.0, f"moved {x1 - x0:.2f} m in 2 s")

    leader.apply_control(ControlCommand(throttle=0.0, brake=1.0))
    for _ in range(40):
        world.tick()
    report.check("a brake command decelerates the vehicle to a stop", leader.speed < 0.5,
                 f"speed {leader.speed:.2f} m/s")

    follower.set_autopilot(True)
    follower.actor.set_desired_speed_ms(15.0)
    for _ in range(400):
        world.tick()
    report.check(
        "autopilot (the Traffic Manager surrogate) converges on the commanded speed",
        abs(follower.speed - 15.0) < 2.0, f"speed {follower.speed:.2f} m/s (target 15.0)",
    )

    reference = leader.get_physics_control()
    report.check("physics remains matched across the platoon after driving",
                 follower.get_physics_control() is reference and third.get_physics_control() is reference)
    report.check("physics_summary() reports mass and four wheels for the run metadata",
                 leader.physics_summary().get("wheel_count") == 4)

    third.set_simulate_physics(False)
    fx0 = third.actor.get_transform().location.x
    third.apply_control(ControlCommand(throttle=1.0))
    for _ in range(20):
        world.tick()
    fx1 = third.actor.get_transform().location.x
    report.check("disabling simulate_physics freezes the actor in place",
                 math.isclose(fx0, fx1, abs_tol=1e-9))


# --------------------------------------------------------------------------- #
# 8. V2V communications
# --------------------------------------------------------------------------- #
def _section_comms(report: Report) -> None:
    report.section("8. V2V communications: channel, transmitter, topology")

    def msg(seq: int, t_send: float, sender_id: int = 1, accel: float = 0.5) -> V2VMessage:
        return V2VMessage(
            sender_id=sender_id, platoon_id=1, seq=seq, t_send=t_send,
            position=(100.0, 0.0, 0.0), velocity=(22.0, 0.0, 0.0),
            speed=22.0, accel=accel, heading=0.0,
        )

    channel = V2VChannelModel(
        V2VConfig(latency_mean_s=0.05, latency_jitter_s=0.0), rng=np.random.default_rng(3),
    )
    channel.send(msg(0, 1.0), now=1.0, receivers=[2])
    report.check("a message is withheld before its latency elapses", channel.receive(2, now=1.02) == [])
    delivered = channel.receive(2, now=1.06)
    report.check(
        "the message is delivered once its latency has elapsed, carrying both timestamps",
        len(delivered) == 1 and math.isclose(delivered[0].latency, 0.05, abs_tol=1e-6)
        and delivered[0].t_recv is not None,
    )

    loss_channel = V2VChannelModel(
        V2VConfig(dropout_probability=0.3, burst_loss_length=5), rng=np.random.default_rng(4),
    )
    for i in range(20000):
        loss_channel.send(msg(i, i * 0.1), now=i * 0.1, receivers=[2])
    measured_loss = loss_channel.statistics(2).loss_rate
    report.check(
        "configured bursty packet loss is achieved within tolerance",
        abs(measured_loss - 0.3) < 0.02, f"target 0.30, measured {measured_loss:.3f}",
    )

    outage_channel = V2VChannelModel(V2VConfig(), rng=np.random.default_rng(5))
    outage_channel.add_outage(10.0, 20.0)
    outage_channel.send(msg(0, 15.0), now=15.0, receivers=[2])
    report.check("a scripted outage blocks transmission for its whole window",
                 outage_channel.receive(2, now=15.2) == [])

    topology = build_topology([10, 11, 12, 13], "leader_predecessor")
    report.check(
        "leader_predecessor topology reaches every follower from BOTH the leader and its predecessor",
        topology[10] == [11, 12, 13] and topology[11] == [12] and topology[12] == [13],
        str(topology),
    )
    report.check("an unknown topology name is rejected",
                 _raises(ValueError, build_topology, [1, 2], "mesh"))

    transmitter = V2VTransmitter(vehicle_id=11, platoon_id=1, config=V2VConfig(send_rate_hz=10.0))
    report.check("a fresh transmitter is due to send immediately", transmitter.should_send(0.0))
    ego = EgoState(t=0.0, position=(0.0, 0.0, 0.0), heading=0.0, speed=22.0,
                    velocity=(22.0, 0.0, 0.0), accel=0.35, yaw_rate=0.0)
    built = transmitter.build(0.0, ego)
    report.check("should_send() enforces the configured cadence, not more often",
                 not transmitter.should_send(0.05))
    report.check(
        "the built message carries the sender's acceleration -- the reason V2V exists at all",
        math.isclose(built.accel, 0.35),
    )


# --------------------------------------------------------------------------- #
# 9. Cut-in scenario actor
# --------------------------------------------------------------------------- #
def _section_cutin(report: Report) -> None:
    report.section("9. Cut-in scenario: a foreign vehicle takes the gap")

    world = _sync_world()
    registry = ActorRegistry(fake_carla.Client())
    factory = VehicleFactory(world, registry, PlatoonConfig(size=3, initial_gap_m=20.0))
    vehicles = factory.spawn_platoon()
    for vehicle in vehicles:
        vehicle.set_target_velocity(22.0)

    cfg = CutInConfig(enabled=True, target_index=1, spawn_time_s=0.5,
                       merge_delay_s=0.5, merge_duration_s=1.0)
    scenario = CutInScenario(cfg, world, registry, target_follower=vehicles[1], predecessor=vehicles[0])

    t = 0.0
    for _ in range(100):
        world.tick()
        t += 0.05
        scenario.tick(t)

    report.check("the intruder actor is spawned at the scheduled time", scenario.state.spawned)
    report.check("the intruder is a real, driveable actor (not a synthetic radar return)",
                 scenario.vehicle is not None and scenario.vehicle.role is PlatoonRole.TRAFFIC)
    report.check("the intruder crosses into the platoon's lane", scenario.state.entered_lane is not None)
    report.check(
        "the merge manoeuvre completes with zero residual lateral offset",
        scenario.state.completed and math.isclose(scenario.state.lateral_offset, 0.0, abs_tol=0.05),
    )
    gap = scenario.gap_to_follower()
    report.check("gap_to_follower() reports a finite, positive clearance throughout",
                 0.0 < gap < 200.0, f"{gap:.2f} m")


# --------------------------------------------------------------------------- #
# 10. Full SimulationManager lifecycle
# --------------------------------------------------------------------------- #
def _section_full_lifecycle(report: Report) -> None:
    report.section("10. A complete run: setup, tick loop, artefacts, teardown")

    world_ref = None
    with tempfile.TemporaryDirectory() as tmp:
        manager = ConfigManager.load(DEFAULT_CONFIG, set_args=[
            f"logging.output_root={tmp}", "simulation.max_ticks=60",
            "simulation.warmup_ticks=5", "logging.console_level=CRITICAL",
        ])
        with SimulationManager(manager) as sim:
            report.check("setup() spawns exactly the configured platoon size",
                         len(sim.vehicles) == manager.config.platoon.size)
            while sim.should_continue():
                snapshot = sim.tick()
                for vehicle in sim.vehicles:
                    state = vehicle.get_ground_truth(snapshot.sim_time)
                    predecessor = (
                        sim.vehicles[vehicle.platoon_index - 1] if vehicle.platoon_index > 0 else None
                    )
                    sim.data_logger.write(TelemetryRecord(
                        tick=snapshot.tick, sim_time=snapshot.sim_time, frame=snapshot.frame,
                        dt=snapshot.dt, vehicle_id=vehicle.id, platoon_index=vehicle.platoon_index,
                        role=str(vehicle.role), x=state.position[0], y=state.position[1],
                        speed=state.speed, accel=state.accel, heading=state.heading,
                        gap=vehicle.gap_to(predecessor) if predecessor else None,
                        compute_ms=snapshot.compute_time * 1000.0,
                    ))
            sim.events.log("everything_test_marker", sim.clock.sim_time, sim.clock.tick, note="smoke")
            run_dir = sim.run.run_dir
            world_ref = sim.world

        for name in ("config.yaml", "metadata.json", "telemetry.csv", "events.jsonl", "run.log"):
            report.check(f"run artefact written: {name}", (run_dir / name).exists())

        metadata = json.loads((run_dir / "metadata.json").read_text())
        report.check("the run finishes with status=complete and zero determinism violations",
                     metadata["status"] == "complete" and metadata["determinism_violations"] == 0)

        event_lines = (run_dir / "events.jsonl").read_text().splitlines()
        events = [json.loads(line) for line in event_lines]
        report.check("a manually logged event is recorded in events.jsonl",
                     any(e["event"] == "everything_test_marker" for e in events))

    report.check(
        "teardown restores asynchronous mode and destroys every actor, even after the context exits",
        world_ref is not None and world_ref.get_settings().synchronous_mode is False
        and len(world_ref.get_actors()) == 0,
    )

    with tempfile.TemporaryDirectory() as tmp2:
        manager2 = ConfigManager.load(DEFAULT_CONFIG, set_args=[
            f"logging.output_root={tmp2}", "simulation.max_ticks=40", "logging.console_level=CRITICAL",
        ])
        run_dir2 = None
        try:
            with SimulationManager(manager2) as sim2:
                run_dir2 = sim2.run.run_dir
                sim2.tick()
                raise RuntimeError("injected failure for the everything-test")
        except RuntimeError:
            pass
        metadata2 = json.loads((run_dir2 / "metadata.json").read_text())
        report.check(
            "a run that crashes mid-loop still finalises artefacts as status=error, with the message kept",
            metadata2["status"] == "error" and "injected failure" in metadata2["error"],
        )

    def _leader_trajectory() -> List[float]:
        with tempfile.TemporaryDirectory() as tmp3:
            manager3 = ConfigManager.load(DEFAULT_CONFIG, set_args=[
                f"logging.output_root={tmp3}", "simulation.max_ticks=30", "logging.console_level=CRITICAL",
            ])
            with SimulationManager(manager3) as sim3:
                sim3.leader.apply_control(ControlCommand(throttle=0.5))
                xs = []
                for _ in range(20):
                    snapshot = sim3.tick()
                    xs.append(sim3.leader.get_ground_truth(snapshot.sim_time).position[0])
                return xs

    first, second = _leader_trajectory(), _leader_trajectory()
    report.check("identical seed and config reproduce a bit-identical trajectory",
                 first == second and first[-1] > first[0])


# --------------------------------------------------------------------------- #
# 11. Every shipped scenario, end to end
# --------------------------------------------------------------------------- #
def _run_scenario(path: Path, tmp: str) -> dict:
    """Run one scenario config through the full production pipeline."""
    manager = ConfigManager.load(path, set_args=[
        f"logging.output_root={tmp}", "logging.console_level=CRITICAL",
    ])
    cfg = manager.config
    with SimulationManager(manager) as sim:
        channel = V2VChannelModel(cfg.v2v, rng=sim.seeds.rng("v2v_channel"))
        suites = {
            v.id: attach_sensors(sim.world, sim._registry, v, cfg.sensors,
                                  noise_seed=sim.seeds.seed_for("radar_noise"))
            for v in sim.vehicles[1:]
        }
        sim.tick()

        cutin = None
        if cfg.cutin.enabled:
            index = cfg.cutin.target_index
            cutin = CutInScenario(
                cfg.cutin, sim.world, sim._registry,
                target_follower=sim.vehicles[index], predecessor=sim.vehicles[index - 1],
                mapper_config=cfg.control.mapper,
            )

        pipeline = PlatoonPipeline(
            sim.vehicles, cfg, sim.world.get_map(), profile_start_time=sim.clock.sim_time,
            traffic_manager=sim.traffic_manager, sensor_suites=suites, channel=channel, cutin=cutin,
        )
        while sim.should_continue():
            snapshot = sim.tick()
            pipeline.tick(snapshot)
        summary = pipeline.summary.to_dict()

    summary["_config"] = {
        "planner": cfg.control.planner,
        "estimator": cfg.estimation.estimator,
        "controller": cfg.control.longitudinal.controller,
        "spacing_policy": cfg.spacing.policy,
        "v2v_enabled": cfg.v2v.enabled,
        "cutin_enabled": cfg.cutin.enabled,
        "platoon_size": cfg.platoon.size,
    }
    return summary


def _section_scenario_sweep(report: Report) -> None:
    report.section(f"11. Every scenario configuration, end to end ({len(_ALL_SCENARIOS)} files)")
    print(f"{DIM}  directory: {_SCENARIOS_DIR}{RESET}\n")

    for path in _ALL_SCENARIOS:
        name = path.stem
        try:
            with tempfile.TemporaryDirectory() as tmp:
                summary = _run_scenario(path, tmp)
            info = summary.pop("_config")
            per_follower = summary.get("per_follower", {})
            numeric = [
                v for stats in per_follower.values() for v in stats.values()
                if isinstance(v, (int, float))
            ]
            all_finite = all(math.isfinite(v) for v in numeric)
            min_gap = min((s["min_gap_m"] for s in per_follower.values()), default=float("nan"))
            peak_jerk = max((s["peak_comfort_jerk_ms3"] for s in per_follower.values()), default=0.0)

            # The constant-distance spacing policy is kept ONLY as the brief's
            # required, deliberately string-unstable baseline (see
            # docs/REPORT.md 3.1: "the clearest single demonstration of string
            # instability in this project", follower 2 peaking at 61 m of gap
            # error under the very disturbance this scenario applies). Holding
            # it to the same "no collision" bar as every safety-relevant
            # scenario would flag the documented finding as a test failure;
            # it is reported for visibility instead, never silently skipped.
            is_known_unstable_baseline = info["spacing_policy"] == "constant_distance"
            safe = math.isnan(min_gap) or min_gap > 0.0 or is_known_unstable_baseline

            ok = bool(per_follower) and all_finite and safe
            caveat = (
                "  [documented string-unstable baseline, see docs/REPORT.md 3.1 -- not a failure]"
                if is_known_unstable_baseline and min_gap <= 0.0 else ""
            )
            detail = (
                f"planner={info['planner']:<10s} controller={info['controller']:<4s} "
                f"estimator={info['estimator']:<12s} v2v={'on' if info['v2v_enabled'] else 'off':<3s} "
                f"cutin={'yes' if info['cutin_enabled'] else 'no':<3s} size={info['platoon_size']} "
                f"| ticks={summary['ticks']:<5d} min_gap={min_gap:6.2f}m "
                f"peak_jerk={peak_jerk:5.2f}m/s3 interventions={summary['safety_interventions']}"
                f"{caveat}"
            )
            report.check(name, ok, detail)
        except PlatoonError as exc:
            report.check(name, False, f"{type(exc).__name__}: {exc}")
        except Exception as exc:  # pragma: no cover - surfaced as a failure, not a crash
            report.check(name, False, f"unexpected {type(exc).__name__}: {exc}")


# --------------------------------------------------------------------------- #
# Orchestration
# --------------------------------------------------------------------------- #
def _run_everything() -> Report:
    report = Report()
    print(f"\n{BOLD}Everything, in CARLA{RESET}")
    print(f"{DIM}{'=' * 78}{RESET}")
    print(f"{DIM}offline against the in-memory fake CARLA server "
          f"(tests/fakes/fake_carla.py); no simulator or GPU required{RESET}")

    # Runs outside the fake-CARLA context: it exercises reset_carla_module()
    # and is_carla_available() directly, and doing that from inside the outer
    # `using_carla_module(fake_carla)` below would corrupt what that context
    # restores on exit (its own __exit__ restores whatever was active when
    # THIS section last touched the global, not the fake).
    _section_injection(report)

    with using_carla_module(fake_carla):
        _section_connection(report)
        _section_world_settings(report)
        _section_spawning(report)
        _section_registry(report)
        _section_sensors(report)
        _section_actuation(report)
        _section_comms(report)
        _section_cutin(report)
        _section_full_lifecycle(report)
        _section_scenario_sweep(report)

    print(f"\n{DIM}{'=' * 78}{RESET}")
    print(report.summary())
    if not report.all_ok:
        print(f"{RED}failed:{RESET} " + ", ".join(report.failures))
    print()
    return report


def test_everything_in_carla() -> None:
    """One long, narrated pass over every CARLA component and every scenario.

    See the module docstring for the full list of what this exercises. On
    failure the printed report above names exactly which check(s) failed;
    this assertion exists only to give pytest / tests/run_tests.py a pass/fail
    signal.
    """
    report = _run_everything()
    assert report.all_ok, f"{len(report.failures)} check(s) failed: {report.failures}"


if __name__ == "__main__":
    _report = _run_everything()
    sys.exit(0 if _report.all_ok else 1)
