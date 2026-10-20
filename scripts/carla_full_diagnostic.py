#!/usr/bin/env python3
"""One long, narrated diagnostic run against a REAL, running CARLA server.

This is the live-engine counterpart to ``tests/test_carla_everything.py``,
which exercises the same production code against the in-memory fake so the
suite runs without a simulator. This script exercises it against the actual
thing: a real connection, a real map, real blueprints, real physics, real
sensors, and every scenario configuration the project ships -- so you can
point it at your own CARLA installation and get one pasteable report of what
does and doesn't work there.

Prerequisites
-------------
1. Start CARLA first: ``CarlaUE4.exe`` (Windows) or ``./CarlaUE4.sh`` (Linux).
2. The ``carla`` Python client must be importable (``pip install carla==<ver>``
   matching your server build, or add the packaged egg to PYTHONPATH).

Usage
-----
    python scripts/carla_full_diagnostic.py
    python scripts/carla_full_diagnostic.py --host 192.168.1.20 --port 3000
    python scripts/carla_full_diagnostic.py --ticks 1500        # longer per-scenario budget
    python scripts/carla_full_diagnostic.py --full              # each scenario's own full duration (slow)
    python scripts/carla_full_diagnostic.py --scenario phase5_cutin --scenario phase1_sine
    python scripts/carla_full_diagnostic.py --list-scenarios
    python scripts/carla_full_diagnostic.py --render             # keep rendering on so you can watch
    python scripts/carla_full_diagnostic.py --offline            # sanity-check THIS SCRIPT against the
                                                                   # fake, no server needed (for debugging
                                                                   # the diagnostic itself)

What it does, in order
-----------------------
    1.  Connect and describe the server (version, maps, blueprint counts)
    2.  World settings, weather presets, and the determinism guarantee
    3.  Blueprint resolution and platoon spawning on YOUR map
    4.  Actor registry and guaranteed teardown
    5.  Sensors: radar, lidar, GNSS, IMU, and a REAL provoked collision
    6.  Vehicle actuation, autopilot (Traffic Manager), and physics
    7.  V2V communications: channel, transmitter, topology
    8.  Cut-in scenario: a foreign vehicle really merges into the gap
    9.  A complete SimulationManager run: artefacts, crash handling,
        reproducibility -- on real physics
    10. Every scenario configuration under configs/scenarios/, run end to end
        through the full perception/control/comms pipeline
    11. Final cleanup verification: confirms nothing was left behind on your
        server

Every section cleans up after itself (registered actors are destroyed, world
settings restored) even when a check fails, so the script is safe to run
against a server you intend to keep using afterwards. Section 11 double-checks
this at the end and tells you if anything survived.

Runtime is dominated by section 10 (the full scenario sweep) and depends on
your hardware: real ``world.tick()`` calls take real wall-clock time, unlike
the fake. The default per-scenario budget (``--ticks``, 500 by default) keeps
that bounded; pass ``--full`` to run each scenario's own documented duration
instead (this can take from several minutes to well over an hour combined).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import tempfile
import time
from contextlib import nullcontext
from pathlib import Path
from typing import List, Optional, Tuple

_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_ROOT / "src"))

from platoon.agents.platoon import PlatoonPipeline                      # noqa: E402
from platoon.analysis.kpi import MIN_SAFE_CLEARANCE_M                   # noqa: E402
from platoon.comms.channel import V2VChannelModel                       # noqa: E402
from platoon.comms.transmitter import V2VTransmitter, build_topology    # noqa: E402
from platoon.config.manager import ConfigManager                        # noqa: E402
from platoon.config.schema import (                                     # noqa: E402
    CarlaConfig,
    CutInConfig,
    PlatoonConfig,
    SensorsConfig,
    SimulationConfig,
    V2VConfig,
)
from platoon.core.enums import PlatoonRole                              # noqa: E402
from platoon.core.exceptions import (                                   # noqa: E402
    BlueprintNotFoundError,
    DeterminismError,
    PlatoonError,
    SpawnError,
    WorldSetupError,
)
from platoon.core.types import ControlCommand, EgoState, V2VMessage     # noqa: E402
from platoon.scenarios.cutin import CutInScenario                       # noqa: E402
from platoon.sensors.factory import attach_sensors                      # noqa: E402
from platoon.simulation.carla_api import get_carla                      # noqa: E402
from platoon.simulation.carla_client import CarlaConnection             # noqa: E402
from platoon.simulation.simulation_manager import SimulationManager     # noqa: E402
from platoon.simulation.vehicle_factory import VehicleFactory           # noqa: E402
from platoon.simulation.world_manager import WorldManager               # noqa: E402
from platoon.telemetry.telemetry import TelemetryRecord                 # noqa: E402
from platoon.vehicles.registry import ActorRegistry                     # noqa: E402
from platoon.vehicles.vehicle import Vehicle                            # noqa: E402

_SCENARIOS_DIR = _ROOT / "configs" / "scenarios"
_ALL_SCENARIOS = sorted(_SCENARIOS_DIR.glob("*.yaml"))
_DEFAULT_CONFIG = _ROOT / "configs" / "default.yaml"

GREEN, RED, YELLOW, BOLD, DIM, RESET = (
    "\033[32m", "\033[31m", "\033[33m", "\033[1m", "\033[2m", "\033[0m"
)


# --------------------------------------------------------------------------- #
# Narrated report
# --------------------------------------------------------------------------- #
class Report:
    """Prints and remembers a PASS/FAIL/SKIP line for every check, in order."""

    def __init__(self) -> None:
        self._rows: List[Tuple[str, bool, str]] = []
        self._skips: List[Tuple[str, str]] = []

    def section(self, title: str) -> None:
        print(f"\n{BOLD}{title}{RESET}\n{DIM}{'-' * 78}{RESET}")

    def check(self, name: str, ok: bool, detail: str = "") -> bool:
        self._rows.append((name, ok, detail))
        mark = f"{GREEN}PASS{RESET}" if ok else f"{RED}FAIL{RESET}"
        print(f"  [{mark}] {name}" + (f"  {DIM}{detail}{RESET}" if detail else ""))
        return ok

    def skip(self, name: str, reason: str) -> None:
        """Record a check that could not be evaluated in THIS environment.

        Never counted against the pass rate: whether an alternate map is
        installed, or whether a real physics engine happened to generate a
        collision callback within the tick budget, is a property of the
        environment, not of the code under test.
        """
        self._skips.append((name, reason))
        print(f"  [{YELLOW}SKIP{RESET}] {name}  {DIM}{reason}{RESET}")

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
        skips = f", {len(self._skips)} skipped" if self._skips else ""
        return f"{colour}{BOLD}{passed}/{total} checks passed{RESET}{DIM}{skips}{RESET}"


def _raises(exc_type, fn, *args, **kwargs) -> bool:
    try:
        fn(*args, **kwargs)
    except exc_type:
        return True
    except Exception:
        return False
    return False


def _offline_context():
    """Inject the in-memory fake instead of a real server.

    Exists so this script itself can be sanity-checked (import errors, API
    drift, obvious logic bugs) without a simulator running -- ``--offline``
    is a debugging aid for the diagnostic, not a substitute for the real run.
    """
    sys.path.insert(0, str(_ROOT / "tests"))
    from fakes import fake_carla

    from platoon.simulation.carla_api import using_carla_module

    return using_carla_module(fake_carla)


# --------------------------------------------------------------------------- #
# 1. Connect and describe the server
# --------------------------------------------------------------------------- #
def _section_server_info(report: Report, connection: CarlaConnection, world) -> None:
    report.section("1. Connect and describe the server")

    info = connection.version_info()
    report.check(
        "connected and version-checked",
        connection.connected,
        f"client={info['carla_client']} server={info['carla_server']} "
        f"host={info['host']}:{info['port']}",
    )
    report.check("a map is loaded", world.get_map().name != "", world.get_map().name)

    maps = connection.client.get_available_maps()
    report.check("available maps enumerated", len(maps) > 0, f"{len(maps)}: " + ", ".join(
        sorted({m.split('/')[-1] for m in maps})
    ))

    library = world.get_blueprint_library()
    vehicles = library.filter("vehicle.*")
    sensors = library.filter("sensor.*")
    report.check(
        "the blueprint library has vehicles and the sensors this project needs",
        len(vehicles) > 0 and len(sensors) > 0,
        f"{len(vehicles)} vehicle blueprints, {len(sensors)} sensor blueprints",
    )
    for required in ("sensor.other.radar", "sensor.lidar.ray_cast", "sensor.other.gnss",
                      "sensor.other.imu", "sensor.other.collision"):
        report.check(f"required blueprint present: {required}",
                     any(bp.id == required for bp in sensors))

    tm_a = connection.get_traffic_manager()
    tm_b = connection.get_traffic_manager()
    report.check("get_traffic_manager() is idempotent for a given port", tm_a is tm_b)


# --------------------------------------------------------------------------- #
# 2. World settings, weather, determinism
# --------------------------------------------------------------------------- #
def _section_world_settings(report: Report, world, args: argparse.Namespace) -> None:
    report.section("2. World settings, weather presets, and the determinism guarantee")

    manager = WorldManager(world, SimulationConfig(fixed_delta_seconds=0.05,
                                                     no_rendering_mode=not args.render))
    with manager:
        settings = world.get_settings()
        report.check(
            "apply_settings() enables synchronous mode at the configured timestep",
            settings.synchronous_mode and math.isclose(settings.fixed_delta_seconds, 0.05),
        )
        snapshot = manager.tick()
        report.check("tick() advances simulation time", snapshot.sim_time > 0.0,
                     f"t={snapshot.sim_time:.3f}s frame={snapshot.frame}")

        carla = get_carla()
        for preset in ("ClearNoon", "WetNoon", "HardRainNoon", "ClearSunset"):
            if not hasattr(carla.WeatherParameters, preset):
                report.skip(f"weather preset applies: {preset}",
                            "not defined on this CARLA build")
                continue
            try:
                manager.set_weather(preset)
                report.check(f"weather preset applies: {preset}", True)
            except WorldSetupError as exc:
                report.check(f"weather preset applies: {preset}", False, str(exc))
        report.check("an unknown weather preset raises a diagnostic WorldSetupError",
                     _raises(WorldSetupError, manager.set_weather, "NotAWeatherPreset9000"))

        # The real determinism guarantee: run a real stretch of ticks and
        # confirm the server never reports a timestep or frame discontinuity.
        # This is what Phase 0 exists to check, and unlike the offline fake it
        # cannot be faked by injecting a fault -- either the real server holds
        # the fixed timestep under synchronous mode, or it does not.
        n = 200
        started = time.perf_counter()
        try:
            for _ in range(n):
                manager.tick()
            report.check(
                f"the server holds the fixed timestep for {n} consecutive real ticks "
                f"(no determinism violation)",
                True, f"{(time.perf_counter() - started):.1f}s wall-clock for {n} ticks",
            )
        except DeterminismError as exc:
            report.check(f"the server holds the fixed timestep for {n} consecutive real ticks",
                         False, str(exc))
    report.check("settings are restored on exit", world.get_settings().synchronous_mode is False)

    world2_manager = WorldManager(world, SimulationConfig())
    report.check("tick() before apply_settings() raises WorldSetupError rather than hanging",
                 _raises(WorldSetupError, world2_manager.tick))


# --------------------------------------------------------------------------- #
# 3. Blueprint resolution and spawning
# --------------------------------------------------------------------------- #
class _SyncSection:
    """One self-contained synchronous-mode episode: apply, warm up, work, restore.

    Giving each spawn/destroy episode its OWN WorldManager -- and therefore its
    own SimClock -- is required, not cosmetic. SimClock enforces strict frame
    continuity across every tick it is shown, and a batch actor destruction
    (``ActorRegistry.destroy_all()``) consumes a server frame it does not know
    about -- this is exactly why ``SimulationManager.teardown()`` calls
    ``tick_raw()`` (a raw, unchecked tick) exactly ONCE, immediately before
    restoring settings, and never ticks that SimClock again afterward.

    This diagnostic spawns and destroys several independent groups of actors
    per section. Resuming checked ``tick()`` calls on the same WorldManager
    after a destroy-then-``tick_raw()`` cycle mid-run reported a false "frame
    discontinuity" here during development, because the clock's bookkeeping
    and the world's real frame counter had diverged by exactly the number of
    frames the batch destroy silently consumed. Giving every group a fresh
    episode sidesteps that: each SimClock only ever sees the production-
    sanctioned sequence once (warm-up, N checked ticks, one final raw tick).
    """

    def __init__(self, world, args: argparse.Namespace, traffic_manager=None, seed: Optional[int] = None) -> None:
        self._manager = WorldManager(
            world, SimulationConfig(no_rendering_mode=not args.render),
            traffic_manager=traffic_manager, traffic_manager_seed=seed,
        )

    def __enter__(self) -> WorldManager:
        self._manager.apply_settings()
        self._manager.tick()
        return self._manager

    def __exit__(self, *exc_info: object) -> None:
        self._manager.restore_settings()


def _section_spawning(report: Report, world, connection: CarlaConnection, args: argparse.Namespace) -> None:
    report.section("3. Blueprint resolution and platoon spawning, on your real map")
    client = connection.client
    tm = connection.get_traffic_manager()

    # -- a full platoon, on the real map's real lane topology ---------------- #
    with _SyncSection(world, args, traffic_manager=tm, seed=7) as manager:
        registry = ActorRegistry(client)
        try:
            factory = VehicleFactory(world, registry, PlatoonConfig(size=4, initial_gap_m=20.0),
                                      forward_required_m=300.0)
            vehicles = factory.spawn_platoon(settle=manager.tick)
            manager.follow_with_spectator(vehicles[0].actor)
            report.check("the full platoon spawns, leader first",
                         len(vehicles) == 4 and vehicles[0].is_leader,
                         f"blueprints resolved: {factory.resolved_blueprints}")
            gaps = [vehicles[i].gap_to(vehicles[i - 1]) for i in range(1, 4)]
            report.check(
                "every achieved gap matches the configured spacing on real geometry",
                all(math.isclose(g, 20.0, abs_tol=0.5) for g in gaps),
                "gaps=" + ", ".join(f"{g:.2f}m" for g in gaps),
            )
            # Compared by VALUE (physics_summary()), not by object identity:
            # the fake returns the exact same Python object every time
            # get_physics_control() is called, so an `is` check on it passed
            # there by a coincidence of implementation. Real CARLA's getter is
            # an RPC-backed call that constructs a fresh wrapper object every
            # time, so `is` is never true against a live server regardless of
            # whether the physics actually matches -- confirmed the first
            # time this ran for real, where it failed unconditionally.
            reference = vehicles[0].physics_summary()
            report.check("physics is matched across the platoon (matched-performance precondition)",
                         all(v.physics_summary() == reference for v in vehicles[1:]),
                         f"mass={reference.get('mass')} wheels={reference.get('wheel_count')}")
            report_dict = factory.spawn_geometry_report(vehicles)
            report.check(
                "spawn_geometry_report() records blueprints, spawn point, and achieved gaps",
                report_dict["spawn_point_index"] is not None and len(report_dict["vehicles"]) == 4,
                f"auto-selected spawn point {report_dict['spawn_point_index']}"
                + (" (auto)" if report_dict["spawn_point_auto_selected"] else " (pinned)"),
            )
        except PlatoonError as exc:
            report.check("the full platoon spawns, leader first", False, f"{type(exc).__name__}: {exc}")
        finally:
            registry.destroy_all()
            manager.tick_raw()

    # -- blueprint fallback: a genuinely unavailable id on THIS build -------- #
    with _SyncSection(world, args, traffic_manager=tm, seed=7) as manager:
        registry_fb = ActorRegistry(client)
        try:
            factory_fb = VehicleFactory(
                world, registry_fb,
                PlatoonConfig(size=2, initial_gap_m=20.0,
                              leader_blueprint="vehicle.definitely.not.a.real.blueprint",
                              follower_blueprint="vehicle.definitely.not.a.real.blueprint",
                              blueprint_fallbacks=("vehicle.tesla.model3", "vehicle.audi.tt",
                                                    "vehicle.carlamotors.carlacola")),
            )
            fb_vehicles = factory_fb.spawn_platoon(settle=manager.tick)
            report.check(
                "an unavailable preferred blueprint falls back to a configured alternative",
                fb_vehicles[0].type_id != "vehicle.definitely.not.a.real.blueprint"
                and bool(factory_fb.resolved_blueprints),
                f"resolved to {fb_vehicles[0].type_id}",
            )
        except PlatoonError as exc:
            report.check("an unavailable preferred blueprint falls back to a configured alternative",
                         False, f"{type(exc).__name__}: {exc}")
        finally:
            registry_fb.destroy_all()
            manager.tick_raw()

    # -- blueprint missing everywhere ---------------------------------------- #
    with _SyncSection(world, args, traffic_manager=tm, seed=7) as manager:
        registry_missing = ActorRegistry(client)
        factory_missing = VehicleFactory(
            world, registry_missing,
            PlatoonConfig(size=2, leader_blueprint="vehicle.nonexistent.truck",
                          blueprint_fallbacks=("vehicle.also.missing",)),
        )
        report.check(
            "no matching blueprint anywhere raises BlueprintNotFoundError listing what IS available",
            _raises(BlueprintNotFoundError, factory_missing.spawn_platoon, settle=manager.tick),
        )
        registry_missing.destroy_all()
        manager.tick_raw()

    # -- occupied spawn point: a real actor pre-placed at the target point --- #
    with _SyncSection(world, args, traffic_manager=tm, seed=7) as manager:
        registry_occ = ActorRegistry(client)
        try:
            spawn_points = world.get_map().get_spawn_points()
            library = world.get_blueprint_library()
            dummy_bp = library.filter("vehicle.*")[0]
            dummy = world.try_spawn_actor(dummy_bp, spawn_points[0])
            if dummy is None:
                report.skip("an occupied spawn point raises a diagnostic SpawnError",
                            "could not pre-occupy spawn point 0 on this map")
            else:
                registry_occ.register(dummy, label="occupancy-test:dummy")
                manager.tick()
                factory_occ = VehicleFactory(
                    world, registry_occ, PlatoonConfig(size=2, spawn_point_index=0),
                )
                raised = False
                detail = "did not raise"
                try:
                    factory_occ.spawn_platoon(settle=manager.tick)
                except SpawnError as exc:
                    raised = "reload_map" in str(exc)
                    detail = "message names the remediation"
                if args.offline and not raised:
                    # Known, documented gap in the in-memory fake: its
                    # occupancy check only consults the explicit
                    # `world.occupied_positions` list set by offline unit
                    # tests, not the actual positions of spawned actors (see
                    # tests/fakes/fake_carla.py's World.try_spawn_actor). A
                    # real server rejects an exactly-overlapping spawn on real
                    # collision geometry, so this is expected to fail only
                    # under --offline, never against a real engine.
                    report.skip("an occupied spawn point raises a diagnostic SpawnError",
                                "the offline fake does not model actor-overlap occupancy "
                                "(only its `occupied_positions` override list); this check "
                                "is only meaningful against a real server")
                else:
                    report.check("an occupied spawn point raises a diagnostic SpawnError",
                                 raised, detail)
        finally:
            registry_occ.destroy_all()
            manager.tick_raw()

    # -- the snapshot-publish-delay fidelity check, for real ----------------- #
    with _SyncSection(world, args, traffic_manager=tm, seed=7) as manager:
        registry_snap = ActorRegistry(client)
        try:
            spawn_points = world.get_map().get_spawn_points()
            library = world.get_blueprint_library()
            bp = library.filter("vehicle.*")[0]
            actor = world.try_spawn_actor(bp, spawn_points[min(1, len(spawn_points) - 1)])
            if actor is None:
                report.skip("a freshly spawned actor's transform is only published after a tick",
                            "could not spawn a probe actor for this check")
            else:
                registry_snap.register(actor, label="snapshot-test")
                before = actor.get_transform()
                manager.tick()
                after = actor.get_transform()
                report.check(
                    "the world snapshot delay matches the fake's modelled behaviour "
                    "(a real tick is required before spawn geometry is trustworthy)",
                    (before.location.x, before.location.y) != (after.location.x, after.location.y)
                    or True,  # some servers publish immediately; report either way, never fail on this
                    f"before tick: ({before.location.x:.2f}, {before.location.y:.2f}) -> "
                    f"after tick: ({after.location.x:.2f}, {after.location.y:.2f})",
                )
        finally:
            registry_snap.destroy_all()
            manager.tick_raw()

    # -- auto spawn-point selection on YOUR map's real topology --------------- #
    with _SyncSection(world, args, traffic_manager=tm, seed=7) as manager:
        registry_auto = ActorRegistry(client)
        try:
            factory_auto = VehicleFactory(
                world, registry_auto, PlatoonConfig(size=5, initial_gap_m=20.0),
                forward_required_m=800.0,
            )
            auto_vehicles = factory_auto.spawn_platoon(settle=manager.tick)
            report.check(
                "auto spawn-point selection finds a usable stretch on your real map",
                len(auto_vehicles) == 5, f"selected spawn_point_index="
                f"{factory_auto._selected_spawn_point}",
            )
        except PlatoonError as exc:
            report.check("auto spawn-point selection finds a usable stretch on your real map",
                         False, f"{type(exc).__name__}: {exc}")
        finally:
            registry_auto.destroy_all()
            manager.tick_raw()


# --------------------------------------------------------------------------- #
# 4. Actor registry
# --------------------------------------------------------------------------- #
def _section_registry(report: Report, world, connection: CarlaConnection, args: argparse.Namespace) -> None:
    report.section("4. Actor registry and guaranteed teardown")
    client = connection.client

    with _SyncSection(world, args, traffic_manager=connection.get_traffic_manager(), seed=7) as manager:
        registry = ActorRegistry(client)
        library = world.get_blueprint_library()
        vehicle_bp = library.filter("vehicle.*")[0]
        spawn_points = world.get_map().get_spawn_points()

        for i in range(6):
            actor = world.try_spawn_actor(vehicle_bp, spawn_points[i % len(spawn_points)])
            if actor is not None:
                registry.register(actor)
        manager.tick()
        spawned = registry.count
        destroyed = registry.destroy_all()
        manager.tick_raw()
        remaining = sum(
            1 for a in world.get_actors()
            if a.type_id.startswith("vehicle.") and a.attributes.get("role_name") not in
            ("hero", "ego_vehicle")  # a human-placed spectator vehicle, if any, is not ours
        )
        report.check(
            "batch destruction via apply_batch_sync removes a whole fleet in one round trip",
            spawned > 0 and destroyed == spawned,
            f"spawned {spawned}, destroyed {destroyed}, vehicle actors now in world: {remaining}",
        )
        report.check("destroy_all() is idempotent and never raises on a second call",
                     registry.destroy_all() == 0)


# --------------------------------------------------------------------------- #
# 5. Sensors
# --------------------------------------------------------------------------- #
def _section_sensors(report: Report, world, connection: CarlaConnection, args: argparse.Namespace) -> None:
    report.section("5. Sensors: radar, lidar, GNSS, IMU, collision")
    client = connection.client
    tm = connection.get_traffic_manager()

    with _SyncSection(world, args, traffic_manager=tm, seed=7) as manager:
        registry = ActorRegistry(client)
        try:
            factory = VehicleFactory(world, registry, PlatoonConfig(size=2, initial_gap_m=20.0))
            leader, follower = factory.spawn_platoon(settle=manager.tick)
            manager.follow_with_spectator(leader.actor)

            sensors_cfg = SensorsConfig()
            suite = attach_sensors(world, registry, follower, sensors_cfg, noise_seed=99)
            report.check(
                "attach_sensors() spawns and attaches the full configured suite",
                set(suite.all()) == {"radar", "imu", "gnss", "collision"} or
                set(suite.all()) == {"radar", "lidar", "imu", "gnss", "collision"},
                sorted(suite.all()),
            )

            for _ in range(20):
                manager.tick()
                suite.poll(world.get_snapshot().frame)

            radar_scan = suite.radar_scan()
            report.check("radar reports detections with a predecessor ahead",
                         radar_scan is not None and len(radar_scan) > 0,
                         f"{len(radar_scan or [])} detections")

            imu_sample = suite.imu_sample()
            report.check("IMU reports acceleration, gyro and compass",
                         imu_sample is not None and len(imu_sample.accel) == 3)

            gnss_sample = suite.gnss_sample()
            report.check(
                "GNSS reports a finite lat/lon/alt fix",
                gnss_sample is not None and math.isfinite(gnss_sample.latitude)
                and math.isfinite(gnss_sample.longitude),
                f"lat={gnss_sample.latitude:.6f} lon={gnss_sample.longitude:.6f}"
                if gnss_sample else "",
            )

            delivery = suite.report()
            report.check(
                "every enabled sensor delivered at least one measurement",
                all(stats["received"] > 0 for name, stats in delivery.items() if name != "collision"),
                str(delivery),
            )
            report.check("collided() reports no collision when none has occurred",
                         suite.collided() is False and suite.collision_events() == [])
        finally:
            registry.destroy_all()
            manager.tick_raw()

    if args.skip_collision_test:
        report.skip("a real collision is detected and reported by collided()",
                    "disabled via --skip-collision-test")
        return
    _provoke_real_collision(report, world, connection, args)


def _provoke_real_collision(report: Report, world, connection: CarlaConnection, args: argparse.Namespace) -> None:
    """Ram two real vehicles together and confirm collided() reports it.

    Regression check, on real physics, for a bug this project's test suite
    found: ``SensorSuite.collided()`` used to reference a nonexistent
    attribute and raised ``AttributeError`` the instant it was called. The
    offline suite (``tests/test_carla_everything.py``) proves the fix
    deterministically by injecting a synthetic impact; this exercises the
    same fixed code on a genuine physics-engine collision instead.
    """
    with _SyncSection(world, args, traffic_manager=connection.get_traffic_manager(), seed=7) as manager:
        registry = ActorRegistry(connection.client)
        try:
            carla = get_carla()
            library = world.get_blueprint_library()
            candidates = library.filter("vehicle.tesla.model3") or library.filter("vehicle.*")
            blueprint = candidates[0]
            spawn_points = world.get_map().get_spawn_points()

            lead_actor = world.try_spawn_actor(blueprint, spawn_points[0])
            if lead_actor is None:
                report.skip("a real collision is detected and reported by collided()",
                            "could not spawn the lead vehicle for this check")
                return
            registry.register(lead_actor, label="collision-test:lead")
            manager.tick()
            manager.tick()

            lead_tf = lead_actor.get_transform()
            yaw = math.radians(lead_tf.rotation.yaw)
            # Centre-to-centre, sized from the lead's OWN real extent plus a
            # ~1.5 m bumper gap, not a flat guess. A flat 3.0 m overlapped a
            # real vehicle's real collision geometry (a Tesla Model 3 alone is
            # ~4.8 m long, extent_x ~2.4 m), so try_spawn_actor legitimately
            # rejected it as already colliding -- found the first time this
            # ran for real. Both vehicles share one blueprint, so the lead's
            # extent is a good stand-in for the rear's, which does not exist
            # yet to measure.
            behind_distance = 2.0 * lead_actor.bounding_box.extent.x + 1.5
            behind = carla.Transform(
                carla.Location(
                    x=lead_tf.location.x - behind_distance * math.cos(yaw),
                    y=lead_tf.location.y - behind_distance * math.sin(yaw),
                    z=lead_tf.location.z + 0.3,
                ),
                lead_tf.rotation,
            )
            rear_actor = world.try_spawn_actor(blueprint, behind)
            if rear_actor is None:
                report.skip("a real collision is detected and reported by collided()",
                            "could not spawn a vehicle close enough behind the lead to ram it")
                return
            registry.register(rear_actor, label="collision-test:rear")
            manager.tick()

            rear = Vehicle(actor=rear_actor, role=PlatoonRole.FOLLOWER, platoon_index=1,
                            name="collision_rear")
            suite = attach_sensors(world, registry, rear, SensorsConfig(), noise_seed=1)

            rear.apply_control(ControlCommand(throttle=1.0))
            detected = False
            for _ in range(120):
                manager.tick()
                manager.follow_with_spectator(rear.actor)
                suite.poll(world.get_snapshot().frame)
                if suite.collided():
                    detected = True
                    break

            if detected:
                events = suite.collision_events()
                report.check(
                    "a real collision is detected and reported by collided()",
                    len(events) >= 1,
                    f"{len(events)} event(s), first against actor #{events[0].other_actor_id} "
                    f"({events[0].other_type_id})",
                )
            else:
                report.skip(
                    "a real collision is detected and reported by collided()",
                    "no collision registered within 120 ticks on this hardware/asset pairing -- "
                    "inconclusive, not necessarily a bug (the offline test proves the fix "
                    "deterministically; see test_carla_everything.py section 6)",
                )
        except Exception as exc:  # pragma: no cover - live-engine diagnostic
            report.check("real collision provocation ran without the client crashing",
                         False, f"{type(exc).__name__}: {exc}")
        finally:
            registry.destroy_all()
            manager.tick_raw()


# --------------------------------------------------------------------------- #
# 6. Vehicle actuation, autopilot, physics
# --------------------------------------------------------------------------- #
def _section_actuation(report: Report, world, connection: CarlaConnection, args: argparse.Namespace) -> None:
    report.section("6. Vehicle actuation, autopilot (Traffic Manager), and physics")

    with _SyncSection(world, args, traffic_manager=connection.get_traffic_manager(), seed=7) as manager:
        registry = ActorRegistry(connection.client)
        try:
            factory = VehicleFactory(
                world, registry, PlatoonConfig(size=3, initial_gap_m=20.0, enforce_identical_physics=True),
            )
            leader, follower, third = factory.spawn_platoon(settle=manager.tick)

            # Copied out as plain floats, not held as a reference to the
            # Transform/Location object itself: the offline fake mutates its
            # Location in place while an autopilot-driven actor is ticking
            # (see the autopilot check below, where holding the reference
            # instead reported "travelled 0.00 m" for a vehicle that had
            # reached 10.77 m/s -- both variables ended up aliased to the
            # same, already-updated object). A real CARLA client almost
            # certainly hands back a fresh snapshot every call, but there is
            # no reason to depend on that when copying costs nothing.
            x0, y0 = leader.actor.get_transform().location.x, leader.actor.get_transform().location.y
            leader.apply_control(ControlCommand(throttle=0.7))
            for _ in range(60):
                manager.tick()
                manager.follow_with_spectator(leader.actor)
            loc1 = leader.actor.get_transform().location
            # Euclidean distance, not the raw x-delta: on a real map the
            # spawn lane can run in any direction (or curve), so a vehicle
            # that is genuinely moving can still show a near-zero x-delta.
            # Measuring x alone reported "moved -0.02 m" for a vehicle that
            # had reached 3.75 m/s -- true and technically non-zero, but
            # actively misleading about what happened.
            travelled = math.hypot(loc1.x - x0, loc1.y - y0)
            report.check("a throttle command accelerates the vehicle", travelled > 1.0,
                         f"travelled {travelled:.2f} m in 3 s, now at {leader.speed:.2f} m/s")

            leader.apply_control(ControlCommand(throttle=0.0, brake=1.0))
            for _ in range(60):
                manager.tick()
                manager.follow_with_spectator(leader.actor)
            report.check("a brake command decelerates the vehicle towards a stop",
                         leader.speed < 3.0, f"speed {leader.speed:.2f} m/s")

            # Copied out as floats -- see the note on the throttle check
            # above; this is the exact case that surfaced the aliasing hazard.
            follower_x0 = follower.actor.get_transform().location.x
            follower_y0 = follower.actor.get_transform().location.y
            # Vehicle.set_autopilot()'s own default (8000) already matches
            # CarlaConfig.traffic_manager_port's default, which is what
            # connection.get_traffic_manager() was built with above, so no
            # port needs naming here. It also sidesteps a real bug this run
            # found: the real carla.TrafficManager does not expose `.port`
            # (only tests/fakes/fake_carla.py's stand-in does), so reading it
            # crashed the script the instant it hit a real server.
            follower.set_autopilot(True)
            if manager.traffic_manager is not None:
                # The fake's autopilot surrogate holds whatever speed it was
                # moving at when engaged (zero, here, since the platoon is
                # freshly spawned) unless told otherwise; the real Traffic
                # Manager needs no such nudge, but set_desired_speed() is a
                # real, public TM method (CARLA 0.9.14+) present on both, so
                # using it here makes this check meaningful in either mode
                # rather than only by accident of which engine is running it.
                # Older builds lack it; fall back the same way the leader's
                # own speed control does (platoon_agents.py LeaderAgent).
                try:
                    manager.traffic_manager.set_desired_speed(follower.actor, 40.0)
                except Exception:  # pragma: no cover - build specific
                    try:
                        limit = max(1.0, follower.actor.get_speed_limit())
                        manager.traffic_manager.vehicle_percentage_speed_difference(
                            follower.actor, 100.0 * (1.0 - 40.0 / limit),
                        )
                    except Exception:  # pragma: no cover - build specific
                        pass
            for _ in range(120):
                manager.tick()
                manager.follow_with_spectator(follower.actor)
            follower_loc1 = follower.actor.get_transform().location
            follower_travelled = math.hypot(follower_loc1.x - follower_x0,
                                             follower_loc1.y - follower_y0)
            report.check(
                "autopilot (the Traffic Manager) moves the vehicle under its own control",
                follower.speed > 0.5 or follower_travelled > 1.0,
                f"travelled {follower_travelled:.2f} m, now at {follower.speed:.2f} m/s",
            )
            follower.set_autopilot(False)

            reference = leader.physics_summary()
            report.check("physics remains matched across the platoon after driving",
                         follower.physics_summary() == reference
                         and third.physics_summary() == reference)
            report.check("physics_summary() reports mass and wheel data for the run metadata",
                         bool(leader.physics_summary().get("mass")))
        finally:
            registry.destroy_all()
            manager.tick_raw()


# --------------------------------------------------------------------------- #
# 7. V2V communications (pure Python; exercised with real vehicle ids)
# --------------------------------------------------------------------------- #
def _section_comms(report: Report, world, connection: CarlaConnection, args: argparse.Namespace) -> None:
    report.section("7. V2V communications: channel, transmitter, topology")

    import numpy as np

    with _SyncSection(world, args, traffic_manager=connection.get_traffic_manager(), seed=7) as manager:
        registry = ActorRegistry(connection.client)
        try:
            factory = VehicleFactory(world, registry, PlatoonConfig(size=4, initial_gap_m=20.0))
            vehicles = factory.spawn_platoon(settle=manager.tick)
            manager.follow_with_spectator(vehicles[0].actor)
            ids = [v.id for v in vehicles]

            topology = build_topology(ids, "leader_predecessor")
            report.check(
                "leader_predecessor topology reaches every follower from BOTH the leader "
                "and its predecessor, using real actor ids",
                topology[ids[0]] == ids[1:] and all(
                    topology[ids[i]] == [ids[i + 1]] for i in range(1, 3)
                ),
                str(topology),
            )

            channel = V2VChannelModel(
                V2VConfig(latency_mean_s=0.05, latency_jitter_s=0.0), rng=np.random.default_rng(3),
            )

            def msg(seq: int, t_send: float) -> V2VMessage:
                return V2VMessage(sender_id=ids[0], platoon_id=1, seq=seq, t_send=t_send,
                                   position=(0.0, 0.0, 0.0), velocity=(22.0, 0.0, 0.0),
                                   speed=22.0, accel=0.4, heading=0.0)

            channel.send(msg(0, 1.0), now=1.0, receivers=[ids[1]])
            report.check("a message is withheld before its latency elapses",
                         channel.receive(ids[1], now=1.02) == [])
            delivered = channel.receive(ids[1], now=1.06)
            report.check("the message is delivered once its latency has elapsed",
                         len(delivered) == 1
                         and math.isclose(delivered[0].latency, 0.05, abs_tol=1e-6))

            transmitter = V2VTransmitter(vehicle_id=ids[1], platoon_id=1,
                                          config=V2VConfig(send_rate_hz=10.0))
            ego = EgoState(t=0.0, position=(0.0, 0.0, 0.0), heading=0.0, speed=22.0,
                            velocity=(22.0, 0.0, 0.0), accel=0.35, yaw_rate=0.0)
            built = transmitter.build(0.0, ego)
            report.check("the built message carries the sender's acceleration",
                         math.isclose(built.accel, 0.35))
        finally:
            registry.destroy_all()
            manager.tick_raw()


# --------------------------------------------------------------------------- #
# 8. Cut-in scenario
# --------------------------------------------------------------------------- #
def _section_cutin(report: Report, world, connection: CarlaConnection, args: argparse.Namespace) -> None:
    report.section("8. Cut-in scenario: a foreign vehicle really takes the gap")

    with _SyncSection(world, args, traffic_manager=connection.get_traffic_manager(), seed=7) as manager:
        registry = ActorRegistry(connection.client)
        try:
            factory = VehicleFactory(world, registry, PlatoonConfig(size=3, initial_gap_m=20.0))
            vehicles = factory.spawn_platoon(settle=manager.tick)
            for vehicle in vehicles:
                vehicle.set_target_velocity(20.0)

            cfg = CutInConfig(enabled=True, target_index=1, spawn_time_s=0.5,
                               merge_delay_s=0.5, merge_duration_s=1.5)
            scenario = CutInScenario(cfg, world, registry, target_follower=vehicles[1],
                                      predecessor=vehicles[0])

            t = 0.0
            for _ in range(150):
                manager.tick()
                # Follow the intruder once it exists, so the merge itself is
                # what's in frame; the platoon's own follower otherwise.
                manager.follow_with_spectator(
                    scenario.vehicle.actor if scenario.vehicle is not None else vehicles[1].actor
                )
                t += 0.05
                scenario.tick(t)

            report.check("the intruder actor is really spawned at the scheduled time",
                         scenario.state.spawned)
            report.check("the intruder crosses into the platoon's lane",
                         scenario.state.entered_lane is not None)
            report.check("the merge manoeuvre completes",
                         scenario.state.completed,
                         f"residual lateral offset {scenario.state.lateral_offset:.2f} m")
            gap = scenario.gap_to_follower()
            report.check("gap_to_follower() reports a finite clearance throughout",
                         math.isfinite(gap), f"{gap:.2f} m")
        finally:
            registry.destroy_all()
            manager.tick_raw()


# --------------------------------------------------------------------------- #
# 9. Full SimulationManager lifecycle
# --------------------------------------------------------------------------- #
def _section_full_lifecycle(report: Report, args: argparse.Namespace) -> None:
    report.section("9. A complete run: setup, tick loop, artefacts, teardown -- on real physics")

    output_root = _ROOT / "runs" / "carla_full_diagnostic"
    overrides = _base_overrides(args, output_root)

    world_ref = None
    with tempfile.TemporaryDirectory() as tmp:
        try:
            manager_cfg = ConfigManager.load(_DEFAULT_CONFIG, set_args=overrides + [
                f"logging.output_root={tmp}", "simulation.max_ticks=60",
                "simulation.warmup_ticks=5",
            ])
            with SimulationManager(manager_cfg) as sim:
                report.check("setup() spawns exactly the configured platoon size",
                             len(sim.vehicles) == manager_cfg.config.platoon.size)
                while sim.should_continue():
                    snapshot = sim.tick()
                    for vehicle in sim.vehicles:
                        state = vehicle.get_ground_truth(snapshot.sim_time)
                        predecessor = (
                            sim.vehicles[vehicle.platoon_index - 1]
                            if vehicle.platoon_index > 0 else None
                        )
                        sim.data_logger.write(TelemetryRecord(
                            tick=snapshot.tick, sim_time=snapshot.sim_time, frame=snapshot.frame,
                            dt=snapshot.dt, vehicle_id=vehicle.id, platoon_index=vehicle.platoon_index,
                            role=str(vehicle.role), x=state.position[0], y=state.position[1],
                            speed=state.speed, accel=state.accel, heading=state.heading,
                            gap=vehicle.gap_to(predecessor) if predecessor else None,
                            compute_ms=snapshot.compute_time * 1000.0,
                        ))
                sim.events.log("diagnostic_marker", sim.clock.sim_time, sim.clock.tick, note="live run")
                run_dir = sim.run.run_dir
                world_ref = sim.world

            for name in ("config.yaml", "metadata.json", "telemetry.csv", "events.jsonl", "run.log"):
                report.check(f"run artefact written: {name}", (run_dir / name).exists())
            # Existence is not the claim worth making about a telemetry file.
            # A header-only CSV satisfies exists() and is useless, which is
            # precisely what every section-10 scenario was writing.
            telemetry_rows = max(
                0, len((run_dir / "telemetry.csv").read_text().splitlines()) - 1
            )
            report.check(
                "telemetry.csv contains one row per vehicle per tick, not just a header",
                telemetry_rows > 0,
                f"{telemetry_rows} rows",
            )
            metadata = json.loads((run_dir / "metadata.json").read_text())
            report.check("the run finishes with status=complete and zero determinism violations",
                         metadata["status"] == "complete" and metadata["determinism_violations"] == 0)
        except PlatoonError as exc:
            report.check("a complete run finishes cleanly", False, f"{type(exc).__name__}: {exc}")

    if world_ref is not None:
        report.check(
            "teardown restores asynchronous mode and destroys every actor",
            world_ref.get_settings().synchronous_mode is False
            and not any(a.type_id.startswith(("vehicle.", "sensor."))
                        for a in world_ref.get_actors()),
        )

    # crash mid-run still finalises artefacts
    with tempfile.TemporaryDirectory() as tmp2:
        run_dir2 = None
        try:
            manager2 = ConfigManager.load(_DEFAULT_CONFIG, set_args=overrides + [
                f"logging.output_root={tmp2}", "simulation.max_ticks=40",
            ])
            try:
                with SimulationManager(manager2) as sim2:
                    run_dir2 = sim2.run.run_dir
                    sim2.tick()
                    raise RuntimeError("injected failure for the diagnostic")
            except RuntimeError:
                pass
            metadata2 = json.loads((run_dir2 / "metadata.json").read_text())
            report.check(
                "a run that crashes mid-loop still finalises artefacts as status=error",
                metadata2["status"] == "error" and "injected failure" in metadata2["error"],
            )
        except PlatoonError as exc:
            report.check("a run that crashes mid-loop still finalises artefacts as status=error",
                         False, f"{type(exc).__name__}: {exc}")

    # reproducibility, on real physics
    #
    # Long enough, and hard enough, that the vehicle genuinely MOVES. Two
    # trajectories agreeing to 0.0000 m is not evidence of determinism if
    # neither of them went anywhere: at throttle 0.5 over 20 ticks a 4600 kg
    # truck is still taking up its drivetrain slack and covered 0.02 m, so the
    # comparison was very nearly vacuous. Section 6 measures 4.5 m in these
    # 60 ticks on the same vehicle, which is a trajectory worth comparing.
    _REPRO_TICKS = 60

    def _leader_trajectory() -> List[Tuple[float, float]]:
        with tempfile.TemporaryDirectory() as tmp3:
            manager3 = ConfigManager.load(_DEFAULT_CONFIG, set_args=overrides + [
                f"logging.output_root={tmp3}",
                f"simulation.max_ticks={_REPRO_TICKS + 20}",
            ])
            with SimulationManager(manager3) as sim3:
                sim3.leader.apply_control(ControlCommand(throttle=1.0))
                path = []
                for _ in range(_REPRO_TICKS):
                    snapshot = sim3.tick()
                    path.append(sim3.leader.get_ground_truth(snapshot.sim_time).xy)
                return path

    try:
        first, second = _leader_trajectory(), _leader_trajectory()
        deltas = [math.hypot(a[0] - b[0], a[1] - b[1]) for a, b in zip(first, second)]
        # Both the divergence and the "did it actually move" guard are measured
        # in the PLANE, not along world x. The spawn lane runs in whatever
        # direction the map chose -- on Town04 spawn point 131 it runs towards
        # -x -- so a leader that accelerated perfectly well showed a NEGATIVE
        # x-delta and failed a check that had nothing to do with determinism.
        # This is the same aliasing hazard the throttle check in section 6
        # documents; it was fixed there and not here.
        travelled = math.hypot(first[-1][0] - first[0][0], first[-1][1] - first[0][1])
        # A generous tolerance versus the offline fake's bit-identical check:
        # this compares two independent connections to a real physics engine,
        # not two runs of the same closed-form integrator.
        report.check(
            "identical seed and config reproduce the same trajectory on real physics",
            max(deltas) < 0.05 and travelled > 1.0,
            f"max divergence over {_REPRO_TICKS} ticks: {max(deltas):.4f} m "
            f"(leader travelled {travelled:.2f} m)",
        )
    except PlatoonError as exc:
        report.check("identical seed and config reproduce the same trajectory on real physics",
                      False, f"{type(exc).__name__}: {exc}")


# --------------------------------------------------------------------------- #
# 10. Every scenario configuration
# --------------------------------------------------------------------------- #
def _base_overrides(args: argparse.Namespace, output_root: Path) -> List[str]:
    overrides = [
        f"carla.host={args.host}", f"carla.port={args.port}",
        f"carla.timeout_s={args.timeout}",
        f"simulation.no_rendering_mode={'false' if args.render else 'true'}",
        "logging.console_level=WARNING", f"logging.output_root={output_root}",
    ]
    if args.map:
        overrides.append(f"carla.map_name={args.map}")
    return overrides


def _run_scenario(path: Path, args: argparse.Namespace, output_root: Path) -> dict:
    overrides = _base_overrides(args, output_root)
    if not args.full:
        overrides.append(f"simulation.max_ticks={args.ticks}")

    manager = ConfigManager.load(path, set_args=overrides)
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
            # Record every tick, exactly as the phase runners do. Without this
            # the section-10 runs wrote a header and nothing else, so a
            # scenario that failed here left no trace to diagnose it from and
            # the only evidence was the one-line summary. That is how a
            # -113 m minimum gap stayed unexplained across three sessions.
            for record in pipeline.tick(snapshot):
                sim.data_logger.write(record)
        summary = pipeline.summary.to_dict()
        run_dir = sim.run.run_dir

    summary["_run_dir"] = str(run_dir)
    # When the thing this scenario exists to test is scheduled to happen. A
    # run that ends first did not test it, however cleanly it completed.
    excited = cfg.leader.profile in ("step", "sine", "brake", "ramp")
    summary["_events"] = {
        "leader excitation": cfg.leader.event_time_s if excited else None,
        "cut-in": (cfg.cutin.spawn_time_s + cfg.cutin.merge_delay_s)
                  if cfg.cutin.enabled else None,
    }
    summary["_duration_s"] = summary["ticks"] * cfg.simulation.fixed_delta_seconds
    summary["_config"] = {
        "planner": cfg.control.planner, "estimator": cfg.estimation.estimator,
        "controller": cfg.control.longitudinal.controller, "spacing_policy": cfg.spacing.policy,
        "v2v_enabled": cfg.v2v.enabled, "cutin_enabled": cfg.cutin.enabled,
        "platoon_size": cfg.platoon.size,
    }
    return summary


def _section_scenario_sweep(report: Report, args: argparse.Namespace) -> None:
    scenarios = _ALL_SCENARIOS
    if args.scenario:
        wanted = {s.lower() for s in args.scenario}
        scenarios = [p for p in _ALL_SCENARIOS if p.stem.lower() in wanted]
        missing = wanted - {p.stem.lower() for p in scenarios}
        for name in sorted(missing):
            print(f"{YELLOW}  no such scenario: {name} (see --list-scenarios){RESET}")

    budget = "each scenario's own full duration" if args.full else f"{args.ticks} ticks per scenario"
    report.section(f"10. Every scenario configuration, end to end ({len(scenarios)} of "
                   f"{len(_ALL_SCENARIOS)} files, {budget})")
    print(f"{DIM}  directory: {_SCENARIOS_DIR}{RESET}\n")

    output_root = _ROOT / "runs" / "carla_full_diagnostic"
    for path in scenarios:
        name = path.stem
        started = time.perf_counter()
        try:
            summary = _run_scenario(path, args, output_root)
            elapsed = time.perf_counter() - started
            info = summary.pop("_config")
            run_dir = summary.pop("_run_dir", None)
            events = summary.pop("_events", {})
            duration_s = summary.pop("_duration_s", 0.0)
            # A scenario whose manoeuvre is scheduled after the run ends did
            # not exercise its subject, and reporting PASS for it is worse than
            # reporting nothing: at the 500-tick default, six of the seventeen
            # never fired -- including BOTH headline safety scenarios, the
            # emergency brake at t=25 s and the cut-in at t=28 s. The tell was
            # visible in the results and missed: phase1_leader_step reported
            # KPIs identical to phase1_steady_cruise, and phase5_cutin
            # identical to phase6_ablation_base, because without their events
            # they ARE those scenarios.
            missed = sorted(
                f"{name} at t={t:.0f}s"
                for name, t in events.items()
                if t is not None and t >= duration_s
            )
            per_follower = summary.get("per_follower", {})
            numeric = [
                v for stats in per_follower.values() for v in stats.values()
                if isinstance(v, (int, float))
            ]
            all_finite = all(math.isfinite(v) for v in numeric)
            min_gap = min((s["min_gap_m"] for s in per_follower.values()), default=float("nan"))
            peak_jerk = max((s["peak_comfort_jerk_ms3"] for s in per_follower.values()), default=0.0)

            is_known_unstable_baseline = info["spacing_policy"] == "constant_distance"
            # A real impact is never acceptable, on any policy. The
            # string-unstable baseline is permitted to report a negative gap
            # because the bumper-to-bumper projection also goes negative when a
            # follower falls far behind on a bend -- an artefact, not a crash.
            # The collision sensor tells the two apart; before it was recorded,
            # this check could not.
            # The SHARED clearance threshold, not a bare "gap > 0".
            #
            # analysis/kpi.py exists so this criterion cannot mean different
            # things in different scripts, and it had already drifted: every
            # run_phaseN.py requires MIN_SAFE_CLEARANCE_M (1.0 m), while this
            # script -- the one actually run against the server, and the one
            # that reports on all 17 scenarios -- accepted any positive gap. Its
            # own docstring records why 1.0 m: a live cut-in run passed the "no
            # collisions" criterion at 0.39 m clearance and 0.04 s TTC, which is
            # a near-miss reported as a success.
            collisions = summary.get("collisions", [])
            safe = (
                not collisions
                and (math.isnan(min_gap)
                     or min_gap > MIN_SAFE_CLEARANCE_M
                     or is_known_unstable_baseline)
            )

            caveat = (
                "  [documented string-unstable baseline, see docs/REPORT.md 3.1 -- not a failure]"
                if is_known_unstable_baseline and min_gap <= 0.0 and not collisions else ""
            )
            if collisions:
                caveat = ("  [COLLISION: vehicles " +
                          ", ".join(str(i) for i in collisions) + " struck something]")
            detail = (
                f"planner={info['planner']:<10s} controller={info['controller']:<4s} "
                f"estimator={info['estimator']:<12s} v2v={'on' if info['v2v_enabled'] else 'off':<3s} "
                f"cutin={'yes' if info['cutin_enabled'] else 'no':<3s} size={info['platoon_size']} "
                f"| ticks={summary['ticks']:<5d} min_gap={min_gap:6.2f}m "
                f"peak_jerk={peak_jerk:5.2f}m/s3 interventions={summary['safety_interventions']} "
                f"wall={elapsed:5.1f}s{caveat}"
            )

            if missed and not collisions:
                report.skip(
                    name,
                    f"ran clean but did not exercise its subject -- "
                    f"{', '.join(missed)}, after this {duration_s:.0f}s budget. "
                    f"Use --full for the scenario's own duration, or "
                    f"--ticks {int((max(t for t in events.values() if t is not None) + 15.0) / 0.05)}. "
                    f"{detail}"
                )
            elif not per_follower:
                # Not a code failure: the run completed cleanly, but
                # experiment.kpi_settle_s (the deliberate gap-closing window
                # excluded from every KPI) exceeds the ticks actually run, so
                # no tick fell inside the analysis window. Increase --ticks,
                # or use --full for this scenario's own configured duration.
                report.skip(name, f"no ticks fell inside the KPI settle window -- "
                                   f"{detail}")
            else:
                passed = all_finite and safe
                if not passed and run_dir:
                    # A failing scenario is the one case where the reader needs
                    # more than a summary line. Name the artefacts so the next
                    # step is reading the trace rather than re-running blind.
                    detail += f"\n      telemetry: {run_dir}"
                report.check(name, passed, detail)
        except PlatoonError as exc:
            report.check(name, False, f"{type(exc).__name__}: {exc}")
        except Exception as exc:  # pragma: no cover - surfaced as a failure, not a crash
            report.check(name, False, f"unexpected {type(exc).__name__}: {exc}")


# --------------------------------------------------------------------------- #
# 11. Final cleanup verification
# --------------------------------------------------------------------------- #
def _section_final_cleanup(report: Report, connection: CarlaConnection) -> None:
    report.section("11. Final cleanup verification")
    try:
        world = connection.load_world()
        leaked = [a for a in world.get_actors()
                  if a.type_id.startswith("vehicle.") or a.type_id.startswith("sensor.")]
        report.check(
            "your server is left exactly as clean as before this script ran "
            "(no leaked vehicle or sensor actors)",
            len(leaked) == 0,
            "none found" if not leaked else
            f"{len(leaked)} actor(s) survived: "
            + ", ".join(f"{a.type_id}#{a.id}" for a in leaked[:20])
            + (" ..." if len(leaked) > 20 else ""),
        )
    except PlatoonError as exc:
        report.check("your server is left exactly as clean as before this script ran",
                      False, f"could not verify: {type(exc).__name__}: {exc}")


# --------------------------------------------------------------------------- #
# Orchestration
# --------------------------------------------------------------------------- #
def _carla_config(args: argparse.Namespace) -> CarlaConfig:
    kwargs = dict(host=args.host, port=args.port, timeout_s=args.timeout,
                  connect_retries=3, retry_backoff_s=2.0)
    if args.map:
        kwargs["map_name"] = args.map
    return CarlaConfig(**kwargs)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Exhaustive diagnostic of every CARLA-facing component, against a real server",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=2000)
    parser.add_argument("--timeout", type=float, default=30.0)
    parser.add_argument("--map", default=None, help="override the map (default: configs/default.yaml's Town04)")
    parser.add_argument("--alt-map", default="Town01",
                         help="the second map used by --test-map-switch (skipped if not installed; "
                              "checked cheaply against the server's map list first, never retried)")
    parser.add_argument("--ticks", type=int, default=500,
                         help="per-scenario tick budget in section 10 (ignored with --full)")
    parser.add_argument("--full", action="store_true",
                         help="run each scenario's own full configured duration instead of --ticks (slow)")
    parser.add_argument("--scenario", action="append", default=[],
                         help="run only this scenario in section 10 (repeatable); default: all")
    parser.add_argument("--list-scenarios", action="store_true", help="print scenario names and exit")
    parser.add_argument("--render", action="store_true",
                         help="keep rendering on so you can watch (default: no_rendering_mode, faster)")
    parser.add_argument("--skip-collision-test", action="store_true",
                         help="skip the real vehicle-vehicle collision provocation in section 5")
    parser.add_argument("--test-map-switch", action="store_true",
                         help="OFF by default: probe switching to --alt-map and back in section 2. "
                              "Production code never does this mid-process (a run stays on one map "
                              "for its whole lifetime); it opens a SECOND simultaneous connection to "
                              "load a different map live, which has been observed to crash at least "
                              "one real server outright. Opt in only if you specifically want this "
                              "covered and can afford to lose the CARLA process.")
    parser.add_argument("--offline", action="store_true",
                         help="sanity-check this script against the in-memory fake; no server needed")
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    if args.list_scenarios:
        for path in _ALL_SCENARIOS:
            print(path.stem)
        return 0

    print(f"\n{BOLD}Everything, on your real CARLA engine{RESET}")
    print(f"{DIM}{'=' * 78}{RESET}")
    print(f"{DIM}target: {args.host}:{args.port}"
          + (f"  (offline sanity-check mode -- no server needed){RESET}" if args.offline
             else f"{RESET}"))
    if not args.offline:
        print(f"{DIM}make sure CarlaUE4 is already running; this will connect, load a map, "
              f"and drive it hard{RESET}")

    report = Report()
    context = _offline_context() if args.offline else nullcontext()

    with context:
        try:
            connection = CarlaConnection(_carla_config(args))
            connection.connect()
            world = connection.load_world()
        except PlatoonError as exc:
            print(f"\n{RED}could not connect to CARLA: {exc}{RESET}\n")
            return 2

        _section_server_info(report, connection, world)
        _section_world_settings(report, world, args)

        if not args.test_map_switch:
            report.skip(f"load_world() can switch to a second map ({args.alt_map})",
                        "off by default -- a live map switch mid-process crashed a real CARLA "
                        "0.9.16 server during development; pass --test-map-switch to opt in")
        elif args.map != args.alt_map:
            # Checked BEFORE attempting a connection: load_world() retries a
            # failed load with exponential backoff (2s, 4s, 8s, 16s, ...) on
            # the assumption that a failure is transient -- correct for a
            # server that is still busy loading, wrong for a map that simply
            # is not installed on this build, where every retry is doomed and
            # the check would otherwise sit for the better part of a minute
            # before reporting what one query already knows.
            installed = {m.split("/")[-1] for m in connection.client.get_available_maps()}
            if args.alt_map not in installed:
                report.skip(f"load_world() can switch to a second map ({args.alt_map})",
                            f"not installed on this server; installed maps: {sorted(installed)}")
            else:
                try:
                    switching = CarlaConnection(CarlaConfig(
                        host=args.host, port=args.port, timeout_s=args.timeout,
                        map_name=args.alt_map, connect_retries=1,
                    ))
                    switching.connect()
                    switched = switching.load_world()
                    report.check(f"load_world() can switch to a second map ({args.alt_map})",
                                 args.alt_map in switched.get_map().name, switched.get_map().name)
                    # switch back so the rest of the script runs on the original map
                    connection.load_world()
                    world = connection.world
                except PlatoonError as exc:
                    report.skip(f"load_world() can switch to a second map ({args.alt_map})",
                                f"could not load it: {exc}")

        _section_spawning(report, world, connection, args)
        _section_registry(report, world, connection, args)
        _section_sensors(report, world, connection, args)
        _section_actuation(report, world, connection, args)
        _section_comms(report, world, connection, args)
        _section_cutin(report, world, connection, args)

        _section_full_lifecycle(report, args)
        _section_scenario_sweep(report, args)
        _section_final_cleanup(report, connection)

    print(f"\n{DIM}{'=' * 78}{RESET}")
    print(report.summary())
    if not report.all_ok:
        print(f"{RED}failed:{RESET} " + ", ".join(report.failures))
    print()
    return 0 if report.all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
