"""End-to-end CARLA setup validation against the fake CARLA server."""

from __future__ import annotations

import csv
import json
import math
import tempfile
from pathlib import Path
from types import ModuleType
from typing import Optional

from conftest import DEFAULT_CONFIG  # noqa: F401
from conftest import *  # noqa: F401,F403

from fakes import fake_carla

import platoon.simulation.carla_api as carla_api_module
import platoon.simulation.simulation_manager as simulation_manager_module
from platoon.config.manager import ConfigManager
from platoon.core.enums import TerminationReason
from platoon.core.exceptions import (
    BlueprintNotFoundError,
    CarlaConnectionError,
    CarlaUnavailableError,
    CarlaVersionError,
    SimulationError,
    SpawnError,
)
from platoon.simulation.carla_api import (
    get_carla,
    is_carla_available,
    reset_carla_module,
    set_carla_module,
    using_carla_module,
)
from platoon.simulation.carla_client import CarlaConnection
from platoon.simulation.simulation_manager import SimulationManager
from platoon.simulation.vehicle_factory import VehicleFactory
from platoon.simulation.world_manager import WorldManager
from platoon.telemetry.telemetry import TelemetryRecord
from platoon.vehicles.registry import ActorRegistry



def _sync_world(**kwargs):
    """A fake world in SYNCHRONOUS mode, as production always uses."""
    world = fake_carla.World(**kwargs)
    settings = world.get_settings()
    settings.synchronous_mode = True
    settings.fixed_delta_seconds = 0.05
    world.apply_settings(settings)
    return world

def _raises(exc_type, fn, *args, **kwargs) -> bool:
    try:
        fn(*args, **kwargs)
    except exc_type:
        return True
    except Exception:
        return False
    return False


def _config(tmp: str, **overrides) -> ConfigManager:
    set_args = [f"logging.output_root={tmp}", "simulation.max_ticks=40",
                "simulation.warmup_ticks=5", "logging.console_level=CRITICAL"]
    set_args += [f"{k}={v}" for k, v in overrides.items()]
    return ConfigManager.load(DEFAULT_CONFIG, set_args=set_args)


# The injection seam itself
def test_missing_carla_raises_an_actionable_error():
    """The message must tell the user how to fix it, not just fail."""
    reset_carla_module()
    if is_carla_available():
        return  # a real CARLA is installed; nothing to assert
    try:
        get_carla()
        raise AssertionError("expected CarlaUnavailableError")
    except CarlaUnavailableError as exc:
        assert "README.md" in str(exc)


def test_injection_is_restored_on_exit():
    with using_carla_module(fake_carla):
        assert get_carla() is fake_carla
    reset_carla_module()


def test_connection_retries_then_succeeds():
    with using_carla_module(fake_carla):
        fake_carla.Client.fail_connections = 2
        try:
            connection = CarlaConnection(
                _config_carla(connect_retries=5, retry_backoff_s=0.0)
            )
            connection.connect()
            assert connection.connected
        finally:
            fake_carla.Client.fail_connections = 0


def test_connection_gives_up_with_a_diagnostic_error():
    with using_carla_module(fake_carla):
        fake_carla.Client.fail_connections = 10
        try:
            connection = CarlaConnection(
                _config_carla(connect_retries=2, retry_backoff_s=0.0)
            )
            try:
                connection.connect()
                raise AssertionError("expected CarlaConnectionError")
            except CarlaConnectionError as exc:
                assert "simulator running" in str(exc)
                assert isinstance(exc.__cause__, RuntimeError)
        finally:
            fake_carla.Client.fail_connections = 0


def test_same_map_is_reused_only_when_reload_is_disabled():
    with using_carla_module(fake_carla):
        reusing = CarlaConnection(_config_carla(reload_map=False))
        reusing.connect()
        original_world = reusing.client.get_world()
        assert reusing.load_world() is original_world

        reloading = CarlaConnection(_config_carla(reload_map=True))
        reloading.connect()
        original_world = reloading.client.get_world()
        assert reloading.load_world() is not original_world


def _config_carla(**overrides):
    from platoon.config.schema import CarlaConfig

    return CarlaConfig(**overrides)


# World settings lifecycle
def test_synchronous_mode_is_applied_and_always_restored():
    """A server left in synchronous mode hangs every subsequent client."""
    with using_carla_module(fake_carla):
        from platoon.config.schema import SimulationConfig

        # Starts ASYNCHRONOUS on purpose: this test verifies that WorldManager
        # applies synchronous mode and restores the original state afterwards.
        world = fake_carla.World()
        traffic_manager = fake_carla.TrafficManager()
        manager = WorldManager(
            world, SimulationConfig(fixed_delta_seconds=0.05),
            traffic_manager=traffic_manager, traffic_manager_seed=7,
        )

        with manager:
            settings = world.get_settings()
            assert settings.synchronous_mode is True
            assert math.isclose(settings.fixed_delta_seconds, 0.05)
            assert settings.substepping is True
            assert traffic_manager.synchronous is True
            assert traffic_manager.seed == 7
            assert traffic_manager.global_speed_difference == -25.0

        assert world.get_settings().synchronous_mode is False
        assert traffic_manager.synchronous is False


def test_settings_are_restored_even_when_the_body_raises():
    with using_carla_module(fake_carla):
        from platoon.config.schema import SimulationConfig

        # Asynchronous to begin with, for the same reason as above.
        world = fake_carla.World()
        manager = WorldManager(world, SimulationConfig())
        try:
            with manager:
                raise RuntimeError("simulated failure mid-run")
        except RuntimeError:
            pass
        assert world.get_settings().synchronous_mode is False


def test_failed_context_entry_restores_settings_weather_and_traffic_manager():
    with using_carla_module(fake_carla):
        from platoon.config.schema import SimulationConfig
        from platoon.core.exceptions import WorldSetupError

        world = fake_carla.World()
        world.set_weather(fake_carla.WeatherParameters.CloudyNoon)
        original_set_weather = world.set_weather

        def fail_clear_weather(weather):
            original_set_weather(weather)
            if weather == fake_carla.WeatherParameters.ClearNoon:
                raise RuntimeError("simulated weather setup failure")

        world.set_weather = fail_clear_weather
        traffic_manager = fake_carla.TrafficManager()
        manager = WorldManager(
            world, SimulationConfig(), traffic_manager=traffic_manager
        )

        try:
            with manager:
                raise AssertionError("context body must not run")
        except WorldSetupError as exc:
            assert "simulated weather setup failure" in str(exc)

        assert world.get_settings().synchronous_mode is False
        assert world.get_weather() == fake_carla.WeatherParameters.CloudyNoon
        assert traffic_manager.synchronous is False
        assert manager.settings_applied is False


def test_context_cleanup_failure_does_not_replace_the_body_error():
    with using_carla_module(fake_carla):
        from platoon.config.schema import SimulationConfig

        class FailingTrafficManager(fake_carla.TrafficManager):
            def set_synchronous_mode(self, enabled):
                if not enabled:
                    raise RuntimeError("simulated TM restore failure")
                super().set_synchronous_mode(enabled)

        world = fake_carla.World()
        manager = WorldManager(
            world, SimulationConfig(), traffic_manager=FailingTrafficManager()
        )
        try:
            with manager:
                raise ValueError("original run failure")
        except ValueError as exc:
            assert str(exc) == "original run failure"

        assert world.get_settings().synchronous_mode is False


def test_injected_frame_skip_is_detected():
    """Models a second client ticking the same server."""
    with using_carla_module(fake_carla):
        from platoon.config.schema import SimulationConfig
        from platoon.core.exceptions import DeterminismError

        world = _sync_world()
        world.inject_frame_skip_at = 3
        manager = WorldManager(world, SimulationConfig(strict_timestep_check=True))
        manager.apply_settings()
        try:
            for _ in range(6):
                manager.tick()
            raise AssertionError("expected DeterminismError")
        except DeterminismError as exc:
            assert "discontinuity" in str(exc)
        finally:
            manager.restore_settings()


# Spawning
def test_platoon_spawns_with_the_configured_gap():
    """The achieved gap must match the requested one despite unknown extents."""
    with using_carla_module(fake_carla):
        from platoon.config.schema import PlatoonConfig

        world = _sync_world()
        client = fake_carla.Client()
        registry = ActorRegistry(client)
        factory = VehicleFactory(
            world, registry, PlatoonConfig(size=4, initial_gap_m=20.0)
        )
        vehicles = factory.spawn_platoon()

        assert len(vehicles) == 4
        assert vehicles[0].is_leader
        assert [v.platoon_index for v in vehicles] == [0, 1, 2, 3]

        for i in range(1, 4):
            gap = vehicles[i].gap_to(vehicles[i - 1])
            assert math.isclose(gap, 20.0, abs_tol=0.1), f"follower {i}: gap {gap}"


def test_physics_is_matched_across_the_platoon():
    """Enforces the brief's matched-performance precondition."""
    with using_carla_module(fake_carla):
        from platoon.config.schema import PlatoonConfig

        world = _sync_world()
        registry = ActorRegistry(fake_carla.Client())
        factory = VehicleFactory(
            world, registry,
            PlatoonConfig(size=3, initial_gap_m=20.0, enforce_identical_physics=True),
        )
        vehicles = factory.spawn_platoon()
        reference = vehicles[0].get_physics_control()
        for vehicle in vehicles[1:]:
            assert vehicle.get_physics_control() is reference


def test_blueprint_fallback_is_used_when_the_preferred_asset_is_absent():
    """CARLA truck assets differ between builds; a hard-coded id is a trap."""
    with using_carla_module(fake_carla):
        from platoon.config.schema import PlatoonConfig

        world = _sync_world(
            available_blueprints=("vehicle.tesla.cybertruck",)
        )
        registry = ActorRegistry(fake_carla.Client())
        factory = VehicleFactory(
            world, registry,
            PlatoonConfig(
                size=2, initial_gap_m=20.0,
                leader_blueprint="vehicle.carlamotors.firetruck",
                follower_blueprint="vehicle.carlamotors.firetruck",
                blueprint_fallbacks=("vehicle.tesla.cybertruck",),
            ),
        )
        vehicles = factory.spawn_platoon()
        assert vehicles[0].type_id == "vehicle.tesla.cybertruck"
        assert factory.resolved_blueprints  # recorded for the run metadata


def test_registry_destroys_every_actor():
    """Leaked actors corrupt the next run with phantom traffic."""
    with using_carla_module(fake_carla):
        client = fake_carla.Client()
        world = client.get_world()
        blueprint = world.get_blueprint_library().find("vehicle.tesla.model3")
        registry = ActorRegistry(client)
        for i in range(5):
            registry.register(
                world.spawn_actor(blueprint, fake_carla.Transform(
                    fake_carla.Location(x=100.0 * i)))
            )
        assert registry.count == 5
        assert registry.destroy_all() == 5
        assert len(world.get_actors()) == 0


def test_full_run_produces_complete_artefacts():
    """The CARLA setup exit criterion, checked end to end."""
    with using_carla_module(fake_carla), tempfile.TemporaryDirectory() as tmp:
        manager = _config(tmp)
        with SimulationManager(manager) as sim:
            assert len(sim.vehicles) == 3
            while sim.should_continue():
                snapshot = sim.tick()
                for vehicle in sim.vehicles:
                    state = vehicle.get_ground_truth(snapshot.sim_time)
                    predecessor = (
                        sim.vehicles[vehicle.platoon_index - 1]
                        if vehicle.platoon_index > 0 else None
                    )
                    sim.data_logger.write(TelemetryRecord(
                        tick=snapshot.tick,
                        sim_time=snapshot.sim_time,
                        frame=snapshot.frame,
                        dt=snapshot.dt,
                        vehicle_id=vehicle.id,
                        platoon_index=vehicle.platoon_index,
                        role=str(vehicle.role),
                        x=state.position[0], y=state.position[1],
                        speed=state.speed, accel=state.accel,
                        heading=state.heading,
                        gap=vehicle.gap_to(predecessor) if predecessor else None,
                        compute_ms=snapshot.compute_time * 1000.0,
                    ))
            run_dir = sim.run.run_dir

        # All four artefacts exist.
        for name in ("config.yaml", "metadata.json", "telemetry.csv", "events.jsonl"):
            assert (run_dir / name).exists(), f"missing artefact: {name}"

        metadata = json.loads((run_dir / "metadata.json").read_text())
        assert metadata["status"] == "complete"
        assert metadata["simulation_backend"] == "offline_test_double"
        assert metadata["carla"]["backend"] == "offline_test_double"
        assert metadata["termination_reason"] == "max_ticks"
        assert metadata["determinism_violations"] == 0
        assert metadata["seeds"]["master"] == 42
        assert metadata["spawn"]["initial_gaps_m"]
        assert "profiling" in metadata

        with (run_dir / "telemetry.csv").open(newline="", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        # 3 vehicles x (max_ticks - warmup - 2 setup ticks) rows.
        assert len(rows) > 90
        assert {int(r["platoon_index"]) for r in rows} == {0, 1, 2}
        assert rows[0]["role"] == "leader"


def test_teardown_restores_settings_and_destroys_actors():
    with using_carla_module(fake_carla), tempfile.TemporaryDirectory() as tmp:
        with SimulationManager(_config(tmp)) as sim:
            world = sim.world
            for _ in range(3):
                sim.tick()
            assert len(world.get_actors()) == 3

        assert world.get_settings().synchronous_mode is False
        assert len(world.get_actors()) == 0


def test_cleanup_failure_is_recorded_without_hiding_run_error():
    with using_carla_module(fake_carla), tempfile.TemporaryDirectory() as tmp:
        sim = SimulationManager(_config(tmp))
        try:
            with sim:
                run_dir = sim.run.run_dir

                def fail_restore(_settings):
                    raise RuntimeError("simulated restore failure")

                sim.world.apply_settings = fail_restore
                raise ValueError("simulated controller failure")
        except ValueError:
            pass

        metadata = json.loads((run_dir / "metadata.json").read_text())
        assert metadata["status"] == "error"
        assert metadata["termination_reason"] == "error"
        assert "simulated controller failure" in metadata["error"]
        assert "simulated restore failure" in metadata["cleanup_errors"][0]
        assert sim._world_manager.settings_applied


def test_failure_during_setup_restores_world_and_destroys_partial_actors():
    """A failed ``__enter__`` must not poison the next live CARLA run."""
    with using_carla_module(fake_carla), tempfile.TemporaryDirectory() as tmp:
        original = VehicleFactory.spawn_platoon

        def fail_after_leader_spawn(factory, settle=None):
            blueprint = factory._world.get_blueprint_library().find(
                "vehicle.carlamotors.carlacola"
            )
            actor = factory._world.spawn_actor(
                blueprint, fake_carla.Transform(fake_carla.Location(x=10.0))
            )
            factory._registry.register(actor, label="partial-leader")
            raise SpawnError("simulated follower spawn failure")

        VehicleFactory.spawn_platoon = fail_after_leader_spawn
        manager = SimulationManager(_config(tmp))
        try:
            try:
                manager.setup()
                raise AssertionError("expected SpawnError")
            except SpawnError:
                pass
        finally:
            VehicleFactory.spawn_platoon = original

        world = manager._world_manager.world
        assert world.get_settings().synchronous_mode is False
        assert len(world.get_actors()) == 0
        metadata = json.loads((manager.run.run_dir / "metadata.json").read_text())
        assert metadata["status"] == "error"
        assert "simulated follower spawn failure" in metadata["error"]
        assert _raises(SimulationError, manager.setup)


def test_identical_configs_produce_identical_runs():
    """Determinism: same seed and config, same trajectory."""
    def trajectory() -> list[float]:
        with using_carla_module(fake_carla), tempfile.TemporaryDirectory() as tmp:
            with SimulationManager(_config(tmp)) as sim:
                sim.leader.apply_control(
                    __import__("platoon.core.types", fromlist=["ControlCommand"])
                    .ControlCommand(throttle=0.5)
                )
                positions = []
                for _ in range(20):
                    snapshot = sim.tick()
                    positions.append(
                        sim.leader.get_ground_truth(snapshot.sim_time).position[0]
                    )
                return positions

    first, second = trajectory(), trajectory()
    assert first == second
    assert first[-1] > first[0]   # the vehicle actually moved


def test_a_stalling_lane_graph_is_detected_rather_than_stacking_vehicles():
    """Reproduces the CARLA 0.9.16 / Town04 spawn failure."""
    with using_carla_module(fake_carla):
        from platoon.config.schema import PlatoonConfig

        fake_carla.Waypoint.stall_previous = True
        try:
            world = _sync_world()
            registry = ActorRegistry(fake_carla.Client())
            factory = VehicleFactory(
                world, registry,
                # Pinned: this test exercises the walk's stall guard, not the
                # auto-selection path.
                PlatoonConfig(size=3, initial_gap_m=20.0, spawn_point_index=0),
            )
            try:
                factory.spawn_platoon()
                raise AssertionError("a stalling lane graph was not detected")
            except SpawnError as exc:
                message = str(exc)
                assert "spawn_point_index" in message, "no actionable next step given"
                assert "not move" in message or "stopped advancing" in message
        finally:
            fake_carla.Waypoint.stall_previous = False


def test_spawning_across_a_sharp_bend_is_refused():
    """Reproduces the Town04 spawn-point-0 failure."""
    with using_carla_module(fake_carla):
        from platoon.config.schema import PlatoonConfig

        original = fake_carla.Waypoint.previous

        def bending(self, distance):
            """Each step turns 10 degrees, so 20 deg is exceeded quickly."""
            import math as _m

            yaw = self.transform.rotation.yaw + 10.0
            angle = _m.radians(self.transform.rotation.yaw)
            nxt = fake_carla.Waypoint(
                self.transform.location.x - distance * _m.cos(angle),
                self.transform.location.y - distance * _m.sin(angle),
                self.road_id, self.lane_id,
            )
            nxt.transform.rotation.yaw = yaw
            return [nxt]

        fake_carla.Waypoint.previous = bending
        try:
            world = _sync_world()
            registry = ActorRegistry(fake_carla.Client())
            factory = VehicleFactory(
                world, registry,
                # Pinned: this test exercises the bend guard directly.
                PlatoonConfig(size=3, initial_gap_m=20.0, spawn_point_index=0),
            )
            try:
                factory.spawn_platoon()
                raise AssertionError("a sharp bend was accepted")
            except SpawnError as exc:
                assert "turns" in str(exc) or "junction" in str(exc)
                assert "spawn_point_index" in str(exc)
        finally:
            fake_carla.Waypoint.previous = original


def test_spawn_point_is_auto_selected_when_the_default_is_unusable():
    """A hard-coded spawn index cannot be portable."""
    with using_carla_module(fake_carla):
        from platoon.config.schema import PlatoonConfig

        fake_carla.Waypoint.bend_below_x = 120.0     # spawn points 0-2 unusable
        try:
            world = _sync_world()
            factory = VehicleFactory(
                world, ActorRegistry(fake_carla.Client()),
                PlatoonConfig(size=3, initial_gap_m=20.0),   # index -1 = auto
            )
            vehicles = factory.spawn_platoon()
            assert factory._selected_spawn_point >= 3, "picked an unusable point"
            for index in (1, 2):
                gap = vehicles[index].gap_to(vehicles[index - 1])
                assert math.isclose(gap, 20.0, abs_tol=0.2)
        finally:
            fake_carla.Waypoint.bend_below_x = None


def test_spawn_report_keeps_the_verified_initial_gaps():
    with using_carla_module(fake_carla):
        from platoon.config.schema import PlatoonConfig

        factory = VehicleFactory(
            _sync_world(),
            ActorRegistry(fake_carla.Client()),
            PlatoonConfig(size=2, initial_gap_m=20.0, spawn_point_index=0),
        )
        vehicles = factory.spawn_platoon()
        initial = factory.spawn_geometry_report(vehicles)["initial_gaps_m"]
        vehicles[1].actor.set_transform(
            fake_carla.Transform(fake_carla.Location(x=-500.0))
        )

        assert factory.spawn_geometry_report(vehicles)["initial_gaps_m"] == initial


class _StubWaypoint:
    """A straight lane along +x that ends at ``limit`` metres.

    ``loop_at`` instead wraps the arc length back to zero, modelling a
    carriageway that genuinely closes on itself, as Town04's highway does.
    """

    def __init__(self, s: float, limit: float, loop_at: Optional[float] = None) -> None:
        self.road_id, self.lane_id, self.s = 1, -1, s
        self._limit, self._loop_at = limit, loop_at
        self.transform = fake_carla.Transform(
            fake_carla.Location(s, 0.0, 0.0), fake_carla.Rotation(0.0, 0.0, 0.0)
        )

    def next(self, distance: float):
        s = self.s + distance
        if s > self._limit:
            return []
        if self._loop_at is not None and s >= self._loop_at:
            s -= self._loop_at
        return [_StubWaypoint(s, self._limit, self._loop_at)]


def _forward_measurer() -> VehicleFactory:
    factory = VehicleFactory.__new__(VehicleFactory)
    factory._map = fake_carla.Map("Town04")
    return factory

