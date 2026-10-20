"""End-to-end Phase 0 validation against the fake CARLA server.

Exercises the real production code paths -- connection, world settings,
spawning, ticking, determinism checks, telemetry, teardown -- with only the
``carla`` module substituted. This is what makes the Phase 0 exit criteria
checkable on any machine, and it also covers the failure paths that are
painful to reproduce against a live server.
"""

from __future__ import annotations

import csv
import json
import math
import tempfile
from pathlib import Path

from conftest import DEFAULT_CONFIG  # noqa: F401
from conftest import *  # noqa: F401,F403

from fakes import fake_carla

from platoon.config.manager import ConfigManager
from platoon.core.enums import TerminationReason
from platoon.core.exceptions import (
    BlueprintNotFoundError,
    CarlaConnectionError,
    CarlaUnavailableError,
    SpawnError,
)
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



def _sync_world(**kwargs):
    """A fake world in SYNCHRONOUS mode, as production always uses.

    Spawn verification requires ticking, because CARLA only publishes actor
    transforms through the world snapshot. Constructing a world without
    synchronous mode made these tests exercise a configuration the project
    never runs in, and hid the post-spawn snapshot delay entirely.
    """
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


# --------------------------------------------------------------------------- #
# The injection seam itself
# --------------------------------------------------------------------------- #
def test_missing_carla_raises_an_actionable_error():
    """The message must tell the user how to fix it, not just fail."""
    reset_carla_module()
    if is_carla_available():
        return  # a real CARLA is installed; nothing to assert
    try:
        get_carla()
        raise AssertionError("expected CarlaUnavailableError")
    except CarlaUnavailableError as exc:
        assert "pip install carla" in str(exc)
        assert "PYTHONPATH" in str(exc)


def test_injection_is_restored_on_exit():
    with using_carla_module(fake_carla):
        assert get_carla() is fake_carla
    reset_carla_module()


# --------------------------------------------------------------------------- #
# Connection layer
# --------------------------------------------------------------------------- #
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
                assert "CarlaUE4" in str(exc)
        finally:
            fake_carla.Client.fail_connections = 0


def _config_carla(**overrides):
    from platoon.config.schema import CarlaConfig

    return CarlaConfig(**overrides)


# --------------------------------------------------------------------------- #
# World settings lifecycle
# --------------------------------------------------------------------------- #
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


# --------------------------------------------------------------------------- #
# Spawning
# --------------------------------------------------------------------------- #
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


def test_missing_blueprint_lists_what_is_available():
    with using_carla_module(fake_carla):
        from platoon.config.schema import PlatoonConfig

        world = _sync_world(available_blueprints=("vehicle.audi.tt",))
        registry = ActorRegistry(fake_carla.Client())
        factory = VehicleFactory(
            world, registry,
            PlatoonConfig(
                size=2, leader_blueprint="vehicle.nonexistent.truck",
                blueprint_fallbacks=("vehicle.also.missing",),
            ),
        )
        assert _raises(BlueprintNotFoundError, factory.spawn_platoon)


def test_occupied_spawn_point_produces_a_diagnostic_error():
    with using_carla_module(fake_carla):
        from platoon.config.schema import PlatoonConfig

        world = _sync_world()
        world.occupied_positions = [(0.0, 0.0)]
        registry = ActorRegistry(fake_carla.Client())
        factory = VehicleFactory(world, registry, PlatoonConfig(size=2))
        try:
            factory.spawn_platoon()
            raise AssertionError("expected SpawnError")
        except SpawnError as exc:
            assert "reload_map" in str(exc)


# --------------------------------------------------------------------------- #
# Actor registry
# --------------------------------------------------------------------------- #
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


def test_registry_destroy_is_idempotent():
    with using_carla_module(fake_carla):
        client = fake_carla.Client()
        registry = ActorRegistry(client)
        assert registry.destroy_all() == 0
        assert registry.destroy_all() == 0


# --------------------------------------------------------------------------- #
# Full lifecycle
# --------------------------------------------------------------------------- #
def test_full_run_produces_complete_artefacts():
    """The Phase 0 exit criterion, checked end to end."""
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


def test_failure_mid_run_still_finalises_artefacts():
    """A crashed run must be recorded as failed, not silently absent."""
    with using_carla_module(fake_carla), tempfile.TemporaryDirectory() as tmp:
        manager = _config(tmp)
        run_dir = None
        try:
            with SimulationManager(manager) as sim:
                run_dir = sim.run.run_dir
                sim.tick()
                raise RuntimeError("simulated controller failure")
        except RuntimeError:
            pass

        metadata = json.loads((run_dir / "metadata.json").read_text())
        assert metadata["status"] == "error"
        assert metadata["termination_reason"] == "error"
        assert "simulated controller failure" in metadata["error"]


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


def test_stop_records_the_requested_termination_reason():
    with using_carla_module(fake_carla), tempfile.TemporaryDirectory() as tmp:
        with SimulationManager(_config(tmp)) as sim:
            sim.tick()
            sim.stop(TerminationReason.SCENARIO_END)
            assert not sim.should_continue()
            run_dir = sim.run.run_dir

        metadata = json.loads((run_dir / "metadata.json").read_text())
        assert metadata["termination_reason"] == "scenario_end"


def test_a_stalling_lane_graph_is_detected_rather_than_stacking_vehicles():
    """Reproduces the CARLA 0.9.16 / Town04 spawn failure.

    ``previous()`` returned a waypoint at the same position, so the distance
    budget was consumed without the waypoint moving and all three vehicles were
    placed at one point. The reported gap was exactly minus one vehicle length
    -- exactly zero longitudinal separation -- and CARLA did not reject the
    overlapping spawns because its collision check does not see an actor until
    the world ticks.

    The walk must now measure achieved displacement and refuse to continue.
    """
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
                assert "diagnose_spawn" in message, "no actionable next step given"
                assert "not move" in message or "stopped advancing" in message
        finally:
            fake_carla.Waypoint.stall_previous = False


def test_a_healthy_lane_graph_still_spawns_normally():
    """The guard must not reject a lane graph that is advancing correctly."""
    with using_carla_module(fake_carla):
        from platoon.config.schema import PlatoonConfig

        world = _sync_world()
        registry = ActorRegistry(fake_carla.Client())
        factory = VehicleFactory(
            world, registry, PlatoonConfig(size=4, initial_gap_m=20.0)
        )
        vehicles = factory.spawn_platoon()
        assert len(vehicles) == 4
        for i in range(1, 4):
            assert math.isclose(vehicles[i].gap_to(vehicles[i - 1]), 20.0, abs_tol=0.1)


def test_spawn_geometry_is_measured_only_after_the_world_ticks():
    """Reproduces the live CARLA 0.9.16 spawn failure.

    CARLA publishes actor state through the world snapshot, which advances only
    on `tick()`. A freshly spawned actor reports the ORIGIN from
    `get_transform()` until then, so measuring spacing before ticking gives a
    longitudinal separation of exactly zero for every pair -- a bumper-to-bumper
    gap of exactly minus one vehicle length.

    The offline fake used to publish the spawn transform immediately, which is
    why no test caught this. The fake now models the delay, so this test fails
    if the factory ever measures geometry before advancing the world again.
    """
    with using_carla_module(fake_carla):
        from platoon.config.schema import PlatoonConfig

        world = _sync_world()
        registry = ActorRegistry(fake_carla.Client())
        factory = VehicleFactory(
            world, registry, PlatoonConfig(size=3, initial_gap_m=20.0)
        )
        vehicles = factory.spawn_platoon()
        for index in range(1, 3):
            gap = vehicles[index].gap_to(vehicles[index - 1])
            assert math.isclose(gap, 20.0, abs_tol=0.2), (
                f"follower {index}: gap {gap:.2f} m. A gap of about minus one "
                "vehicle length means geometry was measured before the world "
                "ticked."
            )


def test_an_unticked_actor_reports_the_origin():
    """The fake's fidelity guarantee that the test above rests on."""
    with using_carla_module(fake_carla):
        world = _sync_world()
        blueprint = world.get_blueprint_library().find("vehicle.tesla.model3")
        actor = world.spawn_actor(
            blueprint,
            fake_carla.Transform(fake_carla.Location(x=123.0, y=45.0, z=0.0)),
        )
        assert actor.get_transform().location.x == 0.0, "no snapshot delay modelled"
        world.tick()
        assert actor.get_transform().location.x == 123.0, "never published"


def test_spawning_across_a_sharp_bend_is_refused():
    """Reproduces the Town04 spawn-point-0 failure.

    That lane turns ~130 degrees through a junction within the platoon's
    length. Spacing is measured bumper-to-bumper along the follower's heading,
    so the achieved gap collapses: follower 1 was placed 28.47 m along the lane
    and measured 3.46 m, while follower 2 -- on the straight section -- measured
    exactly 20.00 m. Placing vehicles that much closer than configured is not
    something to warn about and continue past.
    """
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
                assert "turns" in str(exc)
                assert "diagnose_spawn" in str(exc)
        finally:
            fake_carla.Waypoint.previous = original


def test_a_straight_lane_is_still_accepted():
    """The bend guard must not reject the normal case."""
    with using_carla_module(fake_carla):
        from platoon.config.schema import PlatoonConfig

        world = _sync_world()
        registry = ActorRegistry(fake_carla.Client())
        factory = VehicleFactory(
            world, registry, PlatoonConfig(size=4, initial_gap_m=20.0)
        )
        assert len(factory.spawn_platoon()) == 4


def test_spawn_point_is_auto_selected_when_the_default_is_unusable():
    """A hard-coded spawn index cannot be portable.

    Which spawn points have a straight, junction-free stretch long enough for
    the platoon differs between maps AND between CARLA builds: index 0 on
    Town04 bends ~89 degrees through a junction under CARLA 0.9.16, so the
    shipped default failed on a real simulator. The factory now measures the
    map it is given.
    """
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


def test_an_explicitly_pinned_spawn_point_is_not_silently_replaced():
    """Auto-selection must not override a deliberate choice: a user who pins an
    index needs to know it is unusable, not to be quietly moved elsewhere."""
    with using_carla_module(fake_carla):
        from platoon.config.schema import PlatoonConfig

        fake_carla.Waypoint.bend_below_x = 120.0
        try:
            world = _sync_world()
            factory = VehicleFactory(
                world, ActorRegistry(fake_carla.Client()),
                PlatoonConfig(size=3, initial_gap_m=20.0, spawn_point_index=0),
            )
            try:
                factory.spawn_platoon()
                raise AssertionError("an unusable pinned index was accepted")
            except SpawnError as exc:
                assert "turns" in str(exc)
        finally:
            fake_carla.Waypoint.bend_below_x = None


def test_auto_selection_reports_when_no_spawn_point_qualifies():
    with using_carla_module(fake_carla):
        from platoon.config.schema import PlatoonConfig

        fake_carla.Waypoint.bend_below_x = 1e9       # every point unusable
        try:
            world = _sync_world()
            factory = VehicleFactory(
                world, ActorRegistry(fake_carla.Client()),
                PlatoonConfig(size=3, initial_gap_m=20.0),
            )
            try:
                factory.spawn_platoon()
                raise AssertionError("expected SpawnError")
            except SpawnError as exc:
                message = str(exc)
                assert "no spawn point" in message
                assert "Town" in message or "map" in message.lower()
                assert "reduce platoon.size" in message
        finally:
            fake_carla.Waypoint.bend_below_x = None


def test_the_selected_spawn_point_is_recorded_for_reproducibility():
    """An auto-selected value must be archived, or the run is not reproducible
    from its metadata alone."""
    with using_carla_module(fake_carla):
        from platoon.config.schema import PlatoonConfig

        world = _sync_world()
        factory = VehicleFactory(
            world, ActorRegistry(fake_carla.Client()),
            PlatoonConfig(size=3, initial_gap_m=20.0),
        )
        vehicles = factory.spawn_platoon()
        report = factory.spawn_geometry_report(vehicles)
        assert report["spawn_point_index"] is not None
        assert report["spawn_point_auto_selected"] is True


class _StubWaypoint:
    """A straight lane along +x that ends at ``limit`` metres.

    ``loop_at`` instead wraps the arc length back to zero, modelling a
    carriageway that genuinely closes on itself, as Town04's highway does.
    """

    def __init__(self, s: float, limit: float, loop_at: float = None) -> None:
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


def test_a_forward_route_that_runs_out_is_reported_at_its_true_length():
    """The forward-lane check must actually reject a stretch that ends.

    This check exists because selecting a spawn point on the strength of the
    lane BEHIND it alone put the leader onto a stretch that ran out, and it
    left the carriageway within seconds on Town04. The check was then defeated
    by its own loop detection: the "have I been here before" key buckets arc
    length into 25 m segments while the walk stepped only 2 m, so the second
    waypoint landed in the bucket the first was already in and the route was
    declared a closed loop -- and therefore of unlimited length -- after one
    step. Measured on Town04/0.9.16, all 46 candidate spawn points reported
    "loop after 2 m" and every one was credited with the full requirement, so
    a 30 km/h slip road was selected for an 80 km/h platoon experiment.
    """
    with using_carla_module(fake_carla):
        measured = _forward_measurer()._measure_forward(
            _StubWaypoint(0.0, limit=300.0), 722.0
        )
        assert measured < 722.0 * 0.95, (
            f"a lane ending at 300 m was credited with {measured:.0f} m"
        )
        assert math.isclose(measured, 300.0, abs_tol=15.0)


def test_a_forward_route_with_enough_lane_satisfies_the_requirement():
    with using_carla_module(fake_carla):
        measured = _forward_measurer()._measure_forward(
            _StubWaypoint(0.0, limit=5000.0), 722.0
        )
        assert measured >= 722.0


def test_a_slow_road_is_not_auto_selected_when_a_fast_one_exists():
    """Geometry is not the only precondition for a cruise experiment.

    Auto-selection scored spawn points on bend, junctions and lane length
    alone, so on Town04 it put an 80 km/h platoon on a 30 km/h section. The
    Traffic Manager's margin clamp then held the leader at ~48 km/h while the
    followers had been injected at 80, and the spacing KPIs measured the map
    rather than the controller.
    """
    with using_carla_module(fake_carla):
        from platoon.config.schema import PlatoonConfig

        # The fake's road is straight for 220 m and then bends, and its spawn
        # points sit every 50 m, so this marks the first three as 30 km/h and
        # leaves usable 90 km/h straight beyond them.
        fake_carla.Waypoint.speed_limits_available = True
        fake_carla.Waypoint.slow_limit_below_x = 120.0
        try:
            world = _sync_world()
            slow = VehicleFactory(
                world, ActorRegistry(fake_carla.Client()),
                PlatoonConfig(size=3, initial_gap_m=20.0, target_cruise_kmh=80.0),
            )
            vehicles = slow.spawn_platoon()
            chosen = slow._map.get_spawn_points()[slow._selected_spawn_point]
            assert chosen.location.x >= 120.0, (
                f"auto-selection picked spawn point {slow._selected_spawn_point} "
                f"at x={chosen.location.x:.0f} on the 30 km/h section while "
                f"90 km/h road was available"
            )
            # The point still has to be a usable one: preferring a fast road
            # must not come at the cost of the geometry it already guaranteed.
            for index in (1, 2):
                gap = vehicles[index].gap_to(vehicles[index - 1])
                assert math.isclose(gap, 20.0, abs_tol=0.2)
        finally:
            fake_carla.Waypoint.speed_limits_available = False
            fake_carla.Waypoint.slow_limit_below_x = None


def test_the_speed_limit_test_allows_the_traffic_managers_own_margin():
    """A 50 km/h road carries an 80 km/h platoon: the Traffic Manager may
    exceed the limit by up to the margin clamp. Requiring limit >= target
    would reject usable road."""
    with using_carla_module(fake_carla):
        from platoon.config.schema import PlatoonConfig
        from platoon.simulation.vehicle_factory import (
            _LIMIT_SUPPORTS_TARGET,
            _LIMIT_TOO_SLOW,
            _LIMIT_UNKNOWN,
        )

        factory = VehicleFactory(
            _sync_world(), ActorRegistry(fake_carla.Client()),
            PlatoonConfig(size=3, initial_gap_m=20.0, target_cruise_kmh=80.0),
        )
        assert factory._speed_limit_rank(90.0) == _LIMIT_SUPPORTS_TARGET
        assert factory._speed_limit_rank(50.0) == _LIMIT_SUPPORTS_TARGET
        assert factory._speed_limit_rank(30.0) == _LIMIT_TOO_SLOW
        assert factory._speed_limit_rank(None) == _LIMIT_UNKNOWN


def test_a_map_without_speed_limit_landmarks_still_selects_on_geometry():
    """The criterion must degrade to neutral, not to unspawnable, on a build
    or map that exposes no limits."""
    with using_carla_module(fake_carla):
        from platoon.config.schema import PlatoonConfig

        assert fake_carla.Waypoint.speed_limits_available is False
        factory = VehicleFactory(
            _sync_world(), ActorRegistry(fake_carla.Client()),
            PlatoonConfig(size=3, initial_gap_m=20.0),
        )
        assert len(factory.spawn_platoon()) == 3


def test_a_route_that_truly_closes_on_itself_counts_as_unlimited():
    """A highway loop provides unlimited lane, and walking a multi-kilometre
    budget around it would cost thousands of RPCs per candidate spawn point.
    Short-circuiting on a genuine revisit is the point of the loop detection;
    only its aliasing on consecutive steps was wrong."""
    with using_carla_module(fake_carla):
        measured = _forward_measurer()._measure_forward(
            _StubWaypoint(0.0, limit=1e9, loop_at=400.0), 1733.0
        )
        assert measured >= 1733.0
