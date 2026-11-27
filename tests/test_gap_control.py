"""End-to-end gap-control tests against the fake CARLA server."""

from __future__ import annotations

import csv
import json
import logging
import math
import tempfile
from pathlib import Path
from typing import Dict, List, Tuple

from conftest import DEFAULT_CONFIG  # noqa: F401
from conftest import *  # noqa: F401,F403

from fakes import fake_carla

from platoon.agents.platoon import PlatoonPipeline
from platoon.config.manager import ConfigManager
from platoon.core.exceptions import ConfigValidationError
from platoon.core.measurements import CollisionEvent
from platoon.core.types import EgoState
from platoon.estimation.ground_truth import GroundTruthEstimator
from platoon.scenarios.leader_profile import LeaderProfile
from platoon.sensors.factory import attach_sensors
from platoon.simulation.carla_api import using_carla_module
from platoon.simulation.simulation_manager import SimulationManager

_SCENARIOS = Path(DEFAULT_CONFIG).parent / "scenarios"


def _raises(exc_type, fn, *args, **kwargs) -> bool:
    try:
        fn(*args, **kwargs)
    except exc_type:
        return True
    except Exception:
        return False
    return False


def _run(tmp: str, config: str = "gap_control_steady_cruise.yaml",
         ticks: int = 900, **overrides) -> Tuple[Path, dict, Dict[int, List[float]]]:
    """Execute a short gap-control run and return artefacts plus gap-error traces."""
    set_args = [
        f"logging.output_root={tmp}",
        "logging.console_level=CRITICAL",
        f"simulation.max_ticks={ticks}",
        "experiment.kpi_settle_s=10.0",
    ] + [f"{k.replace('__', '.')}={v}" for k, v in overrides.items()]
    manager = ConfigManager.load(_SCENARIOS / config, set_args=set_args)

    traces: Dict[int, List[float]] = {}
    with SimulationManager(manager) as sim:
        pipeline = PlatoonPipeline(
            sim.vehicles, manager.config, sim.world.get_map(),
            profile_start_time=sim.clock.sim_time,
        )
        while sim.should_continue():
            snapshot = sim.tick()
            for record in pipeline.tick(snapshot):
                sim.data_logger.write(record)
                if record.platoon_index > 0 and record.gap_error is not None:
                    traces.setdefault(record.platoon_index, []).append(record.gap_error)
        summary = pipeline.summary.to_dict()
        sim.run.update_metadata(kpi=summary)
        run_dir = sim.run.run_dir
    return run_dir, summary, traces


# Closed-loop behaviour
def test_followers_converge_to_the_desired_gap():
    """Gap error should converge towards zero."""
    with using_carla_module(fake_carla), tempfile.TemporaryDirectory() as tmp:
        _run_dir, summary, traces = _run(tmp)
        for index, stats in summary["per_follower"].items():
            assert abs(stats["mean_gap_error_m"]) < 0.5, f"follower {index}"
            assert stats["peak_abs_gap_error_m"] < 2.0, f"follower {index}"
        # Converged, not merely small.
        #
        # Originally this asserted the tail of the trace was tighter than the
        # head, which held only because the offline road was perfectly
        # straight. On a curve the platoon settles to a small steady-state
        # offset -- the follower tracks a slightly different arc from its
        # predecessor -- so the tail is legitimately no tighter than the head
        # while still being converged. Asserting the tail is SMALL and STABLE
        # tests convergence without assuming a straight road.
        for trace in traces.values():
            tail = trace[-100:]
            mean_tail = sum(abs(v) for v in tail) / len(tail)
            spread = max(tail) - min(tail)
            assert mean_tail < 0.5, f"tail error {mean_tail:.3f} m"
            assert spread < 0.5, f"tail still moving: spread {spread:.3f} m"


def test_gap_tracks_the_time_headway_policy():
    """d = d0 + h*v, verified against the achieved gap rather than assumed."""
    with using_carla_module(fake_carla), tempfile.TemporaryDirectory() as tmp:
        run_dir, _summary, _traces = _run(tmp)
        with (run_dir / "telemetry.csv").open(newline="", encoding="utf-8") as handle:
            rows = [r for r in csv.DictReader(handle) if r["platoon_index"] == "1"]
        last = rows[-1]
        expected = 8.0 + 0.6 * float(last["speed"])
        assert math.isclose(float(last["target_gap"]), expected, abs_tol=1e-3)
        assert math.isclose(float(last["gap"]), expected, abs_tol=0.5)


def test_comfort_limits_are_respected():
    with using_carla_module(fake_carla), tempfile.TemporaryDirectory() as tmp:
        _run_dir, summary, _traces = _run(tmp)
        for stats in summary["per_follower"].values():
            assert stats["peak_abs_accel_ms2"] < 2.0     # project KPI
            assert stats["peak_abs_jerk_ms3"] <= 1.0     # project KPI


def test_no_collisions_and_no_safety_intervention_in_steady_cruise():
    with using_carla_module(fake_carla), tempfile.TemporaryDirectory() as tmp:
        _run_dir, summary, _traces = _run(tmp)
        assert summary["safety_interventions"] == 0
        for stats in summary["per_follower"].values():
            assert stats["min_gap_m"] > 0.0
            assert stats["min_ttc_s"] is None or stats["min_ttc_s"] > 1.0


def test_leader_step_stays_within_the_project_kpi():
    with using_carla_module(fake_carla), tempfile.TemporaryDirectory() as tmp:
        _run_dir, summary, _traces = _run(
            tmp, "gap_control_leader_step.yaml", ticks=1000,
            leader__event_time_s=12.0,
        )
        for stats in summary["per_follower"].values():
            # Project KPI: peak gap error < 5 m, |accel| < 2 m/s^2.
            assert stats["peak_abs_gap_error_m"] < 5.0
            assert stats["peak_abs_accel_ms2"] < 2.0
            assert stats["min_gap_m"] > 0.0


def test_kpi_window_excludes_the_spawn_transient():
    """Measured: peak jerk is ~14 m/s^3 at spawn and ~0.05 once settled.
    Reporting the former would describe the spawn, not the controller."""
    with using_carla_module(fake_carla), tempfile.TemporaryDirectory() as tmp:
        run_dir, summary, _traces = _run(tmp)
        window = summary["kpi_window_start_s"]
        assert window > 0.0
        with (run_dir / "telemetry.csv").open(newline="", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        early = [r for r in rows if float(r["sim_time"]) < window and r["jerk"]]
        assert early, "telemetry must still contain the pre-window ticks"
        assert summary["kpi_window_ticks"] < summary["ticks"]


# Telemetry completeness
def test_run_metadata_records_the_kpi_summary():
    with using_carla_module(fake_carla), tempfile.TemporaryDirectory() as tmp:
        run_dir, _summary, _traces = _run(tmp, ticks=400)
        metadata = json.loads((run_dir / "metadata.json").read_text())
        assert metadata["status"] == "complete"
        assert "kpi" in metadata
        assert metadata["kpi"]["per_follower"]


# Determinism
def test_closed_loop_runs_are_reproducible():
    """Feedback control amplifies any non-determinism, so this is a stronger
    check than the open-loop CARLA setup equivalent."""
    def trace() -> List[float]:
        with using_carla_module(fake_carla), tempfile.TemporaryDirectory() as tmp:
            _run_dir, _summary, traces = _run(tmp, ticks=400)
            return traces[1]

    first, second = trace(), trace()
    assert first == second
    assert len(first) > 50


# Leader profiles
def test_leader_profiles_produce_their_specified_trajectories():
    from platoon.config.schema import LeaderConfig

    constant = LeaderProfile(LeaderConfig(profile="constant", cruise_speed_kmh=72.0))
    assert math.isclose(constant.target_speed(0.0), 20.0)
    assert math.isclose(constant.target_speed(99.0), 20.0)

    step = LeaderProfile(
        LeaderConfig(profile="step", cruise_speed_kmh=72.0,
                     step_speed_kmh=36.0, event_time_s=10.0)
    )
    assert math.isclose(step.target_speed(9.9), 20.0)
    assert math.isclose(step.target_speed(10.1), 10.0)
    assert step.event_time() == 10.0

    brake = LeaderProfile(
        LeaderConfig(profile="brake", cruise_speed_kmh=72.0, event_time_s=5.0,
                     brake_decel=4.0, brake_duration_s=2.0)
    )
    assert math.isclose(brake.target_speed(6.0), 16.0)   # 20 - 4*1
    assert brake.is_braking(6.0) and not brake.is_braking(4.0)

    sine = LeaderProfile(
        LeaderConfig(profile="sine", cruise_speed_kmh=72.0, event_time_s=0.0,
                     sine_amplitude_kmh=3.6, sine_period_s=20.0)
    )
    assert math.isclose(sine.target_speed(5.0), 21.0, abs_tol=1e-6)   # quarter period
    assert math.isclose(sine.target_speed(15.0), 19.0, abs_tol=1e-6)
    assert math.isclose(sine.target_accel(0.0), math.pi / 10.0, abs_tol=1e-6)
    assert math.isclose(sine.target_accel(5.0), 0.0, abs_tol=1e-6)


def test_ground_truth_range_rate_is_lane_relative_through_a_curve():
    """Equal-speed trucks on one curved lane have zero longitudinal closing.

    Their world velocity vectors can differ by tens of degrees, so projecting
    one onto the other's heading creates a large false closing rate.
    """
    class StubVehicle:
        def __init__(self, vehicle_id, name, state):
            self.id = vehicle_id
            self.name = name
            self._state = state

        def get_ground_truth(self, _now):
            return self._state

        def gap_to(self, _other):
            return 21.0

    speed = 22.0
    follower = StubVehicle(2, "follower", EgoState(
        t=0.0, position=(0.0, 0.0, 0.0), heading=0.0, speed=speed,
        velocity=(speed, 0.0, 0.0), accel=0.0,
    ))
    predecessor = StubVehicle(1, "predecessor", EgoState(
        t=0.0, position=(20.0, 10.0, 0.0), heading=math.pi / 4.0,
        speed=speed,
        velocity=(speed / math.sqrt(2.0), speed / math.sqrt(2.0), 0.0),
        accel=0.0,
    ))

    _ego, relative = GroundTruthEstimator(follower, predecessor).update(0.0)
    assert math.isclose(relative.range_rate, 0.0, abs_tol=1e-12)


def test_required_metrics_are_all_reported():
    """The brief names metrics that a summary must contain."""
    with using_carla_module(fake_carla), tempfile.TemporaryDirectory() as tmp:
        _run_dir, summary, _traces = _run(tmp)

        for key in ("intervention_count", "intervention_total_s",
                    "compute_time_mean_ms", "compute_time_p95_ms",
                    "compute_time_p99_ms", "compute_overruns",
                    "stability_band_m"):
            assert key in summary, f"missing run-level metric: {key}"

        assert summary["compute_time_p99_ms"] is not None
        assert summary["compute_time_p99_ms"] >= summary["compute_time_mean_ms"]

        for index, stats in summary["per_follower"].items():
            for key in ("rmse_gap_error_m", "within_band_percent",
                        "tractive_effort_proxy_j_per_kg", "mean_throttle",
                        "speed_variance_m2s2", "accel_variance_m2s4"):
                assert key in stats, f"follower {index}: missing {key}"
            # RMSE weights large excursions more heavily, so it can never be
            # below the mean absolute error.
            assert stats["rmse_gap_error_m"] >= stats["mean_abs_gap_error_m"] - 1e-6
            assert 0.0 <= stats["within_band_percent"] <= 100.0


def test_constant_distance_is_string_unstable_under_a_step():
    """The brief's 30 m policy, retained as a required experiment.

    The disturbance grows from one follower to the next, which is the
    justification for the constant-time-headway default (docs/REPORT.md §3.1).
    """
    with using_carla_module(fake_carla), tempfile.TemporaryDirectory() as tmp:
        _run_dir, summary, _traces = _run(
            tmp, config="brief_constant_distance_30m.yaml", ticks=1400,
        )

    followers = sorted(summary["per_follower"], key=int)
    assert len(followers) >= 2
    head = summary["per_follower"][followers[0]]["mean_abs_gap_error_m"]
    tail = summary["per_follower"][followers[-1]]["mean_abs_gap_error_m"]
    assert tail > head * 2.0, (
        f"expected the disturbance to grow along the platoon: "
        f"head {head:.2f} m, tail {tail:.2f} m"
    )


class _CaptureHandler(logging.Handler):
    """The project's loggers set propagate=False, so pytest's caplog never
    sees them; attach directly to the logger under test instead."""

    def __init__(self) -> None:
        super().__init__()
        self.messages: List[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.messages.append(record.getMessage())


def test_a_leader_that_never_reaches_its_commanded_speed_is_reported():
    """The shortfall is a MEASUREMENT, not an inference from a TM setting.

    An earlier version warned about this from the configured speed margin and
    was wrong: the Traffic Manager steers while the leader's own profile
    drives the pedals, so that setting does not decide the leader's speed.
    """
    capture = _CaptureHandler()
    logger = logging.getLogger("platoon.agents.platoon")
    logger.addHandler(capture)
    try:
        with using_carla_module(fake_carla), tempfile.TemporaryDirectory() as tmp:
            manager = ConfigManager.load(
                str(_SCENARIOS / "gap_control_steady_cruise.yaml"),
                set_args=[
                    f"logging.output_root={tmp}",
                    "simulation.max_ticks=400",
                    # Physically unreachable: the leader cannot pull 400 km/h,
                    # so the shortfall is certain and the watchdog must say so.
                    "leader.cruise_speed_kmh=400.0",
                    "platoon.target_cruise_kmh=400.0",
                    "platoon.follower_speed_margin_kmh=400.0",
                    "experiment.kpi_settle_s=2.0",
                ],
            )
            with SimulationManager(manager) as sim:
                pipeline = PlatoonPipeline(
                    sim.vehicles, manager.config, sim.world.get_map(),
                    profile_start_time=sim.clock.sim_time,
                    traffic_manager=sim.traffic_manager,
                )
                while sim.should_continue():
                    pipeline.tick(sim.tick())
    finally:
        logger.removeHandler(capture)

    messages = " ".join(capture.messages).lower()
    assert "shortfall" in messages, (
        f"a leader that never reached its commanded speed was not reported; "
        f"captured: {messages[:400]!r}"
    )


def test_a_collision_reaches_the_telemetry_and_the_summary():
    """"Did the platoon actually crash" must be recorded, not inferred."""
    with using_carla_module(fake_carla), tempfile.TemporaryDirectory() as tmp:
        manager = ConfigManager.load(
            str(_SCENARIOS / "gap_control_steady_cruise.yaml"),
            set_args=[
                f"logging.output_root={tmp}",
                "logging.console_level=CRITICAL",
                "simulation.max_ticks=200",
                "experiment.kpi_settle_s=1.0",
            ],
        )
        with SimulationManager(manager) as sim:
            suites = {
                v.id: attach_sensors(
                    sim.world, sim._registry, v, manager.config.sensors,
                    noise_seed=sim.seeds.seed_for("radar_noise"),
                )
                for v in sim.vehicles[1:]
            }
            sim.tick()
            pipeline = PlatoonPipeline(
                sim.vehicles, manager.config, sim.world.get_map(),
                profile_start_time=sim.clock.sim_time,
                sensor_suites=suites,
            )
            records = pipeline.tick(sim.tick())
            assert any(r.collision is False for r in records if r.platoon_index > 0), (
                "the collision column is still never populated"
            )
            assert pipeline.summary.to_dict()["collisions"] == []

            # Record a real impact on the first follower, as the collision
            # sensor does when CARLA reports one.
            suites[sim.vehicles[1].id]._collision_events.append(
                CollisionEvent(
                    t=sim.clock.sim_time, frame=sim.clock.tick,
                    other_actor_id=sim.vehicles[0].id,
                    other_type_id="vehicle.carlamotors.carlacola",
                    impulse=(1.0e4, 0.0, 0.0),
                )
            )
            struck = pipeline.tick(sim.tick())
            assert any(r.collision for r in struck if r.platoon_index == 1)
            summary = pipeline.summary.to_dict()

    assert summary["collisions"] == [1], (
        f"a collision on follower 1 was not reported: {summary['collisions']}"
    )


