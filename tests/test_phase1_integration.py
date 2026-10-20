"""Phase 1 end-to-end: closed-loop control against the fake CARLA server.

Verifies the properties the Phase 1 exit criteria depend on, using the same
production code path a live run takes, with only the ``carla`` module
substituted.
"""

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


def _run(tmp: str, config: str = "phase1_steady_cruise.yaml",
         ticks: int = 900, **overrides) -> Tuple[Path, dict, Dict[int, List[float]]]:
    """Execute a short Phase 1 run and return artefacts plus gap-error traces."""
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


# --------------------------------------------------------------------------- #
# Closed-loop behaviour
# --------------------------------------------------------------------------- #
def test_followers_converge_to_the_desired_gap():
    """The headline Phase 1 result: gap error converges towards zero."""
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
            tmp, "phase1_leader_step.yaml", ticks=1000,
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


# --------------------------------------------------------------------------- #
# Telemetry completeness
# --------------------------------------------------------------------------- #
def test_control_columns_are_populated():
    """Phase 1's schema obligation: every control signal now has data."""
    with using_carla_module(fake_carla), tempfile.TemporaryDirectory() as tmp:
        run_dir, _summary, _traces = _run(tmp, ticks=400)
        with (run_dir / "telemetry.csv").open(newline="", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))

        follower = [r for r in rows if r["platoon_index"] == "1"][-1]
        for column in ("gap", "target_gap", "gap_error", "range_rate", "ttc",
                       "time_headway", "desired_accel", "throttle", "brake",
                       "steer", "mode", "speed", "accel", "jerk",
                       "cross_track_error", "predecessor_speed"):
            assert follower[column] != "", f"{column} unpopulated"

        leader = [r for r in rows if r["platoon_index"] == "0"][-1]
        assert leader["role"] == "leader"
        assert leader["gap"] == ""            # the leader has no predecessor
        assert leader["desired_accel"] != ""


def test_run_metadata_records_the_kpi_summary():
    with using_carla_module(fake_carla), tempfile.TemporaryDirectory() as tmp:
        run_dir, _summary, _traces = _run(tmp, ticks=400)
        metadata = json.loads((run_dir / "metadata.json").read_text())
        assert metadata["status"] == "complete"
        assert "kpi" in metadata
        assert metadata["kpi"]["per_follower"]


# --------------------------------------------------------------------------- #
# Determinism
# --------------------------------------------------------------------------- #
def test_closed_loop_runs_are_reproducible():
    """Feedback control amplifies any non-determinism, so this is a stronger
    check than the open-loop Phase 0 equivalent."""
    def trace() -> List[float]:
        with using_carla_module(fake_carla), tempfile.TemporaryDirectory() as tmp:
            _run_dir, _summary, traces = _run(tmp, ticks=400)
            return traces[1]

    first, second = trace(), trace()
    assert first == second
    assert len(first) > 50


# --------------------------------------------------------------------------- #
# Leader profiles
# --------------------------------------------------------------------------- #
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


def test_leader_profile_start_time_is_relative_to_the_end_of_warmup():
    from platoon.config.schema import LeaderConfig

    profile = LeaderProfile(
        LeaderConfig(profile="step", cruise_speed_kmh=72.0, step_speed_kmh=36.0,
                     event_time_s=10.0),
        start_time=5.0,
    )
    assert math.isclose(profile.target_speed(14.0), 20.0)   # still cruising
    assert math.isclose(profile.target_speed(16.0), 10.0)   # stepped


def test_unknown_leader_profile_is_rejected_at_config_load():
    assert _raises(
        ConfigValidationError, ConfigManager.load, DEFAULT_CONFIG,
        set_args=["leader.profile=teleport"],
    )


def test_over_driven_sine_excitation_is_rejected():
    """An excitation consuming the whole acceleration budget makes followers
    saturate; the run would measure actuator limits, not string stability."""
    assert _raises(
        ConfigValidationError, ConfigManager.load, _SCENARIOS / "phase1_sine.yaml",
        set_args=["leader.sine_amplitude_kmh=8.0", "leader.sine_period_s=10.0"],
    )


# --------------------------------------------------------------------------- #
# Estimator interface
# --------------------------------------------------------------------------- #
def test_ground_truth_estimator_satisfies_the_interface():
    """Phase 1 feeds exact state THROUGH the estimator interface, so Phase 2
    swaps in real sensing without touching any controller."""
    from platoon.core.interfaces import StateEstimator

    with using_carla_module(fake_carla), tempfile.TemporaryDirectory() as tmp:
        manager = ConfigManager.load(
            _SCENARIOS / "phase1_steady_cruise.yaml",
            set_args=[f"logging.output_root={tmp}", "logging.console_level=CRITICAL",
                      "simulation.max_ticks=40"],
        )
        with SimulationManager(manager) as sim:
            estimator = GroundTruthEstimator(sim.vehicles[1], sim.vehicles[0])
            assert isinstance(estimator, StateEstimator)
            estimator.predict(0.05)
            ego, rel = estimator.update(sim.clock.sim_time)
            assert rel.has_target and rel.gap > 0.0
            assert rel.predecessor_id == sim.vehicles[0].id

            leader_estimator = GroundTruthEstimator(sim.vehicles[0], None)
            _ego, leader_rel = leader_estimator.update(sim.clock.sim_time)
            assert not leader_rel.has_target
            assert leader_rel.gap == math.inf


def test_required_metrics_are_all_reported():
    """The brief names metrics that a summary must contain.

    Gap RMSE, the percentage of time inside the stability band, the energy
    proxy, safety-intervention durations and controller computation time were
    all specified and none was computed. A missing metric is indistinguishable
    from a metric that is zero, so their presence is asserted rather than
    assumed.
    """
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


# --------------------------------------------------------------------------- #
# The leader's Traffic Manager speed authority, and how it is measured
# --------------------------------------------------------------------------- #
class _StubActor:
    """The two calls _update_speed_margin makes on the leader's actor."""

    def __init__(self, reported_limit_kmh: float) -> None:
        self.reported = reported_limit_kmh

    def get_speed_limit(self) -> float:
        return self.reported

    def get_location(self):
        return fake_carla.Location(0.0, 0.0, 0.0)


class _StubMap:
    """A map that posts ``posted`` km/h, or nothing when it is None."""

    def __init__(self, posted_kmh) -> None:
        self.posted = posted_kmh

    def get_waypoint(self, *_args, **_kwargs):
        return self

    def get_landmarks_of_type(self, _distance, _type_id):
        if self.posted is None:
            return []
        return [fake_carla.Landmark(value=self.posted)]


class _StubTrafficManager:
    def __init__(self) -> None:
        self.margins = []

    def global_percentage_speed_difference(self, percent: float) -> None:
        self.margins.append(percent)


def _leader_stub(reported_kmh: float, posted_kmh, target_kmh: float = 80.0):
    """A LeaderAgent with only what the speed-margin path touches."""
    from platoon.agents.platoon_agents import LeaderAgent

    manager = ConfigManager.load(DEFAULT_CONFIG, set_args=[
        f"platoon.target_cruise_kmh={target_kmh}",
    ])
    agent = LeaderAgent.__new__(LeaderAgent)
    agent._config = manager.config
    agent._traffic_manager = _StubTrafficManager()
    agent._carla_map = _StubMap(posted_kmh)
    agent._vehicle = type("V", (), {"actor": _StubActor(reported_kmh)})()
    agent._slowest_limit_kmh = None
    agent._acted_limit_kmh = None
    agent._margin_clamp_warned = False
    return agent


def test_carla_pre_sign_speed_limit_placeholder_is_not_treated_as_the_road():
    """CARLA reports a low placeholder until the vehicle passes a sign.

    Measured on Town04/0.9.16: at one spawn point a platoon injected at
    80 km/h read 90 km/h by the first autopilot tick, while the identical
    platoon started from rest read 30 -- the same road, the same spawn point.
    """
    agent = _leader_stub(reported_kmh=30.0, posted_kmh=90.0)
    assert agent._speed_limit_is_trustworthy(30.0) is False
    assert agent._speed_limit_is_trustworthy(90.0) is True


def test_a_map_that_posts_nothing_leaves_the_reading_trusted():
    """Unknowable must not mean "refuse to size the margin"."""
    agent = _leader_stub(reported_kmh=30.0, posted_kmh=None)
    assert agent._speed_limit_is_trustworthy(30.0) is True


def test_the_placeholder_is_not_latched_for_the_whole_run():
    """The margin is a running MINIMUM, so a placeholder sampled once at spawn
    used to pin the leader's speed authority for the entire run -- and which
    value got pinned depended on whether the vehicle happened to have passed a
    sign during warm-up. Two runs of one config are not comparable when that
    is true."""
    agent = _leader_stub(reported_kmh=30.0, posted_kmh=90.0)

    agent._update_speed_margin()                      # still the placeholder
    assert agent._traffic_manager.margins == [], (
        "sized the margin from CARLA's pre-sign placeholder"
    )
    assert agent._slowest_limit_kmh is None

    agent._vehicle.actor.reported = 90.0              # sign passed
    agent._update_speed_margin()
    assert agent._slowest_limit_kmh == 90.0
    # 90 km/h carries the commanded 80 with no margin needed.
    assert agent._traffic_manager.margins == [0.0]


def test_a_genuinely_slow_road_is_still_sized_for():
    """Rejecting the placeholder must not reject a real low limit."""
    agent = _leader_stub(reported_kmh=30.0, posted_kmh=30.0)
    agent._update_speed_margin()
    assert agent._slowest_limit_kmh == 30.0
    assert agent._traffic_manager.margins, "a real 30 km/h road was ignored"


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
                str(_SCENARIOS / "phase1_steady_cruise.yaml"),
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


def test_a_leader_tracking_its_profile_is_not_reported():
    """The watchdog must stay silent on a healthy run, or it is noise."""
    capture = _CaptureHandler()
    logger = logging.getLogger("platoon.agents.platoon")
    logger.addHandler(capture)
    try:
        with using_carla_module(fake_carla), tempfile.TemporaryDirectory() as tmp:
            _run(tmp, ticks=900)
    finally:
        logger.removeHandler(capture)

    assert "shortfall" not in " ".join(capture.messages).lower()


# --------------------------------------------------------------------------- #
# Collisions as a reported outcome
# --------------------------------------------------------------------------- #
def test_a_collision_reaches_the_telemetry_and_the_summary():
    """"Did the platoon actually crash" must be recorded, not inferred.

    TelemetryRecord.collision existed but nothing ever populated it, so every
    run wrote the column empty and no KPI could see it. The only evidence of a
    crash was min_gap going negative -- and that has an innocent second cause:
    the bumper-to-bumper projection also goes negative when a follower falls
    far behind on a bend (utils.geometry.bumper_to_bumper_gap). A safety study
    cannot leave its headline outcome ambiguous with a geometry artefact.
    """
    with using_carla_module(fake_carla), tempfile.TemporaryDirectory() as tmp:
        manager = ConfigManager.load(
            str(_SCENARIOS / "phase1_steady_cruise.yaml"),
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


def test_a_leader_dragged_off_its_profile_before_the_kpi_window_is_reported():
    """The fault that actually occurred, and that the window gate hid.

    Measured on Town04/0.9.16: with the leader on Traffic Manager autopilot,
    it was pulled from 21.95 m/s to 9.74 m/s within 2 s of the start while
    commanding full throttle, the followers ran into it, and it had recovered
    before the 15 s KPI window opened -- so min_gap reported a healthy 11.59 m
    and nothing flagged the run. Arming the check when the leader has once
    reached its target catches this wherever in the run it happens.
    """
    capture = _CaptureHandler()
    logger = logging.getLogger("platoon.agents.platoon")
    logger.addHandler(capture)
    try:
        with using_carla_module(fake_carla), tempfile.TemporaryDirectory() as tmp:
            manager = ConfigManager.load(
                str(_SCENARIOS / "phase1_steady_cruise.yaml"),
                set_args=[
                    f"logging.output_root={tmp}",
                    "logging.console_level=CRITICAL",
                    "simulation.max_ticks=400",
                    # Far beyond the run, so nothing is armed by the window.
                    "experiment.kpi_settle_s=900.0",
                ],
            )
            with SimulationManager(manager) as sim:
                pipeline = PlatoonPipeline(
                    sim.vehicles, manager.config, sim.world.get_map(),
                    profile_start_time=sim.clock.sim_time,
                )
                for _ in range(60):                 # reach cruise
                    pipeline.tick(sim.tick())
                assert pipeline._leader_reached_target, "leader never got to cruise"
                # Something outside the controller drags the leader down and
                # holds it there, exactly as the Traffic Manager did.
                for _ in range(200):
                    sim.leader.actor.set_target_velocity(
                        fake_carla.Vector3D(2.0, 0.0, 0.0)
                    )
                    pipeline.tick(sim.tick())
    finally:
        logger.removeHandler(capture)

    messages = " ".join(capture.messages).lower()
    assert "shortfall" in messages, (
        f"a leader dragged off its profile before the KPI window was not "
        f"reported; captured: {messages[:300]!r}"
    )
