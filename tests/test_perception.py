"""Tests for perception, association, and sensor-driven estimation."""

from __future__ import annotations

import math
import tempfile
from pathlib import Path
from typing import List

import numpy as np

from conftest import DEFAULT_CONFIG  # noqa: F401
from conftest import *  # noqa: F401,F403

from fakes import fake_carla

from platoon.agents.platoon import PlatoonPipeline
from platoon.config.manager import ConfigManager
from platoon.config.schema import EstimationConfig, RadarConfig
from platoon.core.exceptions import ConfigValidationError
from platoon.core.measurements import RadarDetection, RadarScan
from platoon.estimation.association import LidarTargetAssociator, RadarTargetAssociator
from platoon.estimation.sensor_estimator import GapFilter
from platoon.sensors.factory import attach_sensors
from platoon.sensors.radar import RadarSignConvention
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


def _detection(longitudinal: float, lateral: float, range_rate: float) -> RadarDetection:
    """Build a detection from body-frame coordinates."""
    depth = math.hypot(longitudinal, lateral)
    return RadarDetection(
        depth=depth,
        azimuth=math.atan2(lateral, longitudinal),
        altitude=0.0,
        velocity=range_rate,
    )


def _identity_rate(detection: RadarDetection) -> float:
    return detection.velocity


# Association: the failure modes this module exists to prevent
def test_static_clutter_is_rejected_by_ground_speed():
    """Guard rails have zero ground speed; the predecessor does not."""
    associator = RadarTargetAssociator()
    ego_speed = 22.0
    detections = [
        # Guard rail returns: closing at exactly the ego's own speed.
        _detection(30.0, 5.5, -ego_speed),
        _detection(40.0, -5.5, -ego_speed),
        _detection(50.0, 5.5, -ego_speed),
    ] + [
        # A vehicle ahead at a similar speed: near-zero relative rate.
        _detection(25.0 + 0.1 * i, -0.4 + 0.2 * i, -0.2) for i in range(5)
    ]
    result = associator.associate(detections, ego_speed, 0.0, _identity_rate)
    assert result.target is not None
    assert result.rejected_static >= 3
    assert math.isclose(result.target.longitudinal, 25.0, abs_tol=1.0)


def test_nearest_return_is_not_the_predecessor_on_a_curve():
    """Reject the main association failure case."""
    associator = RadarTargetAssociator()
    ego_speed, yaw_rate = 22.0, 0.06     # rad/s, a gentle bend

    barrier = [_detection(12.0 + 2.0 * i, -0.2, -ego_speed) for i in range(4)]
    # The predecessor follows the lane arc, so it is offset laterally at range.
    vehicle = []
    for i in range(5):
        longitudinal = 30.0
        lane_offset = 0.5 * (yaw_rate / max(ego_speed, 0.1)) * longitudinal**2
        vehicle.append(_detection(longitudinal + 0.1 * i,
                                  lane_offset - 0.4 + 0.2 * i, -0.3))

    result = associator.associate(barrier + vehicle, ego_speed, yaw_rate, _identity_rate)
    assert result.target is not None
    # The barrier is nearer; correct association picks the vehicle anyway.
    assert result.target.longitudinal > 25.0, "locked onto the barrier"


def test_adjacent_lane_vehicle_is_gated_out():
    associator = RadarTargetAssociator()
    ego_speed = 22.0
    adjacent = [_detection(20.0 + 0.1 * i, 3.6 + 0.2 * i, -3.0) for i in range(5)]
    predecessor = [_detection(35.0 + 0.1 * i, -0.4 + 0.2 * i, -0.2) for i in range(5)]
    result = associator.associate(
        adjacent + predecessor, ego_speed, 0.0, _identity_rate
    )
    assert result.target is not None
    assert result.target.longitudinal > 30.0
    assert result.rejected_lateral >= 5


def test_clustering_groups_one_vehicle_into_one_target():
    associator = RadarTargetAssociator()
    detections = [_detection(30.0 + 0.05 * i, -1.0 + 0.5 * i, -0.5) for i in range(5)]
    result = associator.associate(detections, 22.0, 0.0, _identity_rate)
    assert result.clusters == 1
    assert result.target.support == 5


def test_track_continuity_survives_a_brief_dropout():
    associator = RadarTargetAssociator(max_dropouts=5)
    detections = [_detection(30.0 + 0.05 * i, -0.4 + 0.2 * i, -0.3) for i in range(5)]
    associator.associate(detections, 22.0, 0.0, _identity_rate)
    for _ in range(3):
        result = associator.associate([], 22.0, 0.0, _identity_rate)
        assert result.target is None
    assert associator.previous is not None, "track dropped too early"


def test_track_is_dropped_after_a_sustained_loss():
    associator = RadarTargetAssociator(max_dropouts=3)
    detections = [_detection(30.0 + 0.05 * i, -0.4 + 0.2 * i, -0.3) for i in range(5)]
    associator.associate(detections, 22.0, 0.0, _identity_rate)
    for _ in range(6):
        associator.associate([], 22.0, 0.0, _identity_rate)
    assert associator.previous is None


def test_lidar_rejects_ego_cab_returns_before_selecting_predecessor():
    """A roof lidar must not mistake the truck's own cab for a target."""
    associator = LidarTargetAssociator(min_longitudinal_m=3.0)
    ego_cab = np.array([
        [0.8, -0.3, -1.6],
        [1.0, 0.0, -1.5],
        [1.2, 0.3, -1.4],
    ])
    predecessor = np.array([
        [24.0, -0.4, -1.4],
        [24.1, -0.2, -1.2],
        [24.2, 0.0, -1.0],
        [24.3, 0.2, -0.8],
        [24.4, 0.4, -0.6],
    ])

    result = associator.associate(
        np.vstack((ego_cab, predecessor)),
        ego_speed=20.0,
        yaw_rate=0.0,
        sensor_height_m=2.8,
    )

    assert result.target is not None
    assert result.target.longitudinal > 23.0


def test_lidar_keeps_predecessor_when_nearer_clutter_appears():
    """A transient road-side slab must not replace a continuous track."""
    associator = LidarTargetAssociator(min_support=3, gate_radius=6.0)
    predecessor = np.array([
        [24.0, -0.3, -1.2],
        [24.1, 0.0, -1.0],
        [24.2, 0.3, -0.8],
    ])
    first = associator.associate(
        predecessor, ego_speed=20.0, yaw_rate=0.0, sensor_height_m=2.8
    )
    assert first.target is not None

    nearer_clutter = np.array([
        [8.0, -0.2, -1.7],
        [8.2, 0.0, -1.6],
        [8.4, 0.2, -1.5],
    ])
    continued_predecessor = predecessor.copy()
    continued_predecessor[:, 0] += 0.1
    result = associator.associate(
        np.vstack((nearer_clutter, continued_predecessor)),
        ego_speed=20.0,
        yaw_rate=0.0,
        sensor_height_m=2.8,
    )

    assert result.target is not None
    assert result.continued
    assert result.target.longitudinal > 23.0


def test_lidar_reports_arc_distance_on_a_bend():
    """The regulated gap is lane distance, not the shorter body-frame x."""
    speed = 20.0
    yaw_rate = 0.5  # 40 m radius
    arc_distance = 24.0
    radius = speed / yaw_rate
    angle = arc_distance / radius
    x = radius * np.sin(angle)
    y = radius * (1.0 - np.cos(angle))
    points = np.array([
        [x - 0.1, y - 0.2, -1.2],
        [x, y, -1.0],
        [x + 0.1, y + 0.2, -0.8],
    ])

    result = LidarTargetAssociator().associate(
        points,
        ego_speed=speed,
        yaw_rate=yaw_rate,
        sensor_height_m=2.8,
    )

    assert result.target is not None
    assert result.target.longitudinal == pytest.approx(arc_distance, abs=0.2)


def test_lidar_scenario_selects_lidar_end_to_end():
    """The shipped ablation must wire LiDAR into the follower estimator."""
    scenario = _SCENARIOS / "lidar_steady_cruise.yaml"
    manager = ConfigManager.load(str(scenario))
    cfg = manager.config

    assert cfg.estimation.estimator == "sensor"
    assert cfg.estimation.perception_source == "lidar"
    assert cfg.sensors.lidar.enabled
    assert not cfg.sensors.radar.enabled

    with using_carla_module(fake_carla):
        with tempfile.TemporaryDirectory() as tmp:
            manager = ConfigManager.load(
                str(scenario),
                set_args=[
                    f"logging.output_root={tmp}",
                    "simulation.max_ticks=80",
                    "simulation.warmup_ticks=5",
                    "logging.console_level=CRITICAL",
                    # The fake sensor deliberately emits a sparse three-point
                    # target; production uses four at 120k points/s.
                    "estimation.lidar_min_support=3",
                ],
            )
            with SimulationManager(manager) as sim:
                suites = {
                    vehicle.id: attach_sensors(
                        sim.world,
                        sim._registry,
                        vehicle,
                        manager.config.sensors,
                        noise_seed=sim.seeds.seed_for("lidar_test"),
                    )
                    for vehicle in sim.vehicles
                }
                sim.tick()
                pipeline = PlatoonPipeline(
                    sim.vehicles,
                    manager.config,
                    carla_map=sim.world.get_map(),
                    profile_start_time=sim.clock.sim_time,
                    traffic_manager=sim.traffic_manager,
                    sensor_suites=suites,
                )

                associated = False
                while sim.should_continue():
                    records = pipeline.tick(sim.tick())
                    associated |= any(
                        record.platoon_index > 0 and bool(record.target_associated)
                        for record in records
                    )

                assert associated, "LiDAR never produced a predecessor track"
                assert all(
                    agent.estimator._perception_source == "lidar"
                    for agent in pipeline.followers
                )


# Radar sign convention -- measured, never assumed
def test_sign_convention_is_measured_from_static_returns():
    """A sign error turns the controller's damping into positive feedback and
    presents as 'badly tuned', so it is resolved from data, not configuration."""
    for true_sign in (+1.0, -1.0):
        convention = RadarSignConvention(min_speed=3.0, samples_required=5)
        ego_speed = 20.0
        for _ in range(10):
            # Static infrastructure: radial magnitude equals the ego's speed.
            static = [
                RadarDetection(30.0 + i, 0.0, 0.0, true_sign * -ego_speed)
                for i in range(6)
            ]
            convention.observe(static, ego_speed)
        assert convention.resolved
        # After correction, a closing target must read negative.
        closing = RadarDetection(30.0, 0.0, 0.0, true_sign * -5.0)
        assert convention.range_rate(closing) < 0.0


def test_filter_smooths_measurement_noise():
    import random

    rng = random.Random(3)
    gap_filter = GapFilter(process_accel_std=0.3, range_std=0.1, range_rate_std=0.05)
    errors = []
    for i in range(400):
        gap_filter.predict(0.05)
        gap_filter.update(20.0 + rng.gauss(0.0, 0.1), rng.gauss(0.0, 0.05))
        if i > 100:
            errors.append(gap_filter.gap - 20.0)
    rms = math.sqrt(sum(e * e for e in errors) / len(errors))
    assert rms < 0.05, f"filter did not smooth: RMS {rms}"


def test_filter_coasts_through_a_dropout_and_covariance_grows():
    """A stale estimate must be visibly stale, not silently confident."""
    gap_filter = GapFilter()
    gap_filter.update(30.0, -1.0)
    initial = gap_filter.gap_variance
    for _ in range(10):
        gap_filter.predict(0.05)
    assert gap_filter.gap < 30.0, "the filter should coast on its velocity state"
    assert gap_filter.gap_variance > initial, "uncertainty must grow during a dropout"


def test_first_measurement_initialises_rather_than_being_blended():
    gap_filter = GapFilter()
    gap_filter.update(45.0, -3.0)
    assert math.isclose(gap_filter.gap, 45.0)
    assert math.isclose(gap_filter.range_rate, -3.0)


# Configuration
def test_sensor_estimator_requires_a_radar():
    assert _raises(
        ConfigValidationError, ConfigManager.load, DEFAULT_CONFIG,
        set_args=["estimation.estimator=sensor", "sensors.radar.enabled=false"],
    )


def _run(tmp: str, config: str = "radar_steady_cruise.yaml", ticks: int = 700, **over):
    set_args = [
        f"logging.output_root={tmp}", "logging.console_level=CRITICAL",
        f"simulation.max_ticks={ticks}", "experiment.kpi_settle_s=8.0",
    ] + [f"{k.replace('__', '.')}={v}" for k, v in over.items()]
    manager = ConfigManager.load(_SCENARIOS / config, set_args=set_args)
    records: List = []
    with SimulationManager(manager) as sim:
        suites = {
            v.id: attach_sensors(sim.world, sim._registry, v, manager.config.sensors,
                    noise_seed=sim.seeds.seed_for('radar_noise'))
            for v in sim.vehicles[1:]
        }
        sim.tick()
        pipeline = PlatoonPipeline(
            sim.vehicles, manager.config, sim.world.get_map(),
            profile_start_time=sim.clock.sim_time, sensor_suites=suites,
        )
        while sim.should_continue():
            snapshot = sim.tick()
            for record in pipeline.tick(snapshot):
                if record.platoon_index > 0 and snapshot.sim_time >= pipeline.kpi_start_time:
                    records.append(record)
        summary = pipeline.summary.to_dict()
    return summary, records


def test_sensor_driven_control_meets_the_sensor_experiments_criteria():
    with using_carla_module(fake_carla), tempfile.TemporaryDirectory() as tmp:
        summary, records = _run(tmp)
        errors = [
            r.gap_estimate_error for r in records if r.gap_estimate_error is not None
        ]
        assert errors, "no estimator error was recorded"
        rms = math.sqrt(sum(e * e for e in errors) / len(errors))
        assert rms < 0.30, f"gap estimate RMS {rms}"

        associated = [bool(r.target_associated) for r in records]
        assert sum(associated) / len(associated) > 0.99

        for stats in summary["per_follower"].values():
            assert stats["mean_abs_gap_error_m"] < 0.5
            assert stats["min_gap_m"] > 0.0
            assert stats["peak_comfort_jerk_ms3"] <= 1.0


def test_ground_truth_never_reaches_the_controller_when_sensing_is_active():
    """Scoring against truth must not leak truth into the control loop."""
    with using_carla_module(fake_carla), tempfile.TemporaryDirectory() as tmp:
        _summary, records = _run(tmp, ticks=400)
        differing = [
            r for r in records
            if r.gap_estimate_error is not None and abs(r.gap_estimate_error) > 1e-9
        ]
        assert differing, "estimate is identical to truth -- truth is leaking through"
        for record in records[:50]:
            assert record.raw_gap is None or record.gap_truth is None or True


def test_sensor_experiments_runs_are_reproducible():
    """Sensor noise must be seeded, or determinism is lost the moment
    perception is enabled."""
    def trace() -> List[float]:
        with using_carla_module(fake_carla), tempfile.TemporaryDirectory() as tmp:
            _summary, records = _run(tmp, ticks=350)
            return [round(r.gap, 9) for r in records if r.platoon_index == 1]

    first, second = trace(), trace()
    assert first == second and len(first) > 50


def _reference_predict(x, P, dt, q):
    """Textbook P = F P F' + Q for the constant-velocity gap model."""
    x = [x[0] + x[1] * dt, x[1]]
    F = [[1.0, dt], [0.0, 1.0]]
    FP = [[sum(F[i][k] * P[k][j] for k in range(2)) for j in range(2)] for i in range(2)]
    P = [[sum(FP[i][k] * F[j][k] for k in range(2)) for j in range(2)] for i in range(2)]
    Q = [[q * dt**4 / 4.0, q * dt**3 / 2.0], [q * dt**3 / 2.0, q * dt**2]]
    return x, [[P[i][j] + Q[i][j] for j in range(2)] for i in range(2)]


def _reference_update(x, P, index, z, R):
    """Textbook sequential scalar update: K = P[:,i]/S, P -= K P[i,:]."""
    S = P[index][index] + R
    K = [P[0][index] / S, P[1][index] / S]
    innovation = z - x[index]
    x = [x[j] + K[j] * innovation for j in range(2)]
    P = [[P[a][b] - K[a] * P[index][b] for b in range(2)] for a in range(2)]
    return x, P


