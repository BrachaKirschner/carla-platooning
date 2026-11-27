"""Tests for statistics, experiment execution, and controller ablations."""

from __future__ import annotations

import math
import tempfile
from pathlib import Path
from typing import Dict, List

import numpy as np

from conftest import DEFAULT_CONFIG  # noqa: F401
from conftest import *  # noqa: F401,F403

from fakes import fake_carla

from platoon.analysis.experiment import Condition, ExperimentRunner, RunOutcome
from platoon.analysis.statistics import (
    PairedResult,
    Summary,
    bootstrap_interval,
    paired_comparison,
    summarise,
)
from platoon.config.manager import ConfigManager
from platoon.core.exceptions import ConfigValidationError
from platoon.simulation.carla_api import using_carla_module

_SCENARIOS = Path(DEFAULT_CONFIG).parent / "scenarios"


def _raises(exc_type, fn, *args, **kwargs) -> bool:
    try:
        fn(*args, **kwargs)
    except exc_type:
        return True
    except Exception:
        return False
    return False


# Statistics: validated against known distributions
def test_t_interval_achieves_nominal_coverage_at_small_n():
    """The claim that justifies using t rather than the normal approximation."""
    rng = np.random.default_rng(0)
    hits = sum(
        1 for _ in range(3000)
        if (s := summarise("x", rng.normal(10.0, 2.0, 5))).ci_low <= 10.0 <= s.ci_high
    )
    coverage = hits / 3000
    assert 0.93 <= coverage <= 0.97, f"coverage {coverage}"


def test_summary_uses_the_sample_standard_deviation():
    """These are samples from a population of possible seeds, not the
    population itself."""
    values = [1.0, 2.0, 3.0, 4.0, 5.0]
    summary = summarise("x", values)
    assert math.isclose(summary.std, float(np.std(values, ddof=1)))
    assert math.isclose(summary.mean, 3.0)


def test_bootstrap_is_seeded_and_reproducible():
    """Reproducibility is the requirement; seed sensitivity is checked on a
    sample large enough for two seeds not to select identical percentiles by
    coincidence, which they can on a handful of discrete values."""
    values = [1.0, 5.0, 2.0, 8.0, 3.0]
    assert bootstrap_interval(values, seed=7) == bootstrap_interval(values, seed=7)

    rng = np.random.default_rng(11)
    larger = list(rng.normal(0.0, 1.0, 40))
    assert bootstrap_interval(larger, seed=7) != bootstrap_interval(larger, seed=8)


def test_paired_comparison_detects_a_known_shift():
    rng = np.random.default_rng(1)
    base = rng.normal(0.0, 1.0, 6)
    result = paired_comparison("m", base + 0.5, base)
    assert math.isclose(result.mean_difference, 0.5, abs_tol=1e-9)
    assert result.significant


def test_paired_comparison_rejects_a_null_effect():
    rng = np.random.default_rng(2)
    result = paired_comparison("m", rng.normal(0, 1, 8), rng.normal(0, 1, 8))
    assert not result.significant
    assert result.effect in ("negligible", "small", "medium", "large")


def test_pairing_removes_between_seed_variance():
    """The reason conditions share seeds: unpaired, this effect is invisible."""
    rng = np.random.default_rng(4)
    seed_effect = rng.normal(0.0, 10.0, 8)       # large shared variation
    a = seed_effect + 0.5
    b = seed_effect
    assert paired_comparison("m", a, b).significant
    # The same data compared without pairing: the shared variance swamps it.
    unpaired_half = 2.365 * float(np.std(np.concatenate([a, b]), ddof=1)) / math.sqrt(8)
    assert abs(float(np.mean(a) - np.mean(b))) < unpaired_half


def _base() -> ConfigManager:
    return ConfigManager.load(_SCENARIOS / "v2v_steady_cruise.yaml")


def test_conditions_share_seeds_across_arms():
    """Repetition r of every condition must use the same derived seed, or the
    comparison is not paired."""
    base = _base()
    a = Condition("a", {"control.longitudinal.kff": 0.0})
    b = Condition("b", {"control.longitudinal.kff": 0.55})
    for repetition in range(3):
        assert (
            a.apply(base, repetition).config.seed.master_seed
            == b.apply(base, repetition).config.seed.master_seed
        )


def test_repetitions_use_different_seeds():
    base = _base()
    condition = Condition("a", {})
    seeds = {condition.apply(base, r).config.seed.master_seed for r in range(5)}
    assert len(seeds) == 5


def test_a_failing_run_does_not_abort_the_sweep():
    """A 200-run sweep must not be lost to one bad seed."""
    base = _base()

    def execute(manager, repetition):
        if repetition == 2:
            raise RuntimeError("bad seed")
        return {"x": 1.0}

    runner = ExperimentRunner(base, execute, repetitions=5)
    runner.run([Condition("c", {})])
    assert len(runner.metric_series("c", "x")) == 4
    assert runner.failure_rate("c") == 0.2
    assert "bad seed" in runner.failures[0].error


def test_report_is_serialisable_and_complete():
    import json

    base = _base()
    runner = ExperimentRunner(base, lambda m, r: {"x": float(r)}, repetitions=2)
    runner.run([Condition("a", {}), Condition("b", {"platoon.size": 4})])
    report = runner.report()
    assert set(report["conditions"]) == {"a", "b"}
    assert report["metrics"] == ["x"]
    assert len(report["runs"]) == 4
    json.dumps(report)      # must round-trip


def test_every_ablation_reverts_exactly_one_axis():
    """A study that changed two things at once would not attribute anything."""
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "run_ablations", Path(DEFAULT_CONFIG).parents[1] / "scripts" / "run_ablations.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    for name, (question, conditions) in module.STUDIES.items():
        assert len(conditions) >= 2, name
        assert question.endswith("?"), f"{name}: state the question"
        keys = [frozenset(c.overrides) for c in conditions]
        # Every arm of a study must vary the same key set.
        assert len(set(keys)) == 1, f"{name}: arms change different keys"


def test_every_component_combination_actually_runs():
    """Every combination of the config-swappable components must execute."""
    import itertools

    from platoon.agents.platoon import PlatoonPipeline
    from platoon.comms.channel import V2VChannelModel
    from platoon.sensors.factory import attach_sensors
    from platoon.simulation.simulation_manager import SimulationManager

    failures = []
    with using_carla_module(fake_carla):
        for estimator, planner, controller, governor in itertools.product(
            ("ground_truth", "sensor", "fused"),
            ("fixed", "comm_aware", "fsm"),
            ("pid", "cacc"),
            ("passthrough", "ttc"),
        ):
            with tempfile.TemporaryDirectory() as tmp:
                args = [
                    f"logging.output_root={tmp}", "logging.console_level=CRITICAL",
                    "simulation.max_ticks=60",
                    f"estimation.estimator={estimator}",
                    f"control.planner={planner}",
                    f"control.longitudinal.controller={controller}",
                    f"control.safety_monitor={governor}",
                ]
                try:
                    manager = ConfigManager.load(DEFAULT_CONFIG, set_args=args)
                    config = manager.config
                    with SimulationManager(manager) as sim:
                        channel = V2VChannelModel(
                            config.v2v, rng=sim.seeds.rng("v2v_channel")
                        )
                        suites = {
                            v.id: attach_sensors(
                                sim.world, sim._registry, v, config.sensors,
                                noise_seed=sim.seeds.seed_for("radar_noise"),
                            )
                            for v in sim.vehicles[1:]
                        }
                        sim.tick()
                        pipeline = PlatoonPipeline(
                            sim.vehicles, config, sim.world.get_map(),
                            profile_start_time=sim.clock.sim_time,
                            sensor_suites=suites, channel=channel,
                            traffic_manager=sim.traffic_manager,
                        )
                        for _ in range(40):
                            pipeline.tick(sim.tick())
                except Exception as exc:  # noqa: BLE001 - the point is to catch any
                    failures.append(
                        f"{estimator}/{planner}/{controller}/{governor}: "
                        f"{type(exc).__name__}: {exc}"
                    )

    assert not failures, "combinations that failed:\n  " + "\n  ".join(failures)


