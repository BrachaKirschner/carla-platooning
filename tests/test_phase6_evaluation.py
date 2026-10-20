"""Phase 6: statistics, experiment runner, and the ablation harness."""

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


# --------------------------------------------------------------------------- #
# Statistics: validated against known distributions
# --------------------------------------------------------------------------- #
def test_t_interval_achieves_nominal_coverage_at_small_n():
    """The claim that justifies using t rather than the normal approximation."""
    rng = np.random.default_rng(0)
    hits = sum(
        1 for _ in range(3000)
        if (s := summarise("x", rng.normal(10.0, 2.0, 5))).ci_low <= 10.0 <= s.ci_high
    )
    coverage = hits / 3000
    assert 0.93 <= coverage <= 0.97, f"coverage {coverage}"


def test_normal_approximation_would_undercover():
    """Measured, not assumed: this is why the t critical values are tabulated."""
    rng = np.random.default_rng(0)
    hits = 0
    for _ in range(3000):
        values = rng.normal(10.0, 2.0, 5)
        half = 1.96 * values.std(ddof=1) / math.sqrt(5)
        hits += values.mean() - half <= 10.0 <= values.mean() + half
    assert hits / 3000 < 0.90


def test_summary_uses_the_sample_standard_deviation():
    """These are samples from a population of possible seeds, not the
    population itself."""
    values = [1.0, 2.0, 3.0, 4.0, 5.0]
    summary = summarise("x", values)
    assert math.isclose(summary.std, float(np.std(values, ddof=1)))
    assert math.isclose(summary.mean, 3.0)


def test_summary_handles_degenerate_samples():
    assert summarise("x", []).n == 0
    single = summarise("x", [4.0])
    assert single.n == 1 and single.ci_low == single.ci_high == 4.0
    assert math.isnan(summarise("x", []).mean)


def test_summary_ignores_non_finite_values():
    summary = summarise("x", [1.0, float("inf"), 3.0, float("nan")])
    assert summary.n == 2 and math.isclose(summary.mean, 2.0)


def test_format_always_carries_an_interval():
    """The uncertainty must be impossible to omit from a reported number."""
    text = summarise("x", [1.0, 2.0, 3.0]).format()
    assert "+/-" in text and "n=3" in text


def test_bootstrap_is_seeded_and_reproducible():
    """Reproducibility is the requirement; seed sensitivity is checked on a
    sample large enough for two seeds not to select identical percentiles by
    coincidence, which they can on a handful of discrete values."""
    values = [1.0, 5.0, 2.0, 8.0, 3.0]
    assert bootstrap_interval(values, seed=7) == bootstrap_interval(values, seed=7)

    rng = np.random.default_rng(11)
    larger = list(rng.normal(0.0, 1.0, 40))
    assert bootstrap_interval(larger, seed=7) != bootstrap_interval(larger, seed=8)


def test_bootstrap_brackets_the_mean():
    rng = np.random.default_rng(3)
    values = rng.normal(5.0, 1.0, 30)
    low, high = bootstrap_interval(values, seed=1)
    assert low < values.mean() < high


def test_summary_records_whether_it_bootstrapped():
    assert summarise("x", [1.0, 2.0, 3.0], bootstrap=True).bootstrapped
    assert not summarise("x", [1.0, 2.0, 3.0]).bootstrapped


# --------------------------------------------------------------------------- #
# Paired comparison
# --------------------------------------------------------------------------- #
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


def test_mismatched_lengths_are_rejected():
    """Conditions must be run on the same repetitions."""
    assert _raises(ValueError, paired_comparison, "m", [1.0, 2.0], [1.0])


def test_effect_size_is_guarded_against_vanishing_spread():
    """A constant difference gives zero spread; dividing by it yielded a
    Cohen's d of order 1e15 that read as a real number."""
    base = [1.0, 2.0, 3.0, 4.0]
    result = paired_comparison("m", [v + 1.0 for v in base], base)
    assert result.cohens_d == math.inf and result.effect == "undefined"
    identical = paired_comparison("m", base, base)
    assert identical.cohens_d == 0.0 and identical.effect == "negligible"


def test_effect_size_labels_match_convention():
    def labelled(d: float) -> str:
        return PairedResult("m", 5, 0, 0, 0, 0, 0, d).effect

    assert labelled(0.1) == "negligible"
    assert labelled(0.3) == "small"
    assert labelled(0.6) == "medium"
    assert labelled(1.5) == "large"


def test_paired_comparison_drops_non_finite_pairs():
    result = paired_comparison("m", [1.0, float("nan"), 3.0], [0.0, 1.0, 1.0])
    assert result.n == 2


# --------------------------------------------------------------------------- #
# Experiment runner
# --------------------------------------------------------------------------- #
def _base() -> ConfigManager:
    return ConfigManager.load(_SCENARIOS / "phase3_steady_cruise.yaml")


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


def test_conditions_produce_distinct_config_hashes():
    base = _base()
    a = Condition("a", {"control.longitudinal.kff": 0.0}).apply(base, 0)
    b = Condition("b", {"control.longitudinal.kff": 0.55}).apply(base, 0)
    assert a.hash != b.hash


def test_runner_collects_metrics_in_repetition_order():
    """Pairing relies on index i being the same seed in both conditions."""
    base = _base()
    seen: List[int] = []

    def execute(manager, repetition):
        seen.append(repetition)
        return {"x": float(repetition)}

    runner = ExperimentRunner(base, execute, repetitions=4)
    runner.run([Condition("c", {})])
    assert runner.metric_series("c", "x") == [0.0, 1.0, 2.0, 3.0]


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


def test_an_invalid_condition_is_recorded_not_raised():
    """It will fail for every repetition, so it must be distinguishable."""
    base = _base()
    runner = ExperimentRunner(base, lambda m, r: {"x": 1.0}, repetitions=2)
    runner.run([Condition("bad", {"platoon.size": 99})])
    assert runner.failure_rate() == 1.0
    assert "invalid condition" in runner.failures[0].error


def test_runner_rejects_zero_repetitions():
    assert _raises(ValueError, ExperimentRunner, _base(), lambda m, r: {}, 0)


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


def test_metric_series_is_empty_for_an_unknown_condition():
    runner = ExperimentRunner(_base(), lambda m, r: {"x": 1.0}, repetitions=2)
    runner.run([Condition("a", {})])
    assert runner.metric_series("missing", "x") == []
    assert runner.metric_series("a", "missing") == []


# --------------------------------------------------------------------------- #
# Sensor noise must vary with the repetition
# --------------------------------------------------------------------------- #
def test_repetitions_draw_different_sensor_noise():
    """Seeding radar noise from the vehicle role alone made every repetition
    identical, so repetitions measured nothing -- caught by an ablation
    reporting a +/-0.000 confidence interval."""
    from platoon.agents.platoon import PlatoonPipeline
    from platoon.agents.platoon import PlatoonPipeline
    from platoon.comms.channel import V2VChannelModel
    from platoon.sensors.factory import attach_sensors
    from platoon.simulation.simulation_manager import SimulationManager

    def gap_trace(master_seed: int) -> List[float]:
        with using_carla_module(fake_carla), tempfile.TemporaryDirectory() as tmp:
            manager = ConfigManager.load(
                _SCENARIOS / "phase3_steady_cruise.yaml",
                set_args=[f"logging.output_root={tmp}",
                          "logging.console_level=CRITICAL",
                          "simulation.max_ticks=250",
                          f"seed.master_seed={master_seed}"],
            )
            config = manager.config
            trace: List[float] = []
            with SimulationManager(manager) as sim:
                channel = V2VChannelModel(config.v2v, rng=sim.seeds.rng("v2v_channel"))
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
                )
                while sim.should_continue():
                    snapshot = sim.tick()
                    for record in pipeline.tick(snapshot):
                        if record.platoon_index == 1 and record.gap is not None:
                            trace.append(round(record.gap, 9))
            return trace

    assert gap_trace(42) != gap_trace(1042), "repetitions draw identical noise"
    assert gap_trace(42) == gap_trace(42), "the same seed is not reproducible"


# --------------------------------------------------------------------------- #
# Ablation definitions
# --------------------------------------------------------------------------- #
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


def test_every_ablation_condition_is_a_valid_configuration():
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "run_ablations", Path(DEFAULT_CONFIG).parents[1] / "scripts" / "run_ablations.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    base = ConfigManager.load(_SCENARIOS / "phase6_ablation_base.yaml")
    for name, (_question, conditions) in module.STUDIES.items():
        for condition in conditions:
            condition.apply(base, 0)          # must not raise


def test_ablation_base_config_loads():
    manager = ConfigManager.load(_SCENARIOS / "phase6_ablation_base.yaml")
    config = manager.config
    # The reference condition is the full system: every ablation reverts from
    # here, so a regression in the baseline would silently shift every result.
    assert config.estimation.estimator == "fused"
    assert config.control.planner == "fsm"
    assert config.control.safety_monitor == "ttc"
    assert config.control.longitudinal.controller == "cacc"
    assert config.leader.profile == "step", "a disturbance is needed for resolution"


# --------------------------------------------------------------------------- #
# Contract test across every config-selected component combination
# --------------------------------------------------------------------------- #
def test_every_component_combination_actually_runs():
    """Every combination of the config-swappable components must execute.

    An independent review raised the concern that components wired at runtime
    from config strings could pass validation and then fail late on some
    untested path. That is a legitimate worry for this design -- the estimator,
    planner, controller and safety monitor are all selected by string -- and it
    deserves a test rather than an argument.

    3 estimators x 3 planners x 2 controllers x 2 governors = 36 combinations,
    each run through a real pipeline rather than merely constructed. Validation
    alone would not catch a component that builds and then misbehaves on its
    first tick.
    """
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
