"""Seeding, determinism enforcement and profiling."""

from __future__ import annotations

import importlib.util
import math
import sys
from pathlib import Path
from types import SimpleNamespace

from conftest import *  # noqa: F401,F403

from platoon.core.exceptions import DeterminismError
from platoon.simulation.clock import SimClock
from platoon.utils.seeding import SeedManager, derive_seed
from platoon.utils.timing import TickProfiler


def _load_script(module_name: str):
    script = Path(__file__).resolve().parents[1] / "scripts" / f"{module_name}.py"
    spec = importlib.util.spec_from_file_location(module_name, script)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _raises(exc_type, fn, *args, **kwargs) -> bool:
    try:
        fn(*args, **kwargs)
    except exc_type:
        return True
    except Exception:
        return False
    return False


# Seeding
def test_derived_seeds_are_reproducible_across_processes():
    """BLAKE2b, not Python's salted hash(), or reproducibility breaks silently."""
    assert derive_seed(42, "v2v_channel") == derive_seed(42, "v2v_channel")
    assert derive_seed(42, "v2v_channel") != derive_seed(43, "v2v_channel")


def test_components_get_independent_streams():
    """Enabling V2V dropout must not shift the sensor-noise sequence."""
    seeds = SeedManager(master_seed=42)
    assert seeds.seed_for("radar_noise") != seeds.seed_for("v2v_channel")

    a = SeedManager(42).rng("radar_noise").random(20)
    b = SeedManager(42).rng("radar_noise").random(20)
    c = SeedManager(42).rng("v2v_channel").random(20)
    assert (a == b).all()          # reproducible
    assert not (a == c).all()      # independent


def test_repetitions_are_distinct_but_reproducible():
    """Replicates for the Evaluation statistics must differ, and repeat."""
    rep0 = SeedManager(42, repetition=0)
    rep1 = SeedManager(42, repetition=1)
    assert rep0.effective_seed != rep1.effective_seed
    assert rep1.effective_seed == SeedManager(42, repetition=1).effective_seed
    assert rep0.seed_for("v2v_channel") != rep1.seed_for("v2v_channel")


def test_traffic_manager_seed_respects_an_explicit_override():
    seeds = SeedManager(42)
    assert seeds.traffic_manager_seed(1234) == 1234
    assert seeds.traffic_manager_seed() == seeds.seed_for("traffic_manager")


def test_negative_seed_is_rejected():
    assert _raises(ValueError, SeedManager, -1)


# Clock determinism
def test_clock_derives_time_from_tick_count_not_accumulation():
    clock = SimClock(0.05)
    for i in range(1000):
        clock.advance(frame=i + 1, elapsed_seconds=i * 0.05, server_delta=0.05)
    assert math.isclose(clock.sim_time, 50.0, rel_tol=0, abs_tol=1e-12)
    assert clock.tick == 1000


def test_frame_skip_raises_in_strict_mode():
    """A second client ticking the same server would double-advance time."""
    clock = SimClock(0.05, strict=True)
    clock.advance(frame=10, elapsed_seconds=0.0, server_delta=None)
    assert _raises(
        DeterminismError, clock.advance, frame=12, elapsed_seconds=0.10, server_delta=0.05
    )


def test_timestep_divergence_raises_in_strict_mode():
    clock = SimClock(0.05, strict=True)
    clock.advance(frame=1, elapsed_seconds=0.0, server_delta=None)
    assert _raises(
        DeterminismError, clock.advance, frame=2, elapsed_seconds=0.075, server_delta=0.075
    )


def test_lenient_mode_counts_violations_instead_of_raising():
    clock = SimClock(0.05, strict=False)
    clock.advance(frame=1, elapsed_seconds=0.0, server_delta=None)
    clock.advance(frame=5, elapsed_seconds=0.05, server_delta=0.05)   # frame skip
    assert clock.violations == 1
    assert clock.tick == 2


def test_clock_reset_clears_all_state():
    clock = SimClock(0.05)
    clock.advance(
        frame=1, elapsed_seconds=0.0, server_delta=None, platform_time=123.0
    )
    clock.reset()
    assert clock.tick == 0 and clock.sim_time == 0.0 and clock.frame is None
    assert clock.snapshot().platform_time == 0.0
    assert clock.violations == 0


# Profiling
def test_profiler_reports_sections_and_real_time_factor():
    profiler = TickProfiler(enabled=True)
    for _ in range(10):
        profiler.begin_tick()
        with profiler.section("control"):
            sum(range(500))
        profiler.end_tick()

    stats = profiler.stats("control")
    assert stats is not None and stats.count == 10
    assert profiler.stats("tick_total").count == 10

    # A trivial workload must be far inside a 50 ms budget.
    assert profiler.stats("tick_total").real_time_factor(0.05) < 1.0
    assert "real_time_factor_p95" in profiler.summary(0.05)["tick_total"]


def test_realtime_overrun_is_a_nonfatal_warning_by_default(capsys):
    setup = _load_script("check_carla_setup")
    report = setup.Report()

    report.check("simulation correctness", True)
    report.performance("per-tick compute", False, "50.59 ms of 50 ms")

    assert report.all_passed
    assert "1 passed, 1 warning, 0 failures" in report.summary()
    assert "WARN" in capsys.readouterr().out


def test_strict_realtime_makes_the_same_overrun_fatal(capsys):
    setup = _load_script("check_carla_setup")
    report = setup.Report()

    report.performance("per-tick compute", False, strict=True)

    assert not report.all_passed
    assert "0 warnings, 1 failure" in report.summary()
    assert "FAIL" in capsys.readouterr().out


def test_reproduction_runner_reports_warning_and_continues(monkeypatch, capsys):
    reproduce = _load_script("reproduce_results")
    connection = reproduce.LiveCase("connection", "check_carla_setup.py")
    experiment = reproduce.LiveCase("experiment", "experiment.py")
    monkeypatch.setattr(reproduce, "CASES", (connection, experiment))
    calls = []

    def run_case(case, strict_realtime=False):
        calls.append((case.name, strict_realtime))
        status = "WARN" if case is connection else "PASS"
        return reproduce.CaseResult(case, status, 0, 0.1)

    monkeypatch.setattr(reproduce, "_run", run_case)

    assert reproduce.main([]) == 0
    assert [name for name, _strict in calls] == ["connection", "experiment"]
    output = capsys.readouterr().out
    assert "Warnings (non-fatal)" in output
    assert "Summary: 1 passed, 1 warning, 0 findings, 0 failures." in output


def test_reproduction_runner_detects_warning_and_forwards_strict_realtime(
    monkeypatch, capsys
):
    reproduce = _load_script("reproduce_results")
    case = reproduce.LiveCase("connection", "check_carla_setup.py")
    completed = SimpleNamespace(
        returncode=0,
        stdout="  [WARN] per-tick compute fits the timestep budget\n",
    )
    monkeypatch.setattr(reproduce.subprocess, "run", lambda *args, **kwargs: completed)

    result = reproduce._run(case)

    assert result.status == "WARN"
    assert "--strict-realtime" in reproduce._command(case, strict_realtime=True)
    assert "WARN" in capsys.readouterr().out


def test_reproduction_runner_keeps_infrastructure_failure_fatal(monkeypatch, capsys):
    reproduce = _load_script("reproduce_results")
    connection = reproduce.LiveCase("connection", "check_carla_setup.py")
    experiment = reproduce.LiveCase("not reached", "experiment.py")
    monkeypatch.setattr(reproduce, "CASES", (connection, experiment))
    calls = []

    def fail_connection(case, strict_realtime=False):
        calls.append(case.name)
        return reproduce.CaseResult(case, "FAIL", 1, 0.1)

    monkeypatch.setattr(reproduce, "_run", fail_connection)

    assert reproduce.main([]) == 1
    assert calls == ["connection"]
    assert "remaining experiments were not run" in capsys.readouterr().out

