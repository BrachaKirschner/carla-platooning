"""Seeding, determinism enforcement and profiling."""

from __future__ import annotations

import math

from conftest import *  # noqa: F401,F403

from platoon.core.exceptions import DeterminismError
from platoon.simulation.clock import SimClock
from platoon.utils.seeding import SeedManager, derive_seed
from platoon.utils.timing import TickProfiler


def _raises(exc_type, fn, *args, **kwargs) -> bool:
    try:
        fn(*args, **kwargs)
    except exc_type:
        return True
    except Exception:
        return False
    return False


# --------------------------------------------------------------------------- #
# Seeding
# --------------------------------------------------------------------------- #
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
    """Replicates for the Phase 6 statistics must differ, and repeat."""
    rep0 = SeedManager(42, repetition=0)
    rep1 = SeedManager(42, repetition=1)
    assert rep0.effective_seed != rep1.effective_seed
    assert rep1.effective_seed == SeedManager(42, repetition=1).effective_seed
    assert rep0.seed_for("v2v_channel") != rep1.seed_for("v2v_channel")


def test_traffic_manager_seed_respects_an_explicit_override():
    seeds = SeedManager(42)
    assert seeds.traffic_manager_seed(1234) == 1234
    assert seeds.traffic_manager_seed() == seeds.seed_for("traffic_manager")


def test_issued_seeds_are_recorded_for_metadata():
    seeds = SeedManager(42)
    seeds.rng("radar_noise")
    seeds.rng("v2v_channel")
    assert set(seeds.issued()) == {"radar_noise", "v2v_channel"}


def test_negative_seed_is_rejected():
    assert _raises(ValueError, SeedManager, -1)


# --------------------------------------------------------------------------- #
# Clock determinism
# --------------------------------------------------------------------------- #
def test_clock_derives_time_from_tick_count_not_accumulation():
    """Accumulating float deltas drifts over tens of thousands of ticks."""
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


def test_first_tick_is_exempt_from_the_timestep_check():
    """The delta before settings are applied is not a real violation."""
    clock = SimClock(0.05, strict=True)
    clock.advance(frame=1, elapsed_seconds=0.0, server_delta=None)
    assert clock.tick == 1


def test_clock_reset_clears_all_state():
    clock = SimClock(0.05)
    clock.advance(frame=1, elapsed_seconds=0.0, server_delta=None)
    clock.reset()
    assert clock.tick == 0 and clock.sim_time == 0.0 and clock.frame is None


# --------------------------------------------------------------------------- #
# Profiling
# --------------------------------------------------------------------------- #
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


def test_disabled_profiler_records_nothing():
    profiler = TickProfiler(enabled=False)
    profiler.begin_tick()
    with profiler.section("control"):
        pass
    assert profiler.end_tick() == 0.0
    assert profiler.stats("control") is None
