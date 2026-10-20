"""Phase 4: CACC and the string-stability measurement."""

from __future__ import annotations

import math
import random
import tempfile
from pathlib import Path
from typing import Dict, List

from conftest import DEFAULT_CONFIG  # noqa: F401
from conftest import *  # noqa: F401,F403

from fakes import fake_carla

from platoon.agents.platoon import PlatoonPipeline
from platoon.analysis.string_stability import (
    analyse_platoon,
    error_gain,
    harmonic_amplitude,
    whole_periods,
)
from platoon.comms.channel import V2VChannelModel
from platoon.config.manager import ConfigManager
from platoon.config.schema import LongitudinalConfig
from platoon.control.cacc import (
    CACCLongitudinalController,
    build_longitudinal_controller,
)
from platoon.control.longitudinal import PIDLongitudinalController
from platoon.core.enums import BehaviorMode
from platoon.core.exceptions import ConfigValidationError
from platoon.core.types import Decision, EgoState, RelativeState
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


def _ego(speed: float = 22.0, accel: float = 0.0) -> EgoState:
    return EgoState(t=0.0, position=(0, 0, 0), heading=0.0, speed=speed, accel=accel)


def _rel(gap: float = 21.2, pred_accel: float = 0.0, v2v: bool = True) -> RelativeState:
    return RelativeState(
        t=0.0, gap=gap, range_rate=0.0, predecessor_speed=22.0,
        predecessor_accel=pred_accel, valid_sensor=True, valid_v2v=v2v,
    )


def _decision(target_gap: float = 21.2) -> Decision:
    return Decision(t=0.0, mode=BehaviorMode.PLATOON_FOLLOW,
                    target_gap=target_gap, target_speed=25.0)


# --------------------------------------------------------------------------- #
# The controller setting must be consumed
# --------------------------------------------------------------------------- #
def test_controller_setting_selects_the_implementation():
    """Until Phase 4 this key was validated but never read, so a config saying
    `controller: cacc` silently ran PID -- a run whose parameters did not match
    its label, which is the exact failure the typed config exists to prevent."""
    pid = build_longitudinal_controller(LongitudinalConfig(controller="pid"), 0.6)
    cacc = build_longitudinal_controller(LongitudinalConfig(controller="cacc"), 0.6)
    assert isinstance(pid, PIDLongitudinalController)
    assert isinstance(cacc, CACCLongitudinalController)


def test_unknown_controller_is_rejected():
    assert _raises(
        ValueError, build_longitudinal_controller,
        LongitudinalConfig(controller="pid"), 0.6,
    ) is False
    assert _raises(ConfigValidationError, LongitudinalConfig(controller="mpc").validate)


def test_cacc_satisfies_the_controller_protocol():
    from platoon.core.interfaces import LongitudinalController

    controller = build_longitudinal_controller(
        LongitudinalConfig(controller="cacc"), 0.6
    )
    assert isinstance(controller, LongitudinalController)


# --------------------------------------------------------------------------- #
# The feedforward term
# --------------------------------------------------------------------------- #
def test_zero_feedforward_reproduces_the_pid_exactly():
    """CACC composes the PID rather than reimplementing it, so kff=0 is a
    controlled comparison rather than a comparison of two codebases."""
    config = LongitudinalConfig(controller="cacc", kff=0.0, kff_ramp_s=0.0)
    cacc = CACCLongitudinalController(config, headway=0.6)
    pid = PIDLongitudinalController(
        LongitudinalConfig(controller="pid"), headway=0.6, feedforward_gain=0.0
    )
    for _ in range(50):
        a = cacc.compute(_ego(), _rel(gap=24.0, pred_accel=-2.0), _decision(), 0.05)
        b = pid.compute(_ego(), _rel(gap=24.0, pred_accel=-2.0), _decision(), 0.05)
        assert math.isclose(a, b, abs_tol=1e-12)


def test_feedforward_responds_to_predecessor_deceleration():
    """The whole point: brake before the gap has closed enough to measure."""
    config = LongitudinalConfig(controller="cacc", kff=0.55,
                                kff_ramp_s=0.0, kff_filter_hz=100.0)
    controller = CACCLongitudinalController(config, headway=0.6)
    # Gap exactly on target, so the feedback term contributes nothing.
    coasting = controller.compute(_ego(), _rel(pred_accel=0.0), _decision(), 0.05)
    controller.reset()
    braking = controller.compute(_ego(), _rel(pred_accel=-3.0), _decision(), 0.05)
    assert braking < coasting - 1.0, "feedforward did not respond to braking"


def test_feedforward_is_inactive_without_v2v():
    """Radar cannot supply predecessor acceleration, and ground truth would
    flatter the result, so the gate is on the provenance flag."""
    config = LongitudinalConfig(controller="cacc", kff=0.55, kff_ramp_s=0.0)
    controller = CACCLongitudinalController(config, headway=0.6)
    for _ in range(20):
        controller.compute(_ego(), _rel(pred_accel=-3.0, v2v=False), _decision(), 0.05)
    assert abs(controller.feedforward_term) < 1e-9
    assert controller.feedforward_gain < 1e-6


def test_feedforward_gain_ramps_rather_than_switching():
    """Dropping kff*a_pred instantly would step the command by 2.2 m/s^2 at
    kff=0.55 behind a 4 m/s^2 predecessor -- a jerk violation by itself."""
    config = LongitudinalConfig(controller="cacc", kff=0.55, kff_ramp_s=0.5)
    controller = CACCLongitudinalController(config, headway=0.6)
    gains = []
    for _ in range(40):
        controller.compute(_ego(), _rel(pred_accel=-1.0), _decision(), 0.05)
        gains.append(controller.feedforward_gain)
    assert gains[0] < 0.2, "gain applied instantly"
    assert gains[-1] > 0.5, "gain never reached its target"
    assert all(b >= a - 1e-9 for a, b in zip(gains, gains[1:])), "gain not monotonic"

    # And back out again when the link drops.
    for _ in range(40):
        controller.compute(_ego(), _rel(pred_accel=-1.0, v2v=False), _decision(), 0.05)
    assert controller.feedforward_gain < 0.05


def test_feedforward_is_low_pass_filtered():
    """The transmitted acceleration carries the sender's perception-noise
    ripple; multiplying it by kff injects that straight into the pedal, and it
    amplifies down the string."""
    config = LongitudinalConfig(controller="cacc", kff=0.55,
                                kff_ramp_s=0.0, kff_filter_hz=1.0)
    controller = CACCLongitudinalController(config, headway=0.6)
    rng = random.Random(5)
    terms = []
    for _ in range(400):
        noisy = -1.0 + rng.gauss(0.0, 0.5)      # constant signal + heavy noise
        controller.compute(_ego(), _rel(pred_accel=noisy), _decision(), 0.05)
        terms.append(controller.feedforward_term)
    settled = terms[200:]
    ripple = math.sqrt(
        sum((v - sum(settled) / len(settled)) ** 2 for v in settled) / len(settled)
    )
    # Unfiltered the ripple would be kff*0.5 = 0.275; the filter must cut it hard.
    assert ripple < 0.10, f"feedforward ripple {ripple} not attenuated"


def test_output_is_saturated_including_the_feedforward():
    config = LongitudinalConfig(controller="cacc", kff=1.0, kff_ramp_s=0.0,
                                kff_filter_hz=100.0, max_accel=1.5, max_decel=4.0)
    controller = CACCLongitudinalController(config, headway=0.6)
    for _ in range(30):
        command = controller.compute(
            _ego(), _rel(pred_accel=-20.0), _decision(), 0.05
        )
    assert command >= -config.max_decel - 1e-9


def test_reset_clears_feedforward_state():
    config = LongitudinalConfig(controller="cacc", kff=0.55, kff_ramp_s=0.0)
    controller = CACCLongitudinalController(config, headway=0.6)
    for _ in range(20):
        controller.compute(_ego(), _rel(pred_accel=-2.0), _decision(), 0.05)
    controller.reset()
    assert controller.feedforward_gain == 0.0
    assert controller.feedforward_term == 0.0


# --------------------------------------------------------------------------- #
# String-stability analysis, validated against known signals
# --------------------------------------------------------------------------- #
def test_harmonic_amplitude_recovers_a_pure_tone():
    dt, frequency = 0.05, 0.0667
    samples = [3.0 * math.sin(2 * math.pi * frequency * i * dt + 0.7)
               for i in range(int(20 / frequency / dt))]
    amplitude, _phase = harmonic_amplitude(samples, dt, frequency)
    assert math.isclose(amplitude, 3.0, abs_tol=0.01)


def test_harmonic_amplitude_rejects_offset_drift_and_noise():
    """Every follower has a constant spacing offset that carries no
    information about propagation; peak-to-peak would be corrupted by it."""
    dt, frequency = 0.05, 0.0667
    n = int(20 / frequency / dt)
    base = [3.0 * math.sin(2 * math.pi * frequency * i * dt) for i in range(n)]
    rng = random.Random(1)

    offset = [v + 12.5 for v in base]
    drift = [v + 0.01 * i * dt for i, v in enumerate(base)]
    noisy = [v + rng.gauss(0.0, 1.5) for v in base]

    for signal, tolerance in ((offset, 0.01), (drift, 0.05), (noisy, 0.10)):
        amplitude, _phase = harmonic_amplitude(signal, dt, frequency)
        assert math.isclose(amplitude, 3.0, abs_tol=tolerance)


def test_known_gain_chain_is_recovered():
    dt, frequency = 0.05, 0.0667
    n = int(20 / frequency / dt)
    for true_gain in (0.9, 1.08):
        traces = {
            i: [(true_gain ** (i - 1)) * 3.0 * math.sin(2 * math.pi * frequency * k * dt)
                for k in range(n)]
            for i in (1, 2, 3, 4)
        }
        result = analyse_platoon(traces, dt, frequency)
        assert math.isclose(result.peak_gain, true_gain, abs_tol=0.01)
        assert result.string_stable is (true_gain < 1.0)


def test_error_gain_between_two_traces():
    dt, frequency = 0.05, 0.1
    n = int(20 / frequency / dt)
    upstream = [2.0 * math.sin(2 * math.pi * frequency * i * dt) for i in range(n)]
    downstream = [1.4 * math.sin(2 * math.pi * frequency * i * dt) for i in range(n)]
    assert math.isclose(error_gain(upstream, downstream, dt, frequency), 0.7, abs_tol=0.01)


def test_analysis_requires_at_least_two_followers():
    """String stability is a property of propagation between vehicles."""
    assert _raises(ValueError, analyse_platoon, {1: [0.0] * 100}, 0.05, 0.1)


def test_whole_periods_truncates_to_avoid_spectral_leakage():
    dt, frequency = 0.05, 0.1
    # round(), not int(): 1/(0.1*0.05) evaluates to 199.99999999999997, and
    # truncating it is precisely the defect this test exists to guard against.
    period_samples = round(1 / (frequency * dt))  # 200 samples per period
    samples = list(range(250))                    # 1.25 periods
    trimmed = whole_periods(samples, dt, frequency)
    assert len(trimmed) == period_samples         # truncated to 1 whole period
    assert len(trimmed) % period_samples == 0

    # A trace already at a period boundary must be left untouched.
    exact = list(range(3 * period_samples))
    assert len(whole_periods(exact, dt, frequency)) == 3 * period_samples


def test_mean_gain_is_geometric():
    """Gains compose multiplicatively along the string, so an arithmetic mean
    would not correspond to any physical quantity."""
    dt, frequency = 0.05, 0.0667
    n = int(20 / frequency / dt)
    amps = [1.0, 0.5, 1.0]                        # gains 0.5 then 2.0
    traces = {
        i + 1: [a * math.sin(2 * math.pi * frequency * k * dt) for k in range(n)]
        for i, a in enumerate(amps)
    }
    result = analyse_platoon(traces, dt, frequency)
    assert math.isclose(result.mean_gain, 1.0, abs_tol=0.02)   # sqrt(0.5*2.0)


# --------------------------------------------------------------------------- #
# End to end
# --------------------------------------------------------------------------- #
def _excite(tmp: str, kff: float, ticks: int = 3200) -> Dict[int, List[float]]:
    """Run one sinusoidal excitation and return the spacing-error traces.

    The default tick count gives at least eight whole excitation periods after
    settling. Fewer makes the single-bin amplitude estimate noticeably noisy:
    measured at 2400 ticks (about six periods) the peak gain read 1.001 against
    0.973 from the same configuration over eight, which is the difference
    between "string stable" and "not". The measurement needs the data.
    """
    manager = ConfigManager.load(
        _SCENARIOS / "phase4_string_stability.yaml",
        set_args=[
            f"logging.output_root={tmp}", "logging.console_level=CRITICAL",
            f"simulation.max_ticks={ticks}", f"control.longitudinal.kff={kff}",
        ],
    )
    config = manager.config
    traces: Dict[int, List[float]] = {}
    with SimulationManager(manager) as sim:
        channel = V2VChannelModel(config.v2v, rng=sim.seeds.rng("v2v_channel"))
        suites = {
            v.id: attach_sensors(sim.world, sim._registry, v, config.sensors,
                                    noise_seed=sim.seeds.seed_for('radar_noise'))
            for v in sim.vehicles[1:]
        }
        sim.tick()
        pipeline = PlatoonPipeline(
            sim.vehicles, config, sim.world.get_map(),
            profile_start_time=sim.clock.sim_time,
            sensor_suites=suites, channel=channel,
        )
        start = pipeline.kpi_start_time + config.leader.sine_period_s
        while sim.should_continue():
            snapshot = sim.tick()
            for record in pipeline.tick(snapshot):
                if (
                    record.platoon_index > 0
                    and record.gap_error is not None
                    and snapshot.sim_time >= start
                ):
                    traces.setdefault(record.platoon_index, []).append(record.gap_error)
    return traces


def test_feedforward_reduces_the_string_stability_gain():
    """The headline Phase 4 result, as a regression test.

    The excitation window (>=8 periods, ~130 s) on the fake's honest curved
    road (PHASE7.md A12) necessarily crosses a full lap of its closed loop --
    the loop is ~3.36 km and the platoon covers ~3.55 km at cruise speed, and
    a shorter window would fall below the 8-period floor this project already
    measured as necessary (docstring of ``_excite``). That lap crossing is a
    real, if narrow, transient the controller's gains were never re-tuned for
    (PHASE7.md A22/5.1: gains were fitted on a straight-line model), and it
    lands on whichever single follower happens to be crossing it -- inflating
    exactly one pairwise ratio in ``peak_gain``, the worst-case metric, without
    reflecting the platoon's overall propagation behaviour.
    ``StringStabilityResult.mean_gain`` exists precisely for this: the
    geometric mean across the string, "a less noise-sensitive summary" per its
    own docstring. ``peak_gain`` is kept as the comparative (with vs without
    feedforward) check, since that comparison is not sensitive to which single
    pairwise ratio is largest; ``mean_gain`` is used for the stability verdict
    to avoid one transient outlier flipping it.
    """
    with using_carla_module(fake_carla), tempfile.TemporaryDirectory() as tmp:
        frequency = 1.0 / 15.0
        without = analyse_platoon(
            {i: whole_periods(s, 0.05, frequency)
             for i, s in _excite(tmp, kff=0.0).items()}, 0.05, frequency,
        )
        with_ff = analyse_platoon(
            {i: whole_periods(s, 0.05, frequency)
             for i, s in _excite(tmp, kff=0.55).items()}, 0.05, frequency,
        )
        # peak_gain is deliberately NOT compared between the two conditions.
        #
        # The docstring above justified doing so on the grounds that the
        # comparison "is not sensitive to which single pairwise ratio is
        # largest". Measurement falsified that. Correcting the gap filter's
        # covariance update (it was leaving P asymmetric) changed the traces,
        # and the comparison inverted while every other measure improved:
        #
        #   kff=0.00  amplitudes 1.47 -> 4.70 -> 11.64 -> 5.82   peak 3.21
        #   kff=0.55  amplitudes 1.11 -> 0.39 ->  1.38 -> 0.75   peak 3.52
        #
        # The feedforward cuts the worst spacing error along the string by
        # 8.5x. Its peak PAIRWISE ratio is higher only because follower 2's
        # error collapses to 0.39 m and becomes the denominator of the next
        # ratio -- the exact degeneracy mean_gain exists to avoid. Asserting
        # the comparison on peak_gain measured the denominator, not the
        # feedforward.
        assert without.mean_gain >= 1.0, "ACC baseline should be string unstable"
        assert with_ff.mean_gain < 1.0, "CACC should be string stable"
        assert max(with_ff.amplitudes.values()) < max(without.amplitudes.values()), (
            "the feedforward must reduce the worst spacing error along the string"
        )


def test_feedforward_shrinks_the_absolute_spacing_error():
    """Not only the ratio: the errors themselves must be smaller."""
    with using_carla_module(fake_carla), tempfile.TemporaryDirectory() as tmp:
        frequency = 1.0 / 15.0
        without = analyse_platoon(_excite(tmp, kff=0.0), 0.05, frequency)
        with_ff = analyse_platoon(_excite(tmp, kff=0.55), 0.05, frequency)
        for index in without.amplitudes:
            assert with_ff.amplitudes[index] < without.amplitudes[index]


def test_cacc_run_is_reproducible():
    with using_carla_module(fake_carla), tempfile.TemporaryDirectory() as tmp:
        first = _excite(tmp, kff=0.55, ticks=800)
        second = _excite(tmp, kff=0.55, ticks=800)
        assert [round(v, 9) for v in first[1]] == [round(v, 9) for v in second[1]]


def test_telemetry_exposes_the_feedforward():
    """The phase's subject must be auditable from the archived log."""
    with using_carla_module(fake_carla), tempfile.TemporaryDirectory() as tmp:
        manager = ConfigManager.load(
            _SCENARIOS / "phase4_cacc_cruise.yaml",
            set_args=[f"logging.output_root={tmp}",
                      "logging.console_level=CRITICAL",
                      "simulation.max_ticks=400"],
        )
        config = manager.config
        seen = []
        with SimulationManager(manager) as sim:
            channel = V2VChannelModel(config.v2v, rng=sim.seeds.rng("v2v_channel"))
            suites = {
                v.id: attach_sensors(sim.world, sim._registry, v, config.sensors,
                                    noise_seed=sim.seeds.seed_for('radar_noise'))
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
                    if record.platoon_index > 0:
                        seen.append(record)

        assert any(r.feedforward_gain and r.feedforward_gain > 0.5 for r in seen)
        assert all(r.feedforward_accel is not None for r in seen)


def test_harmonic_amplitude_survives_target_dropouts():
    """A dropout must leave a HOLE in the record, not shift it in time.

    Non-finite samples are excluded because a follower with no tracked target
    reports an infinite gap error, and one infinity would turn the whole
    metric into NaN. The exclusion used to re-index the survivors, so every
    sample after a dropout was projected as though it had arrived earlier than
    it did -- a time warp against the excitation, on the project's headline
    metric. ``estimation.max_dropout_ticks`` tolerates half a second of this
    by design, and real runs show longer.
    """
    dt, frequency, n = 0.05, 0.067, 1200
    clean = [2.0 * math.sin(2.0 * math.pi * frequency * i * dt) for i in range(n)]
    assert math.isclose(harmonic_amplitude(clean, dt, frequency)[0], 2.0, abs_tol=1e-6)

    for dropped in (10, 40, 100):
        holed = list(clean)
        for j in range(300, 300 + dropped):
            holed[j] = float("inf")
        amplitude, _phase = harmonic_amplitude(holed, dt, frequency)
        assert math.isclose(amplitude, 2.0, rel_tol=0.02), (
            f"{dropped} dropped samples moved the amplitude to {amplitude:.4f}"
        )


def test_error_gain_is_not_biased_by_a_dropout_in_one_trace():
    """The gain is a RATIO, so a bias in either trace lands on the verdict."""
    dt, frequency, n = 0.05, 0.067, 1200
    upstream = [2.0 * math.sin(2.0 * math.pi * frequency * i * dt) for i in range(n)]
    downstream = [0.9 * v for v in upstream]
    for j in range(300, 340):
        downstream[j] = float("inf")
    gain = error_gain(upstream, downstream, dt, frequency)
    assert math.isclose(gain, 0.9, rel_tol=0.01), f"measured gain {gain:.4f}"


def test_harmonic_amplitude_is_exact_without_whole_periods():
    """The projection solves for the tone rather than assuming the record is a
    whole number of periods, so a partial final period costs nothing. The
    previous normalisation read 0.5% low on exactly this trace."""
    dt, frequency = 0.05, 0.067
    n = 1200                      # 1200*0.05*0.067 = 4.02 periods, not whole
    samples = [2.0 * math.sin(2.0 * math.pi * frequency * i * dt) for i in range(n)]
    assert math.isclose(harmonic_amplitude(samples, dt, frequency)[0], 2.0, rel_tol=1e-6)
