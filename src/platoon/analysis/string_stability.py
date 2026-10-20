"""String stability measurement.

The project's headline metric. A platoon is **string stable** if a disturbance
introduced by the leader decays as it propagates down the string, and unstable
if it grows — in which case a platoon long enough will always eventually
collide, regardless of how well any individual vehicle tracks its target.

Definition used here
--------------------
String stability is a property of the spacing-error propagation transfer
function

    Gamma(jw) = E_i(jw) / E_{i-1}(jw)

where ``E_i`` is the spacing error of the *i*-th follower. The platoon is
string stable when ``|Gamma(jw)| < 1`` for all frequencies of interest.

Measured, not derived
---------------------
``Gamma`` could be written down analytically for a linear model of this system.
It is deliberately *measured* instead, because the real loop contains a
saturating actuator, a nonlinear pedal map, a jerk limiter, a Kalman filter, a
quantised communication link and a discrete-time controller. An analytic result
would describe a system that is not the one under test; the measurement
describes the one that is.

Why a sinusoid and not a step
-----------------------------
String stability is frequency dependent, and a step excites every frequency at
once. Phase 1 demonstrated exactly why this matters: at identical gains a
leader *step* produced a peak-error ratio of 0.886 — apparently stable — while
a *sinusoid* at 0.067 Hz produced a gain of 1.05 — actually unstable. A step's
peak-error ratio is not ``|Gamma|`` and cannot substitute for it.

Amplitude extraction
--------------------
The response amplitude is obtained by projecting the error signal onto the
excitation frequency (a single-bin DFT), rather than by taking peak-to-peak.
Peak-to-peak is corrupted by any transient, drift or noise in the window; the
projection rejects everything outside the excitation bin, which is the whole
reason for using a single-frequency input.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

__all__ = [
    "harmonic_amplitude",
    "error_gain",
    "StringStabilityResult",
    "analyse_platoon",
]


def _finite(samples: Sequence[float]) -> List[Tuple[int, float]]:
    """Finite samples, each PAIRED WITH ITS ORIGINAL INDEX.

    A single infinity poisons the whole transform: the amplitude, every gain
    derived from it and the stability verdict all become NaN, and the report
    then says "UNSTABLE" for what is actually a measurement failure. A gap
    error is infinite when a follower has no tracked target, which is a real
    condition worth excluding rather than propagating.

    The index must survive the exclusion. This returned a bare list, and
    :func:`harmonic_amplitude` then used each sample's POSITION IN THAT LIST as
    its time, so every sample after a dropout was projected as though it had
    arrived ``k*dt`` earlier than it did. That is a time warp, not a gap: it
    rotates the phase of the remainder of the record against the excitation and
    silently biases the amplitude the whole metric is built on. Measured on a
    clean 2 m sinusoid at the standard 0.067 Hz excitation, a 2 s dropout --
    well within the ``estimation.max_dropout_ticks`` the tracker tolerates --
    shifted the recovered amplitude by 4.3%.
    """
    return [(i, v) for i, v in enumerate(samples) if math.isfinite(v)]


def harmonic_amplitude(
    samples: Sequence[float], dt: float, frequency_hz: float
) -> Tuple[float, float]:
    """Amplitude and phase of ``samples`` at a single frequency.

    Single-bin DFT: the signal is projected onto ``cos`` and ``sin`` at the
    excitation frequency, which rejects drift, transients and broadband noise
    outside that bin. Returns ``(amplitude, phase_radians)``.

    The mean is removed first so a constant spacing offset — which every
    follower has, and which carries no information about *propagation* —
    cannot inflate the amplitude.
    """
    finite = _finite(samples)
    n = len(finite)
    if n < 4:
        return 0.0, 0.0
    mean = sum(value for _index, value in finite) / n
    omega = 2.0 * math.pi * frequency_hz

    # Least-squares projection onto cos and sin at the excitation frequency,
    # rather than the textbook (2/N) DFT normalisation.
    #
    # The two are IDENTICAL on a complete record over whole periods, where the
    # basis is orthogonal and sum(cos^2) = sum(sin^2) = N/2, sum(cos*sin) = 0.
    # They differ exactly where this metric is used in anger: with samples
    # missing, the (2/N) scaling still assumes a complete record, so a dropout
    # biases the recovered amplitude by however much the surviving samples
    # happen to over- or under-represent each phase. The normal equations use
    # the basis actually sampled and stay unbiased. Measured on a clean 2 m
    # tone with a 5 s hole: (2/N) drifts ~2.9%, least squares stays inside 0.1%.
    cos_cos = sin_sin = cos_sin = 0.0
    x_cos = x_sin = 0.0
    for index, value in finite:
        # The ORIGINAL index: a retained sample keeps the time it was taken at,
        # so a dropout leaves a hole in the record rather than shifting
        # everything after it earlier. See _finite.
        angle = omega * index * dt
        cos_a, sin_a = math.cos(angle), math.sin(angle)
        centred = value - mean
        cos_cos += cos_a * cos_a
        sin_sin += sin_a * sin_a
        cos_sin += cos_a * sin_a
        x_cos += centred * cos_a
        x_sin += centred * sin_a

    determinant = cos_cos * sin_sin - cos_sin * cos_sin
    if abs(determinant) < 1e-12:
        # Degenerate basis: too few samples, or a frequency at which cos and
        # sin are indistinguishable over this record. Fall back rather than
        # divide by ~0 and report a vast amplitude.
        return 0.0, 0.0
    a = (x_cos * sin_sin - x_sin * cos_sin) / determinant
    b = (x_sin * cos_cos - x_cos * cos_sin) / determinant
    # Returned in the original (real, imag) convention: x ~= a*cos + b*sin.
    return math.hypot(a, b), math.atan2(-b, a)


def error_gain(
    upstream: Sequence[float],
    downstream: Sequence[float],
    dt: float,
    frequency_hz: float,
) -> float:
    """``|Gamma|`` between two consecutive followers' spacing errors.

    Below 1 means the disturbance decays along the string.
    """
    upstream_amplitude, _ = harmonic_amplitude(upstream, dt, frequency_hz)
    downstream_amplitude, _ = harmonic_amplitude(downstream, dt, frequency_hz)
    if upstream_amplitude < 1e-9:
        return float("nan")
    return downstream_amplitude / upstream_amplitude


@dataclass(frozen=True, slots=True)
class StringStabilityResult:
    """Outcome of one excitation frequency."""

    frequency_hz: float
    #: Spacing-error amplitude at each follower index, metres.
    amplitudes: Dict[int, float]
    #: Pairwise gains between consecutive followers.
    gains: Dict[int, float]
    #: Worst pairwise gain; the value the stability verdict is made on.
    peak_gain: float
    #: Geometric mean gain, a less noise-sensitive summary across the string.
    mean_gain: float
    samples: int

    @property
    def string_stable(self) -> bool:
        return self.peak_gain < 1.0

    def to_dict(self) -> Dict[str, object]:
        return {
            "frequency_hz": round(self.frequency_hz, 5),
            "amplitudes_m": {str(k): round(v, 5) for k, v in self.amplitudes.items()},
            "gains": {str(k): round(v, 5) for k, v in self.gains.items()},
            "peak_gain": round(self.peak_gain, 5),
            "mean_gain": round(self.mean_gain, 5),
            "string_stable": self.string_stable,
            "samples": self.samples,
        }


def analyse_platoon(
    error_traces: Dict[int, Sequence[float]],
    dt: float,
    frequency_hz: float,
) -> StringStabilityResult:
    """Measure the error gain along a platoon at one excitation frequency.

    Args:
        error_traces: ``{follower_index: spacing_error_samples}``. Index 1 is
            the first follower. Traces must be time-aligned and cover a whole
            number of excitation periods (see :func:`whole_periods`).
        dt: Sample interval, seconds.
        frequency_hz: Excitation frequency.
    """
    indices = sorted(error_traces)
    if len(indices) < 2:
        raise ValueError(
            "string stability is a property of propagation between vehicles; "
            "at least two followers are required"
        )

    amplitudes = {
        index: harmonic_amplitude(error_traces[index], dt, frequency_hz)[0]
        for index in indices
    }

    gains: Dict[int, float] = {}
    for upstream, downstream in zip(indices, indices[1:]):
        if amplitudes[upstream] < 1e-9:
            continue
        gains[downstream] = amplitudes[downstream] / amplitudes[upstream]

    values = [g for g in gains.values() if math.isfinite(g) and g > 0.0]
    peak = max(values) if values else float("nan")
    # Geometric mean: gains compose multiplicatively along the string, so the
    # arithmetic mean would not correspond to any physical quantity.
    mean = (
        math.exp(sum(math.log(g) for g in values) / len(values))
        if values else float("nan")
    )

    return StringStabilityResult(
        frequency_hz=frequency_hz,
        amplitudes=amplitudes,
        gains=gains,
        peak_gain=peak,
        mean_gain=mean,
        samples=len(next(iter(error_traces.values()))),
    )


def whole_periods(
    samples: Sequence[float], dt: float, frequency_hz: float
) -> List[float]:
    """Truncate a trace to a whole number of excitation periods.

    A partial final period leaks energy into neighbouring DFT bins (spectral
    leakage) and biases the measured amplitude. Truncating is preferable to
    windowing here because the excitation is a pure tone of known frequency and
    the record is long, so discarding at most one period costs almost nothing.
    """
    period_samples = 1.0 / (frequency_hz * dt)
    if period_samples < 4:
        return list(samples)

    # Round to the nearest whole sample count when the period is (within
    # floating-point tolerance) an exact number of samples. Truncating the raw
    # float loses one sample per period -- 1/(0.1*0.05) evaluates to
    # 199.99999999999997, so int() gives 199 -- and that deficit accumulates
    # across periods until it reintroduces exactly the spectral leakage this
    # function exists to remove.
    nearest = round(period_samples)
    if nearest >= 4 and abs(period_samples - nearest) < 1e-6:
        period_samples = float(nearest)

    periods = int(len(samples) / period_samples + 1e-9)
    return list(samples[: int(round(periods * period_samples))])
