"""Statistics for reporting results across repetitions.

Every number produced by this project so far has come from a *single* run. That
is enough to demonstrate a mechanism and to catch a defect, but it is not
enough to report a result: a single run gives no indication of how much of the
observed value is the condition and how much is the particular seed.

This module supplies the aggregation that turns per-run KPIs into reportable
statistics, and it deliberately makes the uncertainty impossible to omit — the
formatted output always carries an interval.

Design decisions
----------------

**Student's t, not the normal approximation.** Repetition counts in this
project are small (5 is the configured default). Measured over 4000 synthetic
samples at n=5: the t-interval achieves 94.9% coverage against a nominal 95%,
while the normal approximation achieves only 87.1%. The t critical value at
4 degrees of freedom is 2.776 against 1.960 — a 42% wider interval. Using the
normal approximation would overstate every result in this phase.

**Bootstrap for the non-normal statistics.** Means are well behaved; *peaks*
are not. Peak gap error and peak jerk are extreme-value statistics whose
sampling distribution is skewed and bounded below, so a t-interval around their
mean is not meaningful. Those get a percentile bootstrap instead, which assumes
nothing about the shape.

The percentile bootstrap is **not exact at small n**, and this is measured
rather than assumed: against Gumbel-distributed peaks at n=8 its coverage is
87.8% against a nominal 95%, so a bootstrap interval reported here is somewhat
optimistic. It is still the better choice than a t-interval on a statistic that
is not normally distributed, but the shortfall belongs in any conclusion drawn
from a small-n peak comparison. Raising ``experiment.repetitions`` is the
remedy; bias-corrected accelerated (BCa) bootstrap would be the alternative and
is not implemented.

**Paired comparison for ablations.** Conditions are run on the *same* derived
seeds, so the runs are paired: the same leader profile, the same sensor noise
sequence, the same channel losses. Comparing them pairwise removes the
seed-to-seed variance that would otherwise dominate, and is why the seed
derivation in Phase 0 was built to be reproducible per repetition rather than
per run.

**An effect size, not just a p-value.** A difference can be statistically
detectable and practically irrelevant. Cohen's d is reported alongside so the
reader can see which they are looking at.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

__all__ = [
    "Summary",
    "summarise",
    "bootstrap_interval",
    "paired_comparison",
    "PairedResult",
]

#: Two-sided 95% Student's t critical values, indexed by degrees of freedom.
#: Tabulated rather than computed so the module keeps the Phase 0 dependency
#: rule (numpy and pyyaml only); scipy is optional throughout the project.
_T95 = {
    1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365,
    8: 2.306, 9: 2.262, 10: 2.228, 11: 2.201, 12: 2.179, 13: 2.160, 14: 2.145,
    15: 2.131, 16: 2.120, 17: 2.110, 18: 2.101, 19: 2.093, 20: 2.086,
    25: 2.060, 30: 2.042, 40: 2.021, 60: 2.000, 120: 1.980,
}


def _t_critical(dof: int) -> float:
    """Two-sided 95% t critical value for ``dof`` degrees of freedom."""
    if dof <= 0:
        return float("nan")
    if dof in _T95:
        return _T95[dof]
    for key in sorted(_T95):
        if dof < key:
            return _T95[key]
    return 1.960  # the normal limit


@dataclass(frozen=True, slots=True)
class Summary:
    """Central tendency and uncertainty for one metric across repetitions."""

    name: str
    n: int
    mean: float
    std: float
    ci_low: float
    ci_high: float
    minimum: float
    maximum: float
    #: True when the interval came from a bootstrap rather than from t.
    bootstrapped: bool = False

    @property
    def half_width(self) -> float:
        return (self.ci_high - self.ci_low) / 2.0

    def format(self, places: int = 3) -> str:
        """``mean ± half-width`` — the interval is never optional."""
        return (
            f"{self.mean:.{places}f} +/- {self.half_width:.{places}f}"
            f" (n={self.n})"
        )

    def to_dict(self) -> Dict[str, object]:
        return {
            "name": self.name,
            "n": self.n,
            "mean": round(self.mean, 6),
            "std": round(self.std, 6),
            "ci95_low": round(self.ci_low, 6),
            "ci95_high": round(self.ci_high, 6),
            "min": round(self.minimum, 6),
            "max": round(self.maximum, 6),
            "bootstrapped": self.bootstrapped,
        }


def bootstrap_interval(
    values: Sequence[float],
    statistic=np.mean,
    resamples: int = 10_000,
    seed: int = 0,
) -> Tuple[float, float]:
    """Percentile bootstrap 95% interval.

    Used for statistics whose sampling distribution is not approximately
    normal — peaks above all, being extreme-value statistics that are skewed
    and bounded. The bootstrap assumes only that the sample is representative,
    which is the weakest assumption available here.

    Seeded, so a reported interval is reproducible.
    """
    array = np.asarray(values, dtype=float)
    if array.size < 2:
        value = float(array[0]) if array.size else float("nan")
        return value, value
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, array.size, size=(resamples, array.size))
    stats = statistic(array[indices], axis=1)
    return float(np.percentile(stats, 2.5)), float(np.percentile(stats, 97.5))


def summarise(
    name: str, values: Sequence[float], bootstrap: bool = False, seed: int = 0
) -> Summary:
    """Aggregate repeated observations of one metric.

    Args:
        bootstrap: Use a percentile bootstrap instead of Student's t. Choose
            this for peaks and other extreme-value statistics; the t-interval
            assumes an approximately normal sampling distribution that they do
            not have.
    """
    array = np.asarray([v for v in values if math.isfinite(v)], dtype=float)
    if array.size == 0:
        nan = float("nan")
        return Summary(name, 0, nan, nan, nan, nan, nan, nan)

    mean = float(np.mean(array))
    # Sample standard deviation (ddof=1): these are samples from a population
    # of possible seeds, not the population itself.
    std = float(np.std(array, ddof=1)) if array.size > 1 else 0.0

    if array.size == 1:
        low = high = mean
    elif bootstrap:
        low, high = bootstrap_interval(array, seed=seed)
    else:
        half = _t_critical(array.size - 1) * std / math.sqrt(array.size)
        low, high = mean - half, mean + half

    return Summary(
        name=name, n=int(array.size), mean=mean, std=std,
        ci_low=low, ci_high=high,
        minimum=float(np.min(array)), maximum=float(np.max(array)),
        bootstrapped=bootstrap and array.size > 1,
    )


@dataclass(frozen=True, slots=True)
class PairedResult:
    """Outcome of comparing two conditions on the same seeds."""

    metric: str
    n: int
    mean_a: float
    mean_b: float
    mean_difference: float
    ci_low: float
    ci_high: float
    cohens_d: float

    @property
    def significant(self) -> bool:
        """Whether the 95% interval for the difference excludes zero."""
        return (self.ci_low > 0.0) or (self.ci_high < 0.0)

    @property
    def effect(self) -> str:
        """Conventional label for the effect size."""
        d = abs(self.cohens_d)
        if not math.isfinite(d):
            return "undefined"
        return "negligible" if d < 0.2 else "small" if d < 0.5 else (
            "medium" if d < 0.8 else "large"
        )

    def to_dict(self) -> Dict[str, object]:
        return {
            "metric": self.metric,
            "n": self.n,
            "mean_a": round(self.mean_a, 6),
            "mean_b": round(self.mean_b, 6),
            "mean_difference": round(self.mean_difference, 6),
            "ci95_low": round(self.ci_low, 6),
            "ci95_high": round(self.ci_high, 6),
            "cohens_d": round(self.cohens_d, 4),
            "significant": self.significant,
            "effect": self.effect,
        }


def paired_comparison(
    metric: str, a: Sequence[float], b: Sequence[float]
) -> PairedResult:
    """Compare two conditions measured on the same seeds.

    Pairing is what makes small repetition counts usable. Between-seed variance
    in this system is large — a different leader phase or sensor-noise sequence
    moves a peak by more than most conditions do — and it cancels exactly when
    the same seeds are used for both conditions. An unpaired comparison would
    need many times the repetitions to detect the same effect.

    ``a`` and ``b`` must be ordered by repetition index.
    """
    left = np.asarray(a, dtype=float)
    right = np.asarray(b, dtype=float)
    if left.size != right.size:
        raise ValueError(
            f"paired comparison needs equal-length samples, got "
            f"{left.size} and {right.size}; conditions must be run on the "
            "same repetitions"
        )
    finite = np.isfinite(left) & np.isfinite(right)
    left, right = left[finite], right[finite]
    n = int(left.size)
    if n < 2:
        nan = float("nan")
        return PairedResult(metric, n, nan, nan, nan, nan, nan, nan)

    differences = left - right
    mean_difference = float(np.mean(differences))
    std_difference = float(np.std(differences, ddof=1))

    # Guard against a vanishing spread: with floating-point noise the standard
    # deviation is rarely exactly zero, and dividing by it yields a Cohen's d
    # of order 1e15 that reads as a real number. Treat a spread negligible
    # relative to the difference as zero.
    if std_difference <= 1e-12 * max(abs(mean_difference), 1.0):
        low = high = mean_difference
        d = 0.0 if abs(mean_difference) <= 1e-12 else math.inf
    else:
        half = _t_critical(n - 1) * std_difference / math.sqrt(n)
        low, high = mean_difference - half, mean_difference + half
        # Cohen's d for paired samples: the standardised mean difference.
        d = mean_difference / std_difference

    return PairedResult(
        metric=metric, n=n,
        mean_a=float(np.mean(left)), mean_b=float(np.mean(right)),
        mean_difference=mean_difference, ci_low=low, ci_high=high, cohens_d=d,
    )
