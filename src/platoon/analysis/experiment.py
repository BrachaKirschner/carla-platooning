"""Batch experiment execution.

Runs a grid of experimental conditions across repetitions and collects their
KPIs, so the ablations in Phase 6 are a data-collection exercise rather than a
scripting one.

Two properties make the results usable as evidence rather than anecdote.

**Conditions share seeds.** Repetition *r* of every condition uses the same
derived seed, so the leader profile, the sensor-noise sequence and the channel
loss pattern are identical across conditions. The comparison is therefore
*paired*, and the between-seed variance — which in this system is larger than
most of the effects being measured — cancels. This is the reason
:class:`~platoon.utils.seeding.SeedManager` was built to derive per-repetition
seeds in Phase 0.

**Failures are recorded, not fatal.** A 200-run sweep must not be lost to one
bad seed. A run that raises is captured with its traceback and reported in the
summary; the sweep continues. A condition whose runs mostly fail is a result in
itself, and one that silently vanished would not be.

The runner does not know what a condition *means*. It takes dotted config
overrides and executes them, so a new ablation axis needs no code here — which
is the whole reason every experimental condition in Phases 1–5 was built as a
config value rather than a branch.
"""

from __future__ import annotations

import time
import traceback
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence

from platoon.config.manager import ConfigManager
from platoon.core.exceptions import PlatoonError
from platoon.telemetry.console import get_logger

__all__ = ["Condition", "RunOutcome", "ExperimentRunner"]

_log = get_logger(__name__)


@dataclass(frozen=True)
class Condition:
    """One experimental condition: a label and the overrides that define it."""

    name: str
    overrides: Dict[str, Any] = field(default_factory=dict)
    #: Free-form notes carried into the results, e.g. what the condition tests.
    description: str = ""

    def apply(self, base: ConfigManager, repetition: int) -> ConfigManager:
        """Derive this condition's config for a given repetition."""
        overrides = dict(self.overrides)
        # The repetition index is a *seed* selector, not a parameter: it must
        # change the stochastic draw without changing anything a reader would
        # call a condition.
        overrides["seed.master_seed"] = (
            base.config.seed.master_seed + 1000 * repetition
        )
        return base.derive(**overrides)


@dataclass
class RunOutcome:
    """Result of one (condition, repetition) execution."""

    condition: str
    repetition: int
    config_hash: str
    ok: bool
    metrics: Dict[str, float] = field(default_factory=dict)
    error: str = ""
    wall_clock_s: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        entry: Dict[str, Any] = {
            "condition": self.condition,
            "repetition": self.repetition,
            "config_hash": self.config_hash,
            "ok": self.ok,
            "wall_clock_s": round(self.wall_clock_s, 3),
            "metrics": {k: round(v, 6) for k, v in self.metrics.items()},
        }
        if self.error:
            entry["error"] = self.error
        return entry


class ExperimentRunner:
    """Executes a condition grid and collects per-run metrics."""

    def __init__(
        self,
        base: ConfigManager,
        execute: Callable[[ConfigManager, int], Dict[str, float]],
        repetitions: int = 5,
    ) -> None:
        """
        Args:
            base: Baseline configuration the conditions are derived from.
            execute: Callable taking ``(config_manager, repetition)`` and
                returning a flat metric mapping. Injected rather than
                hard-coded so the runner is testable without a simulator and
                so a new scenario needs no change here.
            repetitions: Seeded replicates per condition.
        """
        if repetitions < 1:
            raise ValueError("repetitions must be at least 1")
        self._base = base
        self._execute = execute
        self._repetitions = repetitions
        self._outcomes: List[RunOutcome] = []

    # -- execution ----------------------------------------------------------- #
    def run(
        self,
        conditions: Sequence[Condition],
        progress: Optional[Callable[[str, int, int], None]] = None,
    ) -> List[RunOutcome]:
        """Execute every condition across every repetition."""
        total = len(conditions) * self._repetitions
        done = 0
        for condition in conditions:
            for repetition in range(self._repetitions):
                done += 1
                if progress:
                    progress(condition.name, done, total)
                self._outcomes.append(self._run_one(condition, repetition))
        return list(self._outcomes)

    def _run_one(self, condition: Condition, repetition: int) -> RunOutcome:
        started = time.perf_counter()
        try:
            manager = condition.apply(self._base, repetition)
        except PlatoonError as exc:
            # An invalid condition is a configuration error, not a run failure,
            # and must be distinguishable: it will fail for every repetition.
            _log.error("condition %r is not a valid configuration: %s",
                       condition.name, exc)
            return RunOutcome(
                condition=condition.name, repetition=repetition,
                config_hash="invalid", ok=False,
                error=f"invalid condition: {exc}",
                wall_clock_s=time.perf_counter() - started,
            )

        try:
            metrics = self._execute(manager, repetition)
            return RunOutcome(
                condition=condition.name, repetition=repetition,
                config_hash=manager.hash, ok=True, metrics=metrics,
                wall_clock_s=time.perf_counter() - started,
            )
        except Exception as exc:  # noqa: BLE001 - a sweep must survive one bad run
            _log.error("run failed: %s rep %d: %s", condition.name, repetition, exc)
            return RunOutcome(
                condition=condition.name, repetition=repetition,
                config_hash=manager.hash, ok=False,
                error=f"{type(exc).__name__}: {exc}\n{traceback.format_exc()}",
                wall_clock_s=time.perf_counter() - started,
            )

    # -- collection ---------------------------------------------------------- #
    def metric_series(self, condition: str, metric: str) -> List[float]:
        """Values of one metric for one condition, ordered by repetition.

        Ordering matters: the paired comparison relies on index *i* being the
        same seed in both conditions.
        """
        selected = [
            o for o in self._outcomes
            if o.condition == condition and o.ok and metric in o.metrics
        ]
        selected.sort(key=lambda o: o.repetition)
        return [o.metrics[metric] for o in selected]

    def conditions(self) -> List[str]:
        seen: List[str] = []
        for outcome in self._outcomes:
            if outcome.condition not in seen:
                seen.append(outcome.condition)
        return seen

    def metrics(self) -> List[str]:
        names: List[str] = []
        for outcome in self._outcomes:
            for key in outcome.metrics:
                if key not in names:
                    names.append(key)
        return sorted(names)

    @property
    def outcomes(self) -> List[RunOutcome]:
        return list(self._outcomes)

    @property
    def failures(self) -> List[RunOutcome]:
        return [o for o in self._outcomes if not o.ok]

    def failure_rate(self, condition: Optional[str] = None) -> float:
        """Fraction of runs that failed, overall or for one condition.

        A condition whose runs mostly fail is a finding, not a gap in the data.
        """
        selected = [
            o for o in self._outcomes
            if condition is None or o.condition == condition
        ]
        if not selected:
            return 0.0
        return sum(1 for o in selected if not o.ok) / len(selected)

    def report(self) -> Dict[str, Any]:
        """Serialisable record of the whole sweep."""
        return {
            "repetitions": self._repetitions,
            "base_config_hash": self._base.hash,
            "conditions": self.conditions(),
            "metrics": self.metrics(),
            "failure_rate": round(self.failure_rate(), 5),
            "runs": [o.to_dict() for o in self._outcomes],
        }
