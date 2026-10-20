#!/usr/bin/env python3
"""Phase 6: the ablation study.

Every phase of this project retained at least one component *specifically* as a
control condition — the ground-truth estimator, the fixed-mode planner, the
pass-through governor, the constant-distance spacing policy, the PID
controller. None was a development shortcut; each exists so that the
contribution of the thing that replaced it can be measured rather than
asserted. This script is where that debt is collected.

Five ablations, each isolating one component by reverting exactly one axis:

* **perception** — ground truth vs radar vs radar+V2V
* **feedforward** — the CACC term at 0 (i.e. ACC) vs its design value
* **spacing policy** — constant time headway vs the string-unstable constant
  distance baseline
* **planner** — fixed-mode vs the tactical FSM
* **governor** — pass-through vs the TTC monitor

Each condition is run over seeded repetitions, and conditions share seeds so
the comparison is paired: the same leader profile, sensor noise and channel
losses in both arms. Results are reported as mean ± 95% CI with an effect size,
never as a single number.

Usage:
    python scripts/run_ablations.py --offline
    python scripts/run_ablations.py --offline --repetitions 5
    python scripts/run_ablations.py --offline --study feedforward --out results.json
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from contextlib import nullcontext
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_ROOT / "src"))

from platoon.agents.platoon import PlatoonPipeline                   # noqa: E402
from platoon.analysis.experiment import Condition, ExperimentRunner  # noqa: E402
from platoon.analysis.statistics import paired_comparison, summarise  # noqa: E402
from platoon.comms.channel import V2VChannelModel                    # noqa: E402
from platoon.config.manager import ConfigManager                     # noqa: E402
from platoon.core.exceptions import PlatoonError                     # noqa: E402
from platoon.sensors.factory import attach_sensors                   # noqa: E402
from platoon.simulation.simulation_manager import SimulationManager  # noqa: E402

GREEN, RED, YELLOW, BOLD, DIM, RESET = (
    "\033[32m", "\033[31m", "\033[33m", "\033[1m", "\033[2m", "\033[0m"
)

#: Metrics judged as "lower is better" when reporting which arm won.
_LOWER_IS_BETTER = {
    "mean_abs_gap_error", "peak_abs_gap_error", "peak_comfort_jerk",
    "peak_decel", "gap_estimate_rms",
}

#: Metrics reported without a better/worse verdict, because their direction is
#: not interpretable in isolation. ``safety_interventions`` is the clearest
#: case: in the governor ablation it is the *treatment*, not an outcome, and
#: calling more interventions "worse" would read the experiment backwards. In
#: the spacing ablation the same number is a damning outcome. The direction
#: depends on the study, so the script reports the value and leaves the reading
#: to the analyst.
_DESCRIPTIVE = {"safety_interventions", "min_gap"}

#: The ablations. Each reverts exactly ONE axis, so the difference is
#: attributable. The control arm is listed first in every pair.
STUDIES: Dict[str, Tuple[str, List[Condition]]] = {
    "perception": (
        "What does measurement cost, and what does V2V recover?",
        [
            Condition("ground_truth", {"estimation.estimator": "ground_truth",
                                       "control.longitudinal.kff": 0.0},
                      "exact state: the controller in isolation"),
            Condition("radar", {"estimation.estimator": "sensor",
                                "control.longitudinal.kff": 0.0},
                      "radar only: the cost of perception"),
            Condition("radar_v2v", {"estimation.estimator": "fused",
                                    "control.longitudinal.kff": 0.0},
                      "fused, feedforward still off: isolates estimation"),
        ],
    ),
    "feedforward": (
        "What does the CACC feedforward buy?",
        [
            Condition("acc", {"control.longitudinal.kff": 0.0},
                      "ACC baseline: feedback only"),
            Condition("cacc", {"control.longitudinal.kff": 0.55},
                      "CACC: predecessor-acceleration feedforward"),
        ],
    ),
    "spacing": (
        "Is constant time headway better than constant distance?",
        [
            Condition("constant_distance",
                      {"spacing.policy": "constant_distance"},
                      "the string-unstable baseline retained since Phase 0"),
            Condition("time_headway", {"spacing.policy": "constant_time_headway"},
                      "the project default"),
        ],
    ),
    "planner": (
        "What does the tactical FSM contribute?",
        [
            Condition("fixed_mode", {"control.planner": "fixed"},
                      "no tactical logic: the Phase 1 planner"),
            Condition("fsm", {"control.planner": "fsm"},
                      "the Phase 5 behaviour FSM"),
        ],
    ),
    # NOTE: this study overrides the base scenario. On the benign leader step
    # the governor never triggers, so both arms are identical and the study
    # measures nothing. It is run on a hard braking event instead -- the only
    # regime in which an emergency governor has anything to contribute.
    "governor": (
        "What does the independent safety governor contribute under hard braking?",
        [
            Condition("no_governor",
                      {"control.safety_monitor": "passthrough",
                       "leader.profile": "brake",
                       "leader.brake_decel": 4.0,
                       "leader.brake_duration_s": 5.0},
                      "the 'no governor' control condition"),
            Condition("ttc_governor",
                      {"control.safety_monitor": "ttc",
                       "leader.profile": "brake",
                       "leader.brake_decel": 4.0,
                       "leader.brake_duration_s": 5.0},
                      "constant-deceleration TTC monitor"),
        ],
    ),
}


def _offline_context():
    sys.path.insert(0, str(_ROOT / "tests"))
    from fakes import fake_carla

    from platoon.simulation.carla_api import using_carla_module

    return using_carla_module(fake_carla)


def _execute(manager: ConfigManager, repetition: int) -> Dict[str, float]:
    """Run one simulation and return its KPIs as a flat mapping.

    Injected into the runner rather than built into it, so the runner stays
    testable without a simulator and a new scenario needs no change there.
    """
    config = manager.config
    estimate_errors: List[float] = []

    with SimulationManager(manager, repetition=repetition) as sim:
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
            traffic_manager=sim.traffic_manager,
            sensor_suites=suites, channel=channel,
        )
        while sim.should_continue():
            snapshot = sim.tick()
            for record in pipeline.tick(snapshot):
                if (
                    record.platoon_index > 0
                    and record.gap_estimate_error is not None
                    and snapshot.sim_time >= pipeline.kpi_start_time
                ):
                    estimate_errors.append(record.gap_estimate_error)
        summary = pipeline.summary.to_dict()

    followers = summary["per_follower"]
    if not followers:
        raise PlatoonError("no follower KPIs were produced")

    def worst(key: str) -> float:
        return max(stats[key] for stats in followers.values())

    metrics = {
        "mean_abs_gap_error": worst("mean_abs_gap_error_m"),
        "peak_abs_gap_error": worst("peak_abs_gap_error_m"),
        "peak_comfort_jerk": worst("p99_comfort_jerk_ms3"),
        "peak_decel": worst("peak_decel_ms2"),
        "min_gap": min(stats["min_gap_m"] for stats in followers.values()),
        "safety_interventions": float(summary["safety_interventions"]),
    }
    if estimate_errors:
        metrics["gap_estimate_rms"] = math.sqrt(
            sum(e * e for e in estimate_errors) / len(estimate_errors)
        )
    return metrics


def _report_study(
    name: str, question: str, runner: ExperimentRunner, conditions: Sequence[Condition]
) -> Dict[str, object]:
    print(f"\n{BOLD}{name}{RESET}  {DIM}{question}{RESET}\n")

    metrics = [m for m in runner.metrics()]
    names = [c.name for c in conditions]

    header = f"  {'metric':<22s}" + "".join(f"{n:>24s}" for n in names)
    print(f"{DIM}{header}{RESET}")
    print(f"{DIM}  {'-' * (22 + 24 * len(names))}{RESET}")

    summaries: Dict[str, Dict[str, object]] = {}
    for metric in metrics:
        cells = []
        for condition in names:
            series = runner.metric_series(condition, metric)
            if not series:
                cells.append(f"{'-':>24s}")
                continue
            # Peaks are extreme-value statistics: bootstrap, not t.
            bootstrap = metric.startswith("peak") or metric == "min_gap"
            summary = summarise(metric, series, bootstrap=bootstrap)
            summaries.setdefault(metric, {})[condition] = summary.to_dict()
            cells.append(f"{summary.mean:>15.4f} +/-{summary.half_width:<6.3f}")
        print(f"  {metric:<22s}" + "".join(cells))

    # Paired comparisons: control arm first, against each alternative.
    comparisons: List[Dict[str, object]] = []
    control = names[0]
    print(f"\n{DIM}  paired against '{control}' (same seeds in both arms){RESET}\n")
    for other in names[1:]:
        for metric in metrics:
            a = runner.metric_series(control, metric)
            b = runner.metric_series(other, metric)
            if len(a) < 2 or len(a) != len(b):
                continue
            result = paired_comparison(metric, a, b)
            comparisons.append({"vs": other, **result.to_dict()})
            if metric in _DESCRIPTIVE:
                verdict = (
                    f"{DIM}{other} {result.mean_b:.3f} vs {result.mean_a:.3f} "
                    f"(descriptive; direction depends on the study){RESET}"
                )
            elif not result.significant:
                verdict = f"{DIM}no detectable difference{RESET}"
            else:
                lower_better = metric in _LOWER_IS_BETTER
                improved = (result.mean_difference > 0) == lower_better
                colour = GREEN if improved else YELLOW
                direction = "better" if improved else "worse"
                verdict = (
                    f"{colour}{other} {direction} by "
                    f"{abs(result.mean_difference):.4f}{RESET} "
                    f"{DIM}({result.effect} effect){RESET}"
                )
            print(f"    {metric:<22s} {other:<16s} {verdict}")

    return {"question": question, "summaries": summaries, "comparisons": comparisons}


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Phase 6 ablation study")
    parser.add_argument(
        "--config",
        default=str(_ROOT / "configs" / "scenarios" / "phase6_ablation_base.yaml"),
    )
    parser.add_argument("--study", action="append", default=[],
                        choices=sorted(STUDIES), help="default: all")
    # Default comes from the configuration rather than a literal, so
    # experiment.repetitions actually drives the experiment it describes.
    # Parsed in two passes because the default depends on the config file.
    parser.add_argument("--repetitions", type=int, default=None)
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--out", default="")
    parser.add_argument("--set", dest="overrides", action="append", default=[])
    args = parser.parse_args(argv)

    overrides = list(args.overrides) + ["logging.console_level=CRITICAL"]
    try:
        base = ConfigManager.load(args.config, set_args=overrides)
    except PlatoonError as exc:
        print(f"{RED}configuration error:{RESET} {exc}")
        return 2

    repetitions = (
        args.repetitions if args.repetitions is not None
        else base.config.experiment.repetitions
    )
    if repetitions < 1:
        print(f"{RED}repetitions must be at least 1{RESET}")
        return 2

    selected = args.study or sorted(STUDIES)

    print(f"\n{BOLD}Phase 6 -- ablation study{RESET}")
    print(f"{DIM}{'=' * 78}{RESET}\n")
    print(f"base       : {base.config.experiment.name} ({base.hash})")
    print(f"repetitions: {repetitions} per condition "
          f"({'--repetitions' if args.repetitions is not None else 'experiment.repetitions'}), "
          f"seeds shared across arms")
    print(f"studies    : {', '.join(selected)}")
    if args.offline:
        print(f"{YELLOW}offline vehicle model -- re-measure against real CARLA "
              f"before reporting{RESET}")

    results: Dict[str, object] = {}
    context = _offline_context() if args.offline else nullcontext()

    with context:
        for study in selected:
            question, conditions = STUDIES[study]
            runner = ExperimentRunner(base, _execute, repetitions=repetitions)

            def progress(name: str, done: int, total: int) -> None:
                print(f"\r{DIM}  running {study}: {name} "
                      f"({done}/{total}){RESET}          ", end="", flush=True)

            runner.run(conditions, progress=progress)
            print("\r" + " " * 70 + "\r", end="")

            if runner.failures:
                print(f"{RED}  {len(runner.failures)} run(s) failed "
                      f"({runner.failure_rate():.0%}){RESET}")
                for failure in runner.failures[:3]:
                    first = failure.error.splitlines()[0]
                    print(f"{DIM}    {failure.condition} rep {failure.repetition}: "
                          f"{first}{RESET}")

            results[study] = _report_study(study, question, runner, conditions)
            results[study]["failure_rate"] = runner.failure_rate()

    print(f"\n{DIM}{'=' * 78}{RESET}")
    print(f"{BOLD}All comparisons are paired and reported as mean +/- 95% CI.{RESET}")
    print(f"{DIM}Peaks use a percentile bootstrap, which under-covers at small n "
          f"(87.8% measured\nat n=8); raise --repetitions before drawing a fine "
          f"conclusion from a peak.{RESET}\n")

    if args.out:
        Path(args.out).write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(f"{DIM}written: {args.out}{RESET}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
