#!/usr/bin/env python3
"""Longitudinal gain sweep with explicit constraint screening.

Tuning by eye on a single trace hides the trade-off that matters: raising the
gains always reduces peak spacing error, and always raises jerk. A sweep that
reports both, plus the disturbance attenuation between platoon positions,
makes the operating point a defensible choice rather than a preference.

Reported per gain set:

  peak |gap error|   tracking performance under the disturbance
  peak |jerk|        comfort KPI (project limit 1.0 m/s^3)
  peak deceleration  actuator demand
  attenuation        peak error of the last follower / the first. Below 1
                     means the disturbance decays along the string. This is a
                     coarse single-disturbance proxy; the authoritative
                     string-stability measurement is the sinusoidal frequency
                     response in Phase 6.
  oscillation        mean crossings per 100 samples; high means hunting

Gain sets violating a KPI are marked and excluded from the recommendation.

IMPORTANT: run this against the CARLA build you will report results on. Gains
fitted to one vehicle model do not transfer to another, and the offline model
used by ``--offline`` is a stand-in, not CARLA.

Usage:
    python scripts/tune_gains.py --offline
    python scripts/tune_gains.py --config configs/scenarios/phase1_leader_step.yaml
    python scripts/tune_gains.py --kp 0.3 0.45 0.6 --kd 0.6 1.0 1.4
"""

from __future__ import annotations

import argparse
import json
import sys
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence

_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_ROOT / "src"))

from platoon.agents.platoon import PlatoonPipeline                   # noqa: E402
from platoon.config.manager import ConfigManager                     # noqa: E402
from platoon.core.exceptions import PlatoonError                     # noqa: E402
from platoon.simulation.simulation_manager import SimulationManager  # noqa: E402

GREEN, RED, YELLOW, BOLD, DIM, RESET = (
    "\033[32m", "\033[31m", "\033[33m", "\033[1m", "\033[2m", "\033[0m"
)


@dataclass(frozen=True)
class SweepResult:
    kp: float
    ki: float
    kd: float
    peak_error: float
    peak_jerk: float
    peak_decel: float
    attenuation: float
    oscillation: float
    steady_error: float

    def violations(self, max_jerk: float, max_decel: float) -> List[str]:
        bad = []
        if self.peak_jerk > max_jerk:
            bad.append("jerk")
        if self.peak_decel > max_decel:
            bad.append("decel")
        if self.oscillation > 12.0:
            bad.append("oscillation")
        if self.steady_error > 0.5:
            bad.append("steady-state")
        return bad


def _offline_context():
    sys.path.insert(0, str(_ROOT / "tests"))
    from fakes import fake_carla

    from platoon.simulation.carla_api import using_carla_module

    return using_carla_module(fake_carla)


def _oscillation(series: Sequence[float]) -> float:
    if len(series) < 10:
        return 0.0
    mean = sum(series) / len(series)
    centred = [v - mean for v in series]
    crossings = sum(
        1 for a, b in zip(centred, centred[1:]) if a != 0.0 and (a > 0.0) != (b > 0.0)
    )
    return 100.0 * crossings / len(centred)


def _run(base: ConfigManager, kp: float, ki: float, kd: float) -> SweepResult:
    manager = base.derive(
        **{
            "control.longitudinal.kp": kp,
            "control.longitudinal.ki": ki,
            "control.longitudinal.kd": kd,
        }
    )
    traces: Dict[int, List[float]] = {}
    with SimulationManager(manager) as sim:
        pipeline = PlatoonPipeline(
            sim.vehicles, manager.config, sim.world.get_map(),
            profile_start_time=sim.clock.sim_time,
        )
        while sim.should_continue():
            snapshot = sim.tick()
            for record in pipeline.tick(snapshot):
                if (
                    record.platoon_index > 0
                    and record.gap_error is not None
                    and snapshot.sim_time >= pipeline.kpi_start_time
                ):
                    traces.setdefault(record.platoon_index, []).append(record.gap_error)
        stats = pipeline.summary.to_dict()["per_follower"]

    keys = sorted(stats, key=int)
    first, last = stats[keys[0]], stats[keys[-1]]
    tail = traces[max(traces)]
    return SweepResult(
        kp=kp, ki=ki, kd=kd,
        peak_error=max(v["peak_abs_gap_error_m"] for v in stats.values()),
        peak_jerk=max(v["peak_abs_jerk_ms3"] for v in stats.values()),
        peak_decel=max(v["peak_decel_ms2"] for v in stats.values()),
        attenuation=(
            last["peak_abs_gap_error_m"] / first["peak_abs_gap_error_m"]
            if first["peak_abs_gap_error_m"] > 1e-9 else float("nan")
        ),
        oscillation=_oscillation(tail),
        steady_error=max(v["mean_abs_gap_error_m"] for v in stats.values()),
    )


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Longitudinal gain sweep")
    parser.add_argument(
        "--config", default=str(_ROOT / "configs" / "scenarios" / "phase1_leader_step.yaml")
    )
    parser.add_argument("--kp", type=float, nargs="+", default=[0.30, 0.45, 0.60, 0.80])
    parser.add_argument("--ki", type=float, nargs="+", default=[0.02])
    parser.add_argument("--kd", type=float, nargs="+", default=[0.60, 1.00, 1.40])
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--out", default="", help="write results as JSON")
    parser.add_argument("--set", dest="overrides", action="append", default=[])
    args = parser.parse_args(argv)

    overrides = list(args.overrides) + [
        "logging.console_level=CRITICAL",
        "logging.write_csv=false",
        "logging.write_parquet=false",
    ]
    # Telemetry is not needed for a sweep, but DataLogger requires an output,
    # so CSV stays on and the run directories are simply discarded.
    overrides = [o for o in overrides if not o.startswith("logging.write_csv")]

    try:
        base = ConfigManager.load(args.config, set_args=overrides)
    except PlatoonError as exc:
        print(f"{RED}configuration error:{RESET} {exc}")
        return 2

    limits = base.config.control.longitudinal
    print(f"\n{BOLD}Longitudinal gain sweep{RESET}  {DIM}{Path(args.config).name}{RESET}")
    if args.offline:
        print(f"{YELLOW}offline vehicle model -- gains must be re-tuned against "
              f"real CARLA before results are reported{RESET}")
    print(f"{DIM}{'=' * 78}{RESET}\n")
    print(f"{DIM}  {'kp':>5s} {'ki':>5s} {'kd':>5s} | {'pk err':>7s} {'pk jerk':>8s} "
          f"{'pk dec':>7s} {'atten':>6s} {'osc':>6s} {'ss err':>7s}{RESET}")
    print(f"{DIM}  {'-' * 74}{RESET}")

    context = _offline_context() if args.offline else nullcontext()
    results: List[SweepResult] = []

    with context:
        for kp in args.kp:
            for ki in args.ki:
                for kd in args.kd:
                    try:
                        result = _run(base, kp, ki, kd)
                    except PlatoonError as exc:
                        print(f"  {kp:5.2f} {ki:5.2f} {kd:5.2f} | {RED}failed: {exc}{RESET}")
                        continue
                    results.append(result)
                    bad = result.violations(limits.max_jerk, limits.max_decel)
                    mark = f"  {RED}{'/'.join(bad)}{RESET}" if bad else ""
                    print(
                        f"  {kp:5.2f} {ki:5.2f} {kd:5.2f} | {result.peak_error:7.3f} "
                        f"{result.peak_jerk:8.2f} {result.peak_decel:7.2f} "
                        f"{result.attenuation:6.3f} {result.oscillation:6.1f} "
                        f"{result.steady_error:7.3f}{mark}"
                    )

    feasible = [
        r for r in results if not r.violations(limits.max_jerk, limits.max_decel)
    ]
    print(f"\n{DIM}{'=' * 78}{RESET}")
    if not feasible:
        print(f"{RED}no gain set satisfied every constraint{RESET}")
        print("Widen the sweep, or relax the headway: at very short headway no "
              "sensor-only controller can meet both the tracking and comfort "
              "limits -- which is precisely the case for the CACC feedforward.\n")
        return 1

    # Among feasible sets prefer the smallest peak error, breaking ties towards
    # lower gains: lower gains are more robust to the measurement noise that
    # arrives with real sensing in Phase 2.
    best = min(feasible, key=lambda r: (round(r.peak_error, 2), r.kp + r.kd))
    print(f"{GREEN}{BOLD}recommended{RESET}  kp={best.kp} ki={best.ki} kd={best.kd}")
    print(f"  peak |gap error| {best.peak_error:.3f} m, peak |jerk| "
          f"{best.peak_jerk:.2f} m/s^3, attenuation {best.attenuation:.3f}")
    print(f"{DIM}  apply with: --set control.longitudinal.kp={best.kp} "
          f"--set control.longitudinal.kd={best.kd}{RESET}")
    if best.attenuation >= 1.0:
        print(f"{YELLOW}  note: attenuation >= 1 -- the disturbance grows along the "
              f"string. Expected for sensor-only control at short headway; this is "
              f"the baseline the CACC feedforward is measured against.{RESET}")
    print()

    if args.out:
        payload = {
            "config": args.config,
            "offline": args.offline,
            "limits": {"max_jerk": limits.max_jerk, "max_decel": limits.max_decel},
            "results": [r.__dict__ for r in results],
            "recommended": best.__dict__,
        }
        Path(args.out).write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"written: {args.out}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
