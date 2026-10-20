#!/usr/bin/env python3
"""Phase 2: closed-loop control driven by measured state.

Replaces ground truth with radar, IMU and GNSS, and measures what that costs.
Two distinct questions are answered separately, because conflating them is how
a perception problem gets misdiagnosed as a control problem:

**How good is the estimate?** Gap RMS error and range-rate RMS error against
ground truth, plus the fraction of ticks on which the predecessor was correctly
associated. Ground truth is read every tick purely to score the estimate; it
never reaches the controller.

**Does the controller still meet its KPIs on the estimate?** The Phase 1 exit
criteria are re-checked. Degradation here is the *cost of perception*, and
quantifying it is the point of the phase.

Usage:
    python scripts/run_phase2.py --offline
    python scripts/run_phase2.py --offline --config configs/scenarios/phase2_leader_step.yaml
    python scripts/run_phase2.py --offline --set estimation.estimator=ground_truth
"""

from __future__ import annotations

import argparse
import math
import sys
from contextlib import nullcontext
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_ROOT / "src"))

from platoon.analysis.kpi import MIN_SAFE_CLEARANCE_M  # noqa: E402
from platoon.agents.platoon import PlatoonPipeline                   # noqa: E402
from platoon.config.manager import ConfigManager                     # noqa: E402
from platoon.core.exceptions import PlatoonError                     # noqa: E402
from platoon.sensors.factory import attach_sensors                   # noqa: E402
from platoon.simulation.simulation_manager import SimulationManager  # noqa: E402

GREEN, RED, YELLOW, BOLD, DIM, RESET = (
    "\033[32m", "\033[31m", "\033[33m", "\033[1m", "\033[2m", "\033[0m"
)


def _offline_context():
    sys.path.insert(0, str(_ROOT / "tests"))
    from fakes import fake_carla

    from platoon.simulation.carla_api import using_carla_module

    return using_carla_module(fake_carla)


class Criteria:
    def __init__(self) -> None:
        self._results: List[Tuple[str, bool, str]] = []

    def check(self, name: str, passed: bool, detail: str = "") -> None:
        self._results.append((name, passed, detail))
        mark = f"{GREEN}PASS{RESET}" if passed else f"{RED}FAIL{RESET}"
        print(f"  [{mark}] {name}" + (f"  {DIM}{detail}{RESET}" if detail else ""))

    @property
    def all_passed(self) -> bool:
        return all(ok for _n, ok, _d in self._results)

    def summary(self) -> str:
        passed = sum(1 for _n, ok, _d in self._results if ok)
        colour = GREEN if passed == len(self._results) else RED
        return f"{colour}{BOLD}{passed}/{len(self._results)} criteria passed{RESET}"


def _rms(values: Sequence[float]) -> float:
    return math.sqrt(sum(v * v for v in values) / len(values)) if values else float("nan")


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Phase 2 sensor-driven run")
    parser.add_argument(
        "--config",
        default=str(_ROOT / "configs" / "scenarios" / "phase2_steady_cruise.yaml"),
    )
    parser.add_argument("--set", dest="overrides", action="append", default=[])
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args(argv)

    overrides = list(args.overrides)
    if args.quiet:
        overrides.append("logging.console_level=WARNING")

    try:
        manager = ConfigManager.load(args.config, set_args=overrides)
    except PlatoonError as exc:
        print(f"{RED}configuration error:{RESET} {exc}")
        return 2
    config = manager.config

    print(f"\n{BOLD}Phase 2 -- control on measured state{RESET}")
    print(f"{DIM}{'=' * 78}{RESET}\n")
    print(f"experiment  : {config.experiment.name}  ({manager.hash})")
    print(f"estimator   : {config.estimation.estimator}")
    print(f"radar       : {config.sensors.radar.range_m} m range, "
          f"{config.sensors.radar.horizontal_fov_deg} deg FOV")
    print(f"platoon     : {config.platoon.size} vehicles, "
          f"h={config.spacing.time_headway_s} s")
    print(f"leader      : {config.leader.profile} @ {config.leader.cruise_speed_kmh} km/h\n")

    gap_errors: Dict[int, List[float]] = {}
    rate_errors: Dict[int, List[float]] = {}
    associated: Dict[int, List[bool]] = {}
    clutter: Dict[int, List[Tuple[int, int, int]]] = {}
    settle = 0.0

    context = _offline_context() if args.offline else nullcontext()
    with context:
        try:
            with SimulationManager(manager) as sim:
                # Sensors are attached through the same registry that owns the
                # vehicles, so teardown destroys them in the correct order.
                suites = {}
                for vehicle in sim.vehicles[1:]:
                    suites[vehicle.id] = attach_sensors(
                        sim.world, sim._registry, vehicle, config.sensors,
                        noise_seed=sim.seeds.seed_for("radar_noise"),
                    )
                # One tick so the freshly attached sensors deliver their first
                # frame before any estimator runs.
                sim.tick()

                pipeline = PlatoonPipeline(
                    sim.vehicles, config, carla_map=sim.world.get_map(),
                    profile_start_time=sim.clock.sim_time,
            traffic_manager=sim.traffic_manager,
                    sensor_suites=suites,
                )
                settle = pipeline.kpi_start_time

                while sim.should_continue():
                    snapshot = sim.tick()
                    for record in pipeline.tick(snapshot):
                        sim.data_logger.write(record)
                        if record.platoon_index == 0 or snapshot.sim_time < settle:
                            continue
                        index = record.platoon_index
                        associated.setdefault(index, []).append(
                            bool(record.target_associated)
                        )
                        if record.gap_estimate_error is not None:
                            gap_errors.setdefault(index, []).append(
                                record.gap_estimate_error
                            )
                        if record.range_rate_estimate_error is not None:
                            rate_errors.setdefault(index, []).append(
                                record.range_rate_estimate_error
                            )
                        if record.radar_detections is not None:
                            clutter.setdefault(index, []).append(
                                (record.radar_detections, record.radar_after_clutter,
                                 record.radar_after_gating)
                            )

                summary = pipeline.summary.to_dict()
                sim.run.update_metadata(
                    phase="phase2",
                    kpi=summary,
                    estimator=config.estimation.estimator,
                    sensors={
                        str(vid): suite.report() for vid, suite in suites.items()
                    },
                )
                run_dir = sim.run.run_dir
        except PlatoonError as exc:
            print(f"\n{RED}run failed:{RESET} {type(exc).__name__}: {exc}")
            return 1

    # -- estimator quality --------------------------------------------------- #
    print(f"{DIM}{'-' * 78}{RESET}")
    print(f"{BOLD}estimator quality{RESET}  {DIM}vs. ground truth, after "
          f"{settle:.0f} s settling{RESET}\n")
    print(f"{DIM}  {'idx':>3s} {'gap RMS':>9s} {'gap bias':>9s} {'gap max':>9s} "
          f"{'rate RMS':>9s} {'assoc %':>8s} {'returns':>8s} {'->clutter':>10s} "
          f"{'->gate':>7s}{RESET}")

    estimate_ok = association_ok = True
    for index in sorted(gap_errors):
        errors = gap_errors[index]
        rms = _rms(errors)
        bias = sum(errors) / len(errors)
        worst = max(abs(e) for e in errors)
        rate_rms = _rms(rate_errors.get(index, []))
        rate = 100.0 * sum(associated[index]) / len(associated[index])
        scans = clutter.get(index, [(0, 0, 0)])
        mean_total = sum(s[0] for s in scans) / len(scans)
        mean_clutter = sum(s[1] for s in scans) / len(scans)
        mean_gate = sum(s[2] for s in scans) / len(scans)
        print(f"  {index:>3d} {rms:>9.4f} {bias:>9.4f} {worst:>9.4f} "
              f"{rate_rms:>9.4f} {rate:>7.1f}% {mean_total:>8.1f} "
              f"{mean_clutter:>10.1f} {mean_gate:>7.1f}")
        estimate_ok &= rms < 0.30
        association_ok &= rate > 99.0

    # -- control performance -------------------------------------------------- #
    print(f"\n{DIM}{'-' * 78}{RESET}")
    print(f"{BOLD}control performance{RESET}  {DIM}driven by the estimate{RESET}\n")
    print(f"{DIM}  {'idx':>3s} {'mean err':>9s} {'|err| mean':>11s} {'|err| peak':>11s} "
          f"{'min gap':>9s} {'pk acc':>7s} {'pk dec':>7s} {'jerk raw':>9s} "
          f"{'jerk cmf':>9s}{RESET}")

    limits = config.control.longitudinal
    control_ok = comfort_ok = True
    raw_jerk_peak = 0.0
    for key in sorted(summary["per_follower"], key=int):
        stats = summary["per_follower"][key]
        print(f"  {key:>3s} {stats['mean_gap_error_m']:>9.3f} "
              f"{stats['mean_abs_gap_error_m']:>11.3f} "
              f"{stats['peak_abs_gap_error_m']:>11.3f} {stats['min_gap_m']:>9.2f} "
              f"{stats['peak_accel_ms2']:>7.2f} {stats['peak_decel_ms2']:>7.2f} "
              f"{stats['peak_abs_jerk_ms3']:>9.2f} "
              f"{stats['peak_comfort_jerk_ms3']:>9.2f}")
        control_ok &= stats["mean_abs_gap_error_m"] < 0.5
        control_ok &= stats["min_gap_m"] > 0.0
        comfort_ok &= stats["peak_abs_accel_ms2"] < 2.0
        # The comfort KPI is evaluated on the band-limited signal; the raw
        # value is reported alongside it and discussed in docs/development/PHASE2.md.
        comfort_ok &= stats["peak_comfort_jerk_ms3"] <= limits.max_jerk
        raw_jerk_peak = max(raw_jerk_peak, stats["peak_abs_jerk_ms3"])

    print(f"\n{DIM}{'-' * 78}{RESET}")
    print(f"{BOLD}Phase 2 exit criteria{RESET}\n")
    criteria = Criteria()
    criteria.check("gap estimate RMS error < 0.30 m", estimate_ok)
    criteria.check("predecessor associated > 99% of ticks", association_ok)
    criteria.check("steady-state |gap error| < 0.5 m on the estimate", control_ok)
    criteria.check(
        f"comfort KPIs retained (|a| < 2, band-limited jerk <= {limits.max_jerk})",
        comfort_ok,
        f"raw one-tick jerk peaks at {raw_jerk_peak:.2f} m/s^3 -- see docs/development/PHASE2.md",
    )
    criteria.check(
        "no collision and clearance maintained",
        all(s["min_gap_m"] > MIN_SAFE_CLEARANCE_M
            for s in summary["per_follower"].values())
    )
    criteria.check(
        "no safety-governor intervention",
        summary["safety_interventions"] == 0,
        f"{summary['safety_interventions']} interventions",
    )

    print(f"\n{DIM}{'=' * 78}{RESET}")
    print(criteria.summary())
    print(f"artefacts: {run_dir}\n")
    return 0 if criteria.all_passed else 1


if __name__ == "__main__":
    sys.exit(main())
