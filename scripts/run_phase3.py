#!/usr/bin/env python3
"""Phase 3: radar + V2V fusion, and the response to link degradation.

Answers three questions the previous phases could not:

**Does fusion improve the estimate?** The predecessor's speed now comes from
its own measurement rather than from ego speed plus a noisy relative rate, and
its acceleration becomes available at all. Both are scored against ground truth.

**Is the time alignment correct?** A V2V message describes ``t_send`` but is
consumed at ``now``. The script reports the extrapolation interval actually
applied and the residual acceleration error, so the correction is auditable
rather than asserted.

**Does the platoon fail safely?** With a link outage injected mid-run, the
follower must widen to the degraded headway, keep a positive gap, and close
back up on recovery — without the transition itself violating a comfort limit.

Usage:
    python scripts/run_phase3.py --offline
    python scripts/run_phase3.py --offline --config configs/scenarios/phase3_v2v_loss.yaml
    python scripts/run_phase3.py --offline --set v2v.dropout_probability=0.3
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

from platoon.agents.platoon import PlatoonPipeline                   # noqa: E402
from platoon.comms.channel import V2VChannelModel                    # noqa: E402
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
    parser = argparse.ArgumentParser(description="Phase 3 fusion run")
    parser.add_argument(
        "--config",
        default=str(_ROOT / "configs" / "scenarios" / "phase3_steady_cruise.yaml"),
    )
    parser.add_argument("--set", dest="overrides", action="append", default=[])
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument(
        "--outage", type=float, nargs=2, metavar=("START", "END"), default=None,
        help="inject a total V2V outage between these simulation times",
    )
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

    print(f"\n{BOLD}Phase 3 -- radar + V2V fusion{RESET}")
    print(f"{DIM}{'=' * 78}{RESET}\n")
    print(f"experiment  : {config.experiment.name}  ({manager.hash})")
    print(f"estimator   : {config.estimation.estimator}")
    print(f"link        : {config.v2v.send_rate_hz} Hz, "
          f"{config.v2v.latency_mean_s * 1000:.0f}+-{config.v2v.latency_jitter_s * 1000:.0f} ms, "
          f"loss={config.v2v.dropout_probability:.0%} burst={config.v2v.burst_loss_length}")
    print(f"topology    : {config.v2v.topology}")
    print(f"headway     : {config.spacing.time_headway_s} s nominal, "
          f"{config.spacing.degraded_time_headway_s} s degraded")
    print(f"feedforward : kff={config.control.longitudinal.kff}")
    if args.outage:
        print(f"{YELLOW}outage      : total link loss {args.outage[0]:.0f}-{args.outage[1]:.0f} s{RESET}")
    print()

    accel_errors: Dict[int, List[float]] = {}
    speed_errors: Dict[int, List[float]] = {}
    gap_errors: Dict[int, List[float]] = {}
    extrapolations: Dict[int, List[float]] = {}
    used: Dict[int, List[bool]] = {}
    degraded_gaps: List[float] = []
    min_gap_in_outage = math.inf
    max_jerk_in_transition = 0.0
    transitions = 0

    context = _offline_context() if args.offline else nullcontext()
    with context:
        try:
            with SimulationManager(manager) as sim:
                channel = V2VChannelModel(
                    config.v2v, rng=sim.seeds.rng("v2v_channel")
                )
                suites = {
                    v.id: attach_sensors(sim.world, sim._registry, v, config.sensors,
                                    noise_seed=sim.seeds.seed_for('radar_noise'))
                    for v in sim.vehicles[1:]
                }
                sim.tick()

                pipeline = PlatoonPipeline(
                    sim.vehicles, config, carla_map=sim.world.get_map(),
                    profile_start_time=sim.clock.sim_time,
            traffic_manager=sim.traffic_manager,
                    sensor_suites=suites, channel=channel,
                )
                settle = pipeline.kpi_start_time
                if args.outage:
                    channel.add_outage(*args.outage)
                outage_logged = False

                while sim.should_continue():
                    snapshot = sim.tick()
                    now = snapshot.sim_time

                    if args.outage and not outage_logged and channel.in_outage(now):
                        sim.events.log("v2v_outage_start", now, snapshot.tick,
                                       end=args.outage[1])
                        outage_logged = True

                    records = pipeline.tick(snapshot)
                    for record in records:
                        sim.data_logger.write(record)
                        if record.platoon_index == 0 or now < settle:
                            continue
                        index = record.platoon_index
                        used.setdefault(index, []).append(bool(record.v2v_used))
                        if record.v2v_extrapolation_s is not None:
                            extrapolations.setdefault(index, []).append(
                                record.v2v_extrapolation_s
                            )
                        if record.gap_estimate_error is not None:
                            gap_errors.setdefault(index, []).append(
                                record.gap_estimate_error
                            )
                        if (
                            record.predecessor_accel is not None
                            and record.v2v_used
                        ):
                            # Scored against the predecessor's true acceleration,
                            # recorded on its own telemetry row this same tick.
                            truth = next(
                                (r.accel for r in records
                                 if r.platoon_index == index - 1), None
                            )
                            if truth is not None:
                                accel_errors.setdefault(index, []).append(
                                    record.predecessor_accel - truth
                                )
                                speed_truth = next(
                                    (r.speed for r in records
                                     if r.platoon_index == index - 1), None
                                )
                                if speed_truth is not None and record.predecessor_speed:
                                    speed_errors.setdefault(index, []).append(
                                        record.predecessor_speed - speed_truth
                                    )
                        if record.degraded:
                            degraded_gaps.append(record.gap or 0.0)
                            if record.gap is not None:
                                min_gap_in_outage = min(min_gap_in_outage, record.gap)
                            if record.jerk_comfort is not None:
                                max_jerk_in_transition = max(
                                    max_jerk_in_transition, abs(record.jerk_comfort)
                                )

                summary = pipeline.summary.to_dict()
                transitions = sum(
                    getattr(f.planner, "transitions", 0) for f in pipeline.followers
                )
                sim.run.update_metadata(
                    phase="phase3", kpi=summary,
                    estimator=config.estimation.estimator,
                    v2v=channel.report(),
                    degraded_transitions=transitions,
                )
                run_dir = sim.run.run_dir
                channel_report = channel.report()
        except PlatoonError as exc:
            print(f"\n{RED}run failed:{RESET} {type(exc).__name__}: {exc}")
            return 1

    # -- link ---------------------------------------------------------------- #
    print(f"{DIM}{'-' * 78}{RESET}")
    print(f"{BOLD}communication link{RESET}\n")
    print(f"{DIM}  {'receiver':>10s} {'sent':>7s} {'delivered':>10s} {'dropped':>8s} "
          f"{'loss':>7s} {'mean lat':>9s} {'max lat':>8s} {'reorder':>8s}{RESET}")
    for receiver, stats in channel_report.items():
        print(f"  {receiver:>10s} {stats['sent']:>7.0f} {stats['delivered']:>10.0f} "
              f"{stats['dropped']:>8.0f} {stats['loss_rate']:>6.1%} "
              f"{stats['mean_latency_s'] * 1000:>8.1f}ms {stats['max_latency_s'] * 1000:>7.1f}ms "
              f"{stats.get('reordered', 0):>8.0f}")

    # -- fusion quality ------------------------------------------------------ #
    print(f"\n{DIM}{'-' * 78}{RESET}")
    print(f"{BOLD}fusion quality{RESET}  {DIM}vs. ground truth{RESET}\n")
    print(f"{DIM}  {'idx':>3s} {'accel RMS':>10s} {'speed RMS':>10s} {'gap RMS':>9s} "
          f"{'v2v used':>9s} {'mean extrap':>12s} {'max extrap':>11s}{RESET}")

    accel_ok = extrapolation_ok = True
    for index in sorted(used):
        accel_rms = _rms(accel_errors.get(index, []))
        speed_rms = _rms(speed_errors.get(index, []))
        gap_rms = _rms(gap_errors.get(index, []))
        usage = 100.0 * sum(used[index]) / len(used[index])
        extraps = extrapolations.get(index, [0.0])
        print(f"  {index:>3d} {accel_rms:>10.4f} {speed_rms:>10.4f} {gap_rms:>9.4f} "
              f"{usage:>8.1f}% {sum(extraps) / len(extraps) * 1000:>11.1f}ms "
              f"{max(extraps) * 1000:>10.1f}ms")
        if not math.isnan(accel_rms):
            accel_ok &= accel_rms < 0.5
        # The extrapolation must never exceed the staleness cap, or a stale
        # message is being propagated as if it were fresh.
        extrapolation_ok &= max(extraps) <= config.v2v.staleness_threshold_s + 1e-9

    # -- control ------------------------------------------------------------- #
    print(f"\n{DIM}{'-' * 78}{RESET}")
    print(f"{BOLD}control performance{RESET}\n")
    print(f"{DIM}  {'idx':>3s} {'mean err':>9s} {'|err| mean':>11s} {'|err| peak':>11s} "
          f"{'min gap':>9s} {'pk dec':>7s} {'jerk cmf':>9s}{RESET}")
    control_ok = comfort_ok = True
    for key in sorted(summary["per_follower"], key=int):
        stats = summary["per_follower"][key]
        print(f"  {key:>3s} {stats['mean_gap_error_m']:>9.3f} "
              f"{stats['mean_abs_gap_error_m']:>11.3f} "
              f"{stats['peak_abs_gap_error_m']:>11.3f} {stats['min_gap_m']:>9.2f} "
              f"{stats['peak_decel_ms2']:>7.2f} {stats['peak_comfort_jerk_ms3']:>9.2f}")
        control_ok &= stats["min_gap_m"] > 0.0
        comfort_ok &= stats["peak_comfort_jerk_ms3"] <= config.control.longitudinal.max_jerk
        comfort_ok &= stats["peak_abs_accel_ms2"] < 2.0

    if degraded_gaps:
        print(f"\n{YELLOW}  degraded mode active for {len(degraded_gaps)} follower-ticks; "
              f"min gap {min_gap_in_outage:.2f} m, peak comfort jerk "
              f"{max_jerk_in_transition:.2f} m/s^3, {transitions} transitions{RESET}")

    # -- criteria ------------------------------------------------------------ #
    print(f"\n{DIM}{'-' * 78}{RESET}")
    print(f"{BOLD}Phase 3 exit criteria{RESET}\n")
    criteria = Criteria()
    criteria.check("predecessor acceleration RMS error < 0.5 m/s^2", accel_ok)
    criteria.check(
        "extrapolation never exceeds the staleness cap", extrapolation_ok,
        f"cap {config.v2v.staleness_threshold_s * 1000:.0f} ms",
    )
    criteria.check("no collisions", control_ok)
    criteria.check("comfort KPIs retained", comfort_ok)
    if args.outage or config.v2v.dropout_probability > 0.1:
        criteria.check(
            "platoon degraded gracefully on link loss",
            transitions > 0 and min_gap_in_outage > 0.0,
            f"{transitions} transitions, min gap "
            f"{min_gap_in_outage if math.isfinite(min_gap_in_outage) else float('nan'):.2f} m",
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
