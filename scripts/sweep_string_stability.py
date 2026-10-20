#!/usr/bin/env python3
"""Phase 4: string stability of CACC, measured as a function of the feedforward.

The project's headline experiment. Phase 1 established that sensor-only PID at
0.6 s headway has an error gain of about 1.05 per vehicle — the platoon is
mildly string *unstable*, so a disturbance grows at every position. Phase 3
supplied the predecessor acceleration the feedforward needs. This script closes
the loop: sweep ``kff`` from 0 to its design value and locate where the gain
crosses 1.

Method
------
The leader is excited sinusoidally. Each follower's spacing error is projected
onto the excitation frequency (single-bin DFT) and the ratio between consecutive
followers gives ``|Gamma|``. A step is *not* used: Phase 1 measured a step
peak-error ratio of 0.886 while the sinusoid gave 1.05 at identical gains, so a
step cannot substitute for a frequency response.

``kff = 0`` reproduces the ACC baseline exactly, because the CACC controller
composes the same PID object rather than reimplementing it — which is what makes
this a controlled comparison rather than a comparison of two codebases.

Usage:
    python scripts/sweep_string_stability.py --offline
    python scripts/sweep_string_stability.py --offline --kff 0.0 0.3 0.55 0.8
    python scripts/sweep_string_stability.py --offline --frequencies 0.05 0.1 0.2
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from contextlib import nullcontext
from pathlib import Path
from typing import Dict, List, Optional, Tuple

_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_ROOT / "src"))

from platoon.agents.platoon import PlatoonPipeline                   # noqa: E402
from platoon.analysis.string_stability import (                      # noqa: E402
    analyse_platoon,
    whole_periods,
)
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


def _run_excitation(
    base: ConfigManager, kff: float, period_s: float, output_root: str
) -> Tuple[Dict[int, List[float]], float, Dict[str, float]]:
    """One sinusoidal run. Returns error traces, dt, and comfort metrics."""
    # Hold the excitation's peak ACCELERATION constant across frequencies.
    #
    # A sinusoid of amplitude A at frequency w demands A*w of peak
    # acceleration, so sweeping frequency at fixed amplitude also sweeps how
    # hard the platoon is being driven -- and above a threshold the followers
    # saturate and the run measures actuator limits rather than string
    # stability. (The config validator rejects that case outright, which is how
    # this was caught: a 0.25 Hz point was refused for demanding 1.75 m/s^2
    # against a 0.90 m/s^2 budget.) Scaling amplitude as 1/w keeps the
    # frequency axis clean.
    reference_period = base.config.leader.sine_period_s
    reference_amplitude = base.config.leader.sine_amplitude_kmh
    amplitude = reference_amplitude * (period_s / reference_period)

    manager = base.derive(
        **{
            "control.longitudinal.kff": kff,
            "leader.sine_period_s": period_s,
            "leader.sine_amplitude_kmh": amplitude,
            "logging.output_root": output_root,
        }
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
            traffic_manager=sim.traffic_manager,
            sensor_suites=suites, channel=channel,
        )
        # Discard the excitation's own start-up transient as well as the spawn
        # transient: the first period is not yet steady-state response.
        analysis_start = pipeline.kpi_start_time + period_s

        while sim.should_continue():
            snapshot = sim.tick()
            for record in pipeline.tick(snapshot):
                sim.data_logger.write(record)
                if record.platoon_index == 0:
                    continue
                if (
                    snapshot.sim_time >= analysis_start
                    and record.gap_error is not None
                ):
                    traces.setdefault(record.platoon_index, []).append(
                        record.gap_error
                    )

        # Comfort metrics come from PlatoonSummary, which already excludes the
        # spawn transient. Collecting them by hand here reintroduced exactly
        # the defect Phase 1 fixed: the reported peak jerk was 10.51 m/s^3 at
        # t=1.25 s -- the spawn -- identical for every kff, and therefore
        # measuring nothing about the controller. Reusing the windowed summary
        # makes that mistake unavailable rather than merely corrected.
        stats = pipeline.summary.to_dict()["per_follower"]

    comfort = {
        "peak_jerk": max(v["peak_comfort_jerk_ms3"] for v in stats.values()),
        "peak_accel": max(v["peak_abs_accel_ms2"] for v in stats.values()),
        "min_gap": min(v["min_gap_m"] for v in stats.values()),
    }
    return traces, config.simulation.fixed_delta_seconds, comfort


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="String-stability sweep")
    parser.add_argument(
        "--config",
        default=str(_ROOT / "configs" / "scenarios" / "phase4_string_stability.yaml"),
    )
    parser.add_argument("--kff", type=float, nargs="+",
                        default=[0.0, 0.2, 0.4, 0.55, 0.7])
    parser.add_argument("--frequencies", type=float, nargs="+", default=[0.0667])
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
    config = base.config

    print(f"\n{BOLD}String stability of CACC{RESET}  "
          f"{DIM}error gain |Gamma| = |E_i| / |E_(i-1)|{RESET}")
    print(f"{DIM}{'=' * 78}{RESET}\n")
    print(f"platoon    : {config.platoon.size} vehicles "
          f"({config.platoon.size - 1} followers)")
    print(f"headway    : {config.spacing.time_headway_s} s")
    print(f"estimator  : {config.estimation.estimator}   "
          f"controller: {config.control.longitudinal.controller}")
    print(f"link       : {config.v2v.send_rate_hz} Hz, "
          f"{config.v2v.latency_mean_s * 1000:.0f} ms latency")
    if args.offline:
        print(f"{YELLOW}offline vehicle model -- re-measure against real CARLA "
              f"before reporting{RESET}")
    print()

    results: List[dict] = []
    tmp_root = str(_ROOT / "runs" / "_sweep")
    context = _offline_context() if args.offline else nullcontext()

    with context:
        for frequency in args.frequencies:
            period = 1.0 / frequency
            amplitude = (
                base.config.leader.sine_amplitude_kmh
                * (period / base.config.leader.sine_period_s)
            )
            print(f"{BOLD}excitation {frequency:.4f} Hz{RESET} "
                  f"{DIM}(period {period:.1f} s, amplitude {amplitude:.2f} km/h "
                  f"-- scaled to hold peak acceleration constant){RESET}\n")
            print(f"{DIM}  {'kff':>5s} | {'amplitudes (m)':>28s} | {'gains':>20s} | "
                  f"{'peak':>6s} {'jerk':>6s} {'verdict':>9s}{RESET}")
            print(f"{DIM}  {'-' * 84}{RESET}")

            for kff in args.kff:
                try:
                    traces, dt, comfort = _run_excitation(
                        base, kff, period, tmp_root
                    )
                except PlatoonError as exc:
                    print(f"  {kff:5.2f} | {RED}failed: {exc}{RESET}")
                    continue

                trimmed = {
                    index: whole_periods(samples, dt, frequency)
                    for index, samples in traces.items()
                }
                result = analyse_platoon(trimmed, dt, frequency)

                amplitudes = "  ".join(
                    f"{result.amplitudes[i]:.3f}" for i in sorted(result.amplitudes)
                )
                gains = "  ".join(
                    f"{result.gains[i]:.3f}" for i in sorted(result.gains)
                )
                stable = result.string_stable
                verdict = (
                    f"{GREEN}STABLE{RESET}" if stable else f"{RED}UNSTABLE{RESET}"
                )
                comfort_flag = "" if comfort["peak_jerk"] <= 1.0 else f" {RED}jerk!{RESET}"
                print(f"  {kff:5.2f} | {amplitudes:>28s} | {gains:>20s} | "
                      f"{result.peak_gain:6.3f} {comfort['peak_jerk']:6.2f} "
                      f"{verdict:>18s}{comfort_flag}")

                entry = result.to_dict()
                entry.update({"kff": kff, **{k: round(v, 4) for k, v in comfort.items()}})
                results.append(entry)
            print()

    # -- verdict -------------------------------------------------------------- #
    print(f"{DIM}{'-' * 78}{RESET}")
    print(f"{BOLD}findings{RESET}\n")

    baseline = next((r for r in results if r["kff"] == 0.0), None)
    if baseline:
        state = "unstable" if not baseline["string_stable"] else "stable"
        print(f"  ACC baseline (kff=0)      peak gain {baseline['peak_gain']:.3f} "
              f"-- string {state}")

    # A gain set is stabilising only if it is stable at EVERY tested frequency.
    # Aggregating across frequencies instead reported kff=0 as "stabilising"
    # because it happens to be stable at 0.25 Hz -- while being unstable at
    # 0.0667 Hz, which is the binding case. String stability is a property of
    # the whole band, not of the most favourable point in it.
    by_kff: Dict[float, List[dict]] = {}
    for entry in results:
        by_kff.setdefault(entry["kff"], []).append(entry)

    print(f"  {DIM}worst case across all {len(args.frequencies)} tested "
          f"frequencies:{RESET}")
    stable_gains: List[float] = []
    for kff in sorted(by_kff):
        entries = by_kff[kff]
        worst_gain = max(e["peak_gain"] for e in entries)
        worst_jerk = max(e["peak_jerk"] for e in entries)
        all_stable = all(e["string_stable"] for e in entries)
        comfortable = worst_jerk <= 1.0
        verdict = (
            f"{GREEN}stable{RESET}" if all_stable and comfortable
            else f"{RED}not stable{RESET}" if not all_stable
            else f"{YELLOW}stable but over the jerk KPI{RESET}"
        )
        print(f"    kff={kff:4.2f}  worst gain {worst_gain:.3f}  "
              f"worst jerk {worst_jerk:.2f}  {verdict}")
        if all_stable and comfortable:
            stable_gains.append(kff)

    stable = [r for r in results if r["kff"] in stable_gains]
    if stable_gains:
        threshold = min(stable_gains)
        best_kff = min(
            stable_gains,
            key=lambda k: max(e["peak_gain"] for e in by_kff[k]),
        )
        best_gain = max(e["peak_gain"] for e in by_kff[best_kff])
        print(f"\n  smallest stabilising kff  {threshold:.2f}")
        print(f"  best worst-case gain      {best_gain:.3f} at kff={best_kff:.2f}")
        print(f"\n  {GREEN}{BOLD}The feedforward converts an unstable platoon into a "
              f"stable one across the whole tested band.{RESET}")
    else:
        print(f"  {RED}no swept gain achieved string stability within the comfort "
              f"limits{RESET}")
        print("  Widen the headway or extend the sweep: at very short headway no "
              "achievable\n  feedforward compensates the remaining loop delay.")

    if args.out:
        Path(args.out).write_text(
            json.dumps({"config": args.config, "results": results}, indent=2),
            encoding="utf-8",
        )
        print(f"\n{DIM}written: {args.out}{RESET}")

    print()
    return 0 if stable else 1


if __name__ == "__main__":
    sys.exit(main())
