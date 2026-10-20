#!/usr/bin/env python3
"""Phase 4: watch the CACC feedforward suppress a disturbance.

Phases 1, 2, 3 and 5 each had a runnable demo; Phase 4 did not, because its
result is a *frequency response* and lived only in `sweep_string_stability.py`,
which runs many configurations and prints a table. That left the project's
headline result as the one phase with nothing to look at.

This script runs the same excitation **twice** on the same seed -- once with the
feedforward off (plain ACC) and once with it on (CACC) -- and reports the error
gain for each. Watching the rear vehicle is the point: without the feedforward
the leader's oscillation grows towards the back of the platoon, and with it the
oscillation shrinks.

For the full frequency sweep across several gains and excitation frequencies,
use `sweep_string_stability.py`. This is the single comparison that makes the
result visible.

Usage:
    python scripts/run_phase4.py
    python scripts/run_phase4.py --offline
    python scripts/run_phase4.py --kff 0.0 0.55
"""

from __future__ import annotations

import argparse
import math
import sys
from contextlib import nullcontext
from pathlib import Path
from typing import Dict, List, Optional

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


def _run(base: ConfigManager, kff: float) -> Dict[int, List[float]]:
    """One excitation run, returning each follower's spacing-error trace."""
    manager = base.derive(**{"control.longitudinal.kff": kff})
    config = manager.config
    traces: Dict[int, List[float]] = {}

    with SimulationManager(manager) as sim:
        channel = V2VChannelModel(config.v2v, rng=sim.seeds.rng("v2v_channel"))
        suites = {
            v.id: attach_sensors(
                sim.world, sim._registry, v, config.sensors,
                noise_seed=sim.seeds.seed_for("radar_noise"),
            )
            for v in sim.vehicles[1:]
        }
        sim.tick()
        pipeline = PlatoonPipeline(
            sim.vehicles, config, sim.world.get_map(),
            profile_start_time=sim.clock.sim_time,
            traffic_manager=sim.traffic_manager,
            sensor_suites=suites, channel=channel,
        )
        # Discard the excitation's own first period as well as the spawn
        # transient: neither is steady-state response.
        start = pipeline.kpi_start_time + config.leader.sine_period_s

        while sim.should_continue():
            snapshot = sim.tick()
            for record in pipeline.tick(snapshot):
                sim.data_logger.write(record)
                if (
                    record.platoon_index > 0
                    and record.gap_error is not None
                    and math.isfinite(record.gap_error)
                    and snapshot.sim_time >= start
                ):
                    traces.setdefault(record.platoon_index, []).append(
                        record.gap_error
                    )
    return traces


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Phase 4 ACC vs CACC")
    parser.add_argument(
        "--config",
        default=str(_ROOT / "configs" / "scenarios" / "phase4_string_stability.yaml"),
    )
    parser.add_argument("--kff", type=float, nargs=2, default=[0.0, 0.55],
                        metavar=("WITHOUT", "WITH"))
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument("--set", dest="overrides", action="append", default=[])
    args = parser.parse_args(argv)

    overrides = list(args.overrides)
    overrides.append("logging.console_level="
                     + ("WARNING" if args.quiet else "INFO"))

    try:
        base = ConfigManager.load(args.config, set_args=overrides)
    except PlatoonError as exc:
        print(f"{RED}configuration error:{RESET} {exc}")
        return 2
    config = base.config

    frequency = 1.0 / config.leader.sine_period_s
    dt = config.simulation.fixed_delta_seconds

    print(f"\n{BOLD}Phase 4 -- CACC and string stability{RESET}")
    print(f"{DIM}{'=' * 74}{RESET}\n")
    print(f"platoon    : {config.platoon.size} vehicles, h={config.spacing.time_headway_s} s")
    print(f"excitation : leader oscillates +/-{config.leader.sine_amplitude_kmh} km/h "
          f"every {config.leader.sine_period_s:.0f} s ({frequency:.4f} Hz)")
    print(f"comparison : kff={args.kff[0]} (ACC) vs kff={args.kff[1]} (CACC), same seed")
    print()
    print(f"{YELLOW}Watch the LAST truck in the platoon. Without the feedforward its")
    print(f"gap should swing MORE than the first truck's; with the feedforward,")
    print(f"less. That is string (in)stability, and it is the point of Phase 4.{RESET}\n")

    results = {}
    context = _offline_context() if args.offline else nullcontext()
    with context:
        for label, kff in (("ACC", args.kff[0]), ("CACC", args.kff[1])):
            print(f"{DIM}running {label} (kff={kff}) ...{RESET}", flush=True)
            try:
                traces = _run(base, kff)
            except PlatoonError as exc:
                print(f"{RED}run failed:{RESET} {type(exc).__name__}: {exc}")
                return 1
            if len(traces) < 2:
                print(f"{RED}only {len(traces)} follower traces: cannot measure "
                      f"propagation{RESET}")
                return 1
            trimmed = {
                index: whole_periods(samples, dt, frequency)
                for index, samples in traces.items()
            }
            results[label] = analyse_platoon(trimmed, dt, frequency)

    print(f"\n{DIM}{'-' * 74}{RESET}")
    print(f"{BOLD}spacing-error amplitude at each platoon position{RESET}\n")
    indices = sorted(results["ACC"].amplitudes)
    header = "  " + "".join(f"{'follower ' + str(i):>14s}" for i in indices)
    print(f"{DIM}{'':10s}{header}{RESET}")
    for label in ("ACC", "CACC"):
        row = "".join(f"{results[label].amplitudes[i]:>13.3f}m" for i in indices)
        print(f"  {label:<8s}{row}")

    print(f"\n{BOLD}error gain between consecutive followers{RESET}\n")
    for label in ("ACC", "CACC"):
        result = results[label]
        gains = "  ".join(f"{result.gains[i]:.3f}" for i in sorted(result.gains))
        verdict = (
            f"{GREEN}STABLE{RESET}" if result.string_stable
            else f"{RED}UNSTABLE{RESET}"
        )
        print(f"  {label:<8s} {gains}   worst {result.peak_gain:.3f}  {verdict}")

    print(f"\n{DIM}{'-' * 74}{RESET}")
    acc, cacc = results["ACC"], results["CACC"]
    improved = cacc.peak_gain < acc.peak_gain
    crossed = acc.peak_gain > 1.0 > cacc.peak_gain

    if crossed:
        print(f"{GREEN}{BOLD}The feedforward converts an unstable platoon into a "
              f"stable one:{RESET}")
        print(f"  error gain {acc.peak_gain:.3f} -> {cacc.peak_gain:.3f}")
    elif improved:
        print(f"{YELLOW}The feedforward reduced the error gain "
              f"({acc.peak_gain:.3f} -> {cacc.peak_gain:.3f}) but the boundary "
              f"was not crossed.{RESET}")
        print(f"{DIM}Both arms may already be stable at this excitation, or the "
              f"gains need\nre-tuning for this vehicle model "
              f"(scripts/tune_gains.py).{RESET}")
    else:
        print(f"{RED}The feedforward did NOT reduce the error gain "
              f"({acc.peak_gain:.3f} -> {cacc.peak_gain:.3f}).{RESET}")
        print(f"{DIM}Check that V2V is delivering: 'fusion quality' in "
              f"run_phase3.py should\nshow v2v used ~100%.{RESET}")

    print(f"\n{DIM}For the full frequency sweep across several gains, use\n"
          f"  python scripts/sweep_string_stability.py{RESET}\n")
    return 0 if improved else 1


if __name__ == "__main__":
    sys.exit(main())
