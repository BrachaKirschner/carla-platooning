#!/usr/bin/env python3
"""Compare disturbance propagation with ACC and CACC."""

from __future__ import annotations

import argparse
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
    harmonic_amplitude,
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

# A strict gain of 1.000 is the analytical boundary.  The live experiment is
# estimated from finite, noisy CARLA traces, and repeated identical campaigns
# move individual pairwise gains by about one percent.  Keep the analysis
# value exact, but require a two-percent margin before calling a live arm
# amplifying.  This prevents a 1 mm amplitude reversal (0.113 -> 0.114 m) from
# flipping the reported physical conclusion between runs.
LIVE_GAIN_TOLERANCE = 0.02


def _live_string_stable(peak_gain: float) -> bool:
    return math.isfinite(peak_gain) and peak_gain <= 1.0


def _live_string_marginal(peak_gain: float) -> bool:
    return (
        math.isfinite(peak_gain)
        and 1.0 < peak_gain <= 1.0 + LIVE_GAIN_TOLERANCE
    )


def _offline_context():
    sys.path.insert(0, str(_ROOT / "tests"))
    from fakes import fake_carla

    from platoon.simulation.carla_api import using_carla_module

    # A 200 s frequency-response window travels more than 4 km.  The default
    # fake road is a short loop whose wrap seam is a non-physical impulse, so
    # use the same long straight as the scientific sweep.
    from contextlib import contextmanager

    @contextmanager
    def context():
        original_straight = fake_carla.ROAD_STRAIGHT_M
        fake_carla.ROAD_STRAIGHT_M = 10_000.0
        try:
            with using_carla_module(fake_carla):
                yield
        finally:
            fake_carla.ROAD_STRAIGHT_M = original_straight

    return context()


def _run(
    base: ConfigManager, kff: float
) -> Tuple[Dict[int, List[float]], Dict[str, float]]:
    """Run one excitation and return physical errors plus validity metrics."""
    manager = base.derive(**{"control.longitudinal.kff": kff})
    config = manager.config
    traces: Dict[int, List[float]] = {}
    leader_actual: List[float] = []
    leader_commanded: List[float] = []
    command_samples = command_saturated = 0
    pedal_samples = pedal_saturated = 0
    comfort_jerks: List[float] = []
    physical_errors: List[float] = []
    physical_gaps: List[float] = []

    with SimulationManager(manager) as sim:
        channel = V2VChannelModel(config.v2v, rng=sim.seeds.rng("v2v_channel"))
        suites = {
            v.id: attach_sensors(
                sim.world, sim._registry, v, config.sensors,
                noise_seed=sim.seeds.seed_for("radar_noise"),
            )
            for v in sim.vehicles
        }
        sim.prime_sensors(suites)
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
                if snapshot.sim_time < start:
                    continue
                if record.platoon_index == 0:
                    if record.speed is not None:
                        leader_actual.append(record.speed)
                        leader_commanded.append(
                            pipeline.leader.profile.target_speed(snapshot.sim_time)
                        )
                    continue
                # String stability is a property of the physical response.
                # The fused estimator signal contains radar noise and must not
                # be used as evaluation truth.
                if (
                    record.gap_truth is not None
                    and math.isfinite(record.gap_truth)
                    and record.target_gap is not None
                ):
                    error = record.gap_truth - record.target_gap
                    traces.setdefault(record.platoon_index, []).append(error)
                    physical_errors.append(abs(error))
                    physical_gaps.append(record.gap_truth)
                if record.jerk_comfort is not None:
                    comfort_jerks.append(abs(record.jerk_comfort))
                if record.desired_accel is not None:
                    command_samples += 1
                    command_saturated += int(
                        record.desired_accel
                        >= config.control.longitudinal.max_accel - 1e-6
                        or record.desired_accel
                        <= -config.control.longitudinal.max_decel + 1e-6
                    )
                if record.throttle is not None and record.brake is not None:
                    pedal_samples += 1
                    pedal_saturated += int(
                        record.throttle >= 0.999 or record.brake >= 0.999
                    )

    frequency = 1.0 / config.leader.sine_period_s
    dt = config.simulation.fixed_delta_seconds
    commanded_amp = harmonic_amplitude(leader_commanded, dt, frequency)[0]
    actual_amp = harmonic_amplitude(leader_actual, dt, frequency)[0]
    metrics = {
        "leader_input_gain": (
            actual_amp / commanded_amp if commanded_amp > 1e-9 else float("nan")
        ),
        "command_saturation_pct": (
            100.0 * command_saturated / command_samples if command_samples else 0.0
        ),
        "pedal_saturation_pct": (
            100.0 * pedal_saturated / pedal_samples if pedal_samples else 0.0
        ),
        # Use the same settled, whole-period window as the frequency response.
        # The old value came from the pipeline's broader KPI window and could
        # label the first-period settling transient as steady-state chatter.
        "comfort_jerk_p99": _percentile(comfort_jerks, 0.99),
        "peak_jerk": max(comfort_jerks, default=0.0),
        "mean_abs_gap_error": (
            sum(physical_errors) / len(physical_errors)
            if physical_errors else float("nan")
        ),
        "min_gap": min(physical_gaps, default=float("nan")),
    }
    return traces, metrics


def _percentile(values: List[float], fraction: float) -> float:
    """Nearest-rank percentile for the matched measurement window."""
    if not values:
        return 0.0
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, math.ceil(fraction * len(ordered)) - 1))
    return ordered[index]


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Compare ACC and CACC")
    parser.add_argument(
        "--config",
        default=str(_ROOT / "configs" / "scenarios" / "acc_cacc_string_stability.yaml"),
    )
    parser.add_argument("--kff", type=float, nargs=2, default=None,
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
    kff_pair = args.kff or [0.0, config.control.longitudinal.kff]

    frequency = 1.0 / config.leader.sine_period_s
    dt = config.simulation.fixed_delta_seconds

    print(f"\n{BOLD}ACC and CACC disturbance comparison{RESET}")
    print(f"{DIM}{'=' * 74}{RESET}\n")
    print(f"platoon    : {config.platoon.size} vehicles, h={config.spacing.time_headway_s} s")
    print(f"excitation : leader oscillates +/-{config.leader.sine_amplitude_kmh} km/h "
          f"every {config.leader.sine_period_s:.0f} s ({frequency:.4f} Hz)")
    print(f"comparison : kff={kff_pair[0]} (ACC) vs kff={kff_pair[1]} (CACC), same seed")
    print()
    print(f"{YELLOW}Watch the LAST truck in the platoon. Without the feedforward its")
    print(f"gap should swing MORE than the first truck's; with the feedforward,")
    print(f"less. This shows whether the platoon is string stable.{RESET}\n")

    results = {}
    validity = {}
    context = _offline_context() if args.offline else nullcontext()
    with context:
        for label, kff in (("ACC", kff_pair[0]), ("CACC", kff_pair[1])):
            print(f"{DIM}running {label} (kff={kff}) ...{RESET}", flush=True)
            try:
                traces, metrics = _run(base, kff)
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
            validity[label] = (
                0.90 <= metrics["leader_input_gain"] <= 1.10
                and metrics["command_saturation_pct"] < 1.0
                and metrics["pedal_saturation_pct"] < 1.0
                and metrics["comfort_jerk_p99"] <= config.control.longitudinal.max_jerk
            )
            print(
                f"{DIM}  input gain {metrics['leader_input_gain']:.3f}; "
                f"command saturation {metrics['command_saturation_pct']:.1f}%; "
                f"pedal saturation {metrics['pedal_saturation_pct']:.1f}%; "
                f"comfort jerk p99 {metrics['comfort_jerk_p99']:.2f} "
                f"(peak {metrics['peak_jerk']:.2f}) m/s^3; "
                f"mean |gap error| {metrics['mean_abs_gap_error']:.3f} m; "
                f"min gap {metrics['min_gap']:.2f} m{RESET}"
            )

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
        if not validity[label]:
            verdict = f"{YELLOW}INVALID{RESET}"
        elif _live_string_marginal(result.peak_gain):
            verdict = f"{YELLOW}MARGINAL{RESET}"
        else:
            verdict = (
                f"{GREEN}STABLE{RESET}" if _live_string_stable(result.peak_gain)
                else f"{RED}UNSTABLE{RESET}"
            )
        print(f"  {label:<8s} {gains}   worst {result.peak_gain:.3f}  {verdict}")

    print(f"\n{DIM}{'-' * 74}{RESET}")
    acc, cacc = results["ACC"], results["CACC"]
    improved = cacc.peak_gain < acc.peak_gain
    crossed = (
        not _live_string_stable(acc.peak_gain)
        and _live_string_stable(cacc.peak_gain)
    )
    marginal_improvement = (
        acc.peak_gain > 1.0 + LIVE_GAIN_TOLERANCE
        and _live_string_marginal(cacc.peak_gain)
    )
    measurements_valid = validity["ACC"] and validity["CACC"]

    if not measurements_valid:
        print(f"{RED}{BOLD}The frequency-response comparison is invalid.{RESET}")
        print(
            "  Leader tracking must stay within 10% and command/pedal "
            "saturation below 1%; comfort-jerk p99 must stay within its limit."
        )
        print(
            f"{DIM}Use scripts/sweep_string_stability.py for the full validity "
            f"diagnostics before reporting a string-stability claim.{RESET}"
        )
    elif crossed:
        print(f"{GREEN}{BOLD}The feedforward converts an unstable platoon into a "
              f"stable one:{RESET}")
        print(f"  error gain {acc.peak_gain:.3f} -> {cacc.peak_gain:.3f}")
        print(
            f"{DIM}  live verdict includes a +/-{100 * LIVE_GAIN_TOLERANCE:.0f}% "
            "finite-record repeatability band around unity; exact gains are "
            f"reported above.{RESET}"
        )
    elif marginal_improvement:
        print(
            f"{YELLOW}{BOLD}The feedforward reduced amplification to the "
            f"finite-record uncertainty band:{RESET}"
        )
        print(f"  error gain {acc.peak_gain:.3f} -> {cacc.peak_gain:.3f}")
        print(
            f"{DIM}  The exact gain remains above 1.000, so this run is "
            f"MARGINAL rather than a demonstrated string-stable crossing.{RESET}"
        )
    elif improved:
        print(f"{YELLOW}The feedforward reduced the error gain "
              f"({acc.peak_gain:.3f} -> {cacc.peak_gain:.3f}) but the boundary "
              f"was not crossed.{RESET}")
        print(f"{DIM}Both arms may already be stable at this excitation, or the "
              f"gains need\nre-tuning for this vehicle model "
              f"(tools/tune_gains.py).{RESET}")
    else:
        print(f"{RED}The feedforward did NOT reduce the error gain "
              f"({acc.peak_gain:.3f} -> {cacc.peak_gain:.3f}).{RESET}")
        print(f"{DIM}Check that V2V is delivering: 'fusion quality' in "
              f"run_v2v_experiments.py should\nshow v2v used ~100%.{RESET}")

    print(f"\n{DIM}For the full frequency sweep across several gains, use\n"
          f"  python scripts/sweep_string_stability.py{RESET}\n")
    # A marginal result is a valid finite-record comparison and remains a
    # successful run, but is deliberately not labelled string stable above.
    return 0 if measurements_valid and (crossed or marginal_improvement) else 1


if __name__ == "__main__":
    sys.exit(main())
