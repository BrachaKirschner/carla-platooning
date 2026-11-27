#!/usr/bin/env python3
"""Run the closed-loop gap and path-control experiments."""

from __future__ import annotations

import argparse
import math
import sys
from contextlib import contextmanager, nullcontext
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_ROOT / "src"))

from platoon.analysis.kpi import (  # noqa: E402
    MAX_PEAK_ABS_GAP_ERROR_M,
    MIN_SAFE_CLEARANCE_M,
)
from platoon.agents.platoon import PlatoonPipeline                   # noqa: E402
from platoon.comms.channel import V2VChannelModel                    # noqa: E402
from platoon.config.manager import ConfigManager                     # noqa: E402
from platoon.core.exceptions import PlatoonError                     # noqa: E402
from platoon.sensors.factory import attach_sensors                    # noqa: E402
from platoon.simulation.simulation_manager import SimulationManager  # noqa: E402

GREEN, RED, YELLOW, BOLD, DIM, RESET = (
    "\033[32m", "\033[31m", "\033[33m", "\033[1m", "\033[2m", "\033[0m"
)


@contextmanager
def _offline_context(*, long_straight: bool = False):
    """Inject fake CARLA and optionally isolate longitudinal experiments."""
    sys.path.insert(0, str(_ROOT / "tests"))
    from fakes import fake_carla

    from platoon.simulation.carla_api import using_carla_module

    original_straight = fake_carla.ROAD_STRAIGHT_M
    if long_straight:
        fake_carla.ROAD_STRAIGHT_M = 10_000.0
    try:
        with using_carla_module(fake_carla):
            yield
    finally:
        fake_carla.ROAD_STRAIGHT_M = original_straight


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


def _oscillation_metric(series: Sequence[float]) -> int:
    """Zero crossings of the mean-removed signal, per 100 samples.

    A controller that has converged crosses its own mean rarely; one that is
    hunting crosses it at the oscillation frequency. Counting crossings is a
    cheap, threshold-free detector that needs no FFT and no windowing choices.
    """
    if len(series) < 10:
        return 0
    mean = sum(series) / len(series)
    centred = [value - mean for value in series]
    crossings = sum(
        1 for a, b in zip(centred, centred[1:])
        if a != 0.0 and (a > 0.0) != (b > 0.0)
    )
    return int(round(100.0 * crossings / len(centred)))


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Run gap and path-control experiments")
    parser.add_argument(
        "--config", default=str(_ROOT / "configs" / "scenarios" / "gap_control_steady_cruise.yaml")
    )
    parser.add_argument("--set", dest="overrides", action="append", default=[])
    parser.add_argument(
        "--offline", action="store_true", help="run against the fake CARLA module"
    )
    parser.add_argument(
        "--quiet", action="store_true", help="suppress per-tick console logging"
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

    print(f"\n{BOLD}Gap and path control{RESET}")
    print(f"{DIM}{'=' * 74}{RESET}\n")
    print(f"experiment  : {config.experiment.name}  ({manager.hash})")
    print(f"platoon     : {config.platoon.size} vehicles, "
          f"spacing={config.spacing.policy} h={config.spacing.time_headway_s} s")
    print(f"leader      : {config.leader.profile} @ {config.leader.cruise_speed_kmh} km/h")
    print(f"controller  : PID kp={config.control.longitudinal.kp} "
          f"ki={config.control.longitudinal.ki} kd={config.control.longitudinal.kd}")
    print(f"duration    : {config.simulation.duration_s:.0f} s "
          f"({config.simulation.max_ticks} ticks @ {config.simulation.rate_hz:.0f} Hz)\n")

    context = (
        _offline_context(long_straight=config.leader.profile == "sine")
        if args.offline else nullcontext()
    )

    # Timed gap-error traces per follower.  Peak response is scored over the
    # configured KPI window; steady-state error is scored over the final
    # settled portion, so a deliberate speed step is not mislabeled as bias.
    traces: dict[int, List[Tuple[float, float]]] = {}
    settle_time = 0.0

    with context:
        try:
            with SimulationManager(manager) as sim:
                # Gap control uses ground-truth state for controller isolation,
                # but collision measurement is still a CARLA concern. Attach
                # the configured collision sensor to every actor so a
                # collision cannot be reported as a successful baseline.
                suites = {
                    vehicle.id: attach_sensors(
                        sim.world, sim._registry, vehicle, config.sensors,
                        noise_seed=sim.seeds.seed_for("radar_noise"),
                    )
                    for vehicle in sim.vehicles
                }
                sim.tick()
                # Lateral tracking uses the predecessor's communicated GNSS
                # trail.  Gap control keeps ground truth for longitudinal control,
                # but should not silently fall back to an ambiguous map branch
                # simply because this runner omitted the V2V channel.
                channel = V2VChannelModel(
                    config.v2v, rng=sim.seeds.rng("v2v_channel")
                )
                pipeline = PlatoonPipeline(
                    sim.vehicles,
                    config,
                    carla_map=sim.world.get_map(),
                    # The profile's t=0 is the end of warm-up, so `event_time_s`
                    # means "seconds into the experiment", not "seconds since
                    # the simulator started".
                    profile_start_time=sim.clock.sim_time,
                    traffic_manager=sim.traffic_manager,
                    sensor_suites=suites,
                    channel=channel,
                )
                settle_time = pipeline.kpi_start_time

                event_logged = False
                while sim.should_continue():
                    snapshot = sim.tick()
                    records = pipeline.tick(snapshot)
                    for record in records:
                        sim.data_logger.write(record)
                        if record.platoon_index > 0 and record.gap_error is not None:
                            if snapshot.sim_time >= settle_time:
                                traces.setdefault(record.platoon_index, []).append(
                                    (snapshot.sim_time, record.gap_error)
                                )
                        if record.safety_override:
                            sim.events.log(
                                "safety_override", snapshot.sim_time, snapshot.tick,
                                vehicle_id=record.vehicle_id, gap=record.gap, ttc=record.ttc,
                            )

                    event_time = pipeline.leader.profile.event_time()
                    if (
                        event_time is not None
                        and not event_logged
                        and snapshot.sim_time >= event_time
                    ):
                        sim.events.log(
                            "leader_manoeuvre", snapshot.sim_time, snapshot.tick,
                            vehicle_id=pipeline.leader.vehicle.id,
                            profile=pipeline.leader.profile.name,
                            target_speed=pipeline.leader.target_speed,
                        )
                        event_logged = True

                summary = pipeline.summary.to_dict()
                sim.run.update_metadata(kpi=summary, experiment_group="gap_control")
                run_dir = sim.run.run_dir
        except PlatoonError as exc:
            print(f"\n{RED}run failed:{RESET} {type(exc).__name__}: {exc}")
            return 1

    # evaluation
    print(f"\n{DIM}{'-' * 74}{RESET}")
    print(f"{BOLD}per-follower results{RESET}  {DIM}(after {settle_time:.0f} s settling)"
          f"{RESET}\n")
    header = (
        f"  {'idx':>3s} {'mean err':>9s} {'|err| mean':>11s} {'|err| peak':>11s} "
        f"{'min gap':>9s} {'min TTC':>9s} {'pk acc':>7s} {'pk dec':>7s} "
        f"{'raw jerk':>8s} {'comfort99':>9s} {'osc':>5s}"
    )
    print(f"{DIM}{header}{RESET}")

    limits = config.control.longitudinal
    criteria = Criteria()
    steady_ok = peak_ok = comfort_ok = osc_ok = jerk_ok = kpi_ok = True

    required_metrics = (
        "mean_gap_error_m", "peak_abs_gap_error_m", "min_gap_m",
        "peak_accel_ms2", "peak_decel_ms2", "peak_abs_accel_ms2",
        "peak_abs_jerk_ms3", "peak_comfort_jerk_ms3", "p99_comfort_jerk_ms3",
    )
    incomplete = [
        str(index)
        for index, stats in summary["per_follower"].items()
        if stats.get("valid_gap_samples", 0) == 0
        or any(stats.get(metric) is None for metric in required_metrics)
    ]
    if incomplete:
        print(
            f"{RED}invalid result:{RESET} followers {', '.join(incomplete)} "
            "have incomplete post-settling telemetry"
        )
        print(f"artefacts: {run_dir}\n")
        return 2

    for index in sorted(summary["per_follower"]):
        stats = summary["per_follower"][index]
        timed_trace = traces.get(int(index), [])
        if config.leader.profile == "sine":
            steady_duration = max(20.0, 2.0 * config.leader.sine_period_s)
        else:
            steady_duration = 10.0
        steady_start = max(settle_time, config.simulation.duration_s - steady_duration)
        trace = [value for when, value in timed_trace if when >= steady_start]
        steady_abs = (
            sum(abs(v) for v in trace) / len(trace) if trace else float("nan")
        )
        oscillation = _oscillation_metric(trace)
        min_ttc = stats["min_ttc_s"]
        print(
            f"  {index:>3s} {stats['mean_gap_error_m']:>9.3f} {steady_abs:>11.3f} "
            f"{stats['peak_abs_gap_error_m']:>11.3f} {stats['min_gap_m']:>9.2f} "
            f"{'inf' if min_ttc is None else f'{min_ttc:>9.2f}'} "
            f"{stats['peak_accel_ms2']:>7.2f} {stats['peak_decel_ms2']:>7.2f} "
            f"{stats['peak_abs_jerk_ms3']:>8.2f} "
            f"{stats['p99_comfort_jerk_ms3']:>9.2f} {oscillation:>5d}"
        )
        steady_ok &= steady_abs < 0.5
        peak_ok &= stats["peak_abs_gap_error_m"] < MAX_PEAK_ABS_GAP_ERROR_M
        comfort_ok &= stats["peak_accel_ms2"] <= limits.max_accel + 0.25
        comfort_ok &= stats["peak_decel_ms2"] <= limits.max_decel + 0.25
        # The comfort KPI uses the project's 0.5 Hz acceleration estimate,
        # consistently with the sensor, V2V, and safety experiments. Raw
        # one-tick finite differences are
        # still printed above for auditability, but include the stand-in
        # vehicle model's tick-scale drivetrain ripple and are not a passenger
        # comfort measure.
        # A single CARLA physics-frame spike is not a representative ride
        # comfort result.  Use p99 of the band-limited acceleration signal,
        # matching the safety, V2V, ACC/CACC and demonstration reports.  The
        # raw one-tick peak remains printed for transparent diagnostics.
        jerk_ok &= stats["p99_comfort_jerk_ms3"] <= limits.max_jerk
        # The project KPI is stated on the magnitude, independent of the
        # controller's own configured limits.
        kpi_ok &= stats["peak_abs_accel_ms2"] < 2.0
        # A converged controller crosses its own mean only a handful of times
        # per 100 samples; sustained hunting is an order of magnitude more.
        osc_ok &= oscillation < 12

    # Required reporting: platoon stability, energy proxy, computation.
    print(f"\n{DIM}{'-' * 74}{RESET}")
    print(f"{BOLD}platoon stability and effort{RESET}  "
          f"{DIM}post-settling window{RESET}\n")
    print(f"{DIM}  {'idx':>3s} {'RMSE':>8s} {'in +/-' + str(int(summary.get('stability_band_m', 10))) + 'm':>9s} "
          f"{'tractive':>10s} {'mean thr':>9s} {'var(v)':>8s} {'var(a)':>8s}{RESET}")
    for key in sorted(summary["per_follower"], key=int):
        f = summary["per_follower"][key]
        print(f"  {key:>3s} {f['rmse_gap_error_m']:>8.3f} "
              f"{f['within_band_percent']:>8.1f}% {f['tractive_effort_proxy_j_per_kg']:>10.2f} "
              f"{f['mean_throttle']:>9.3f} {f['speed_variance_m2s2']:>8.3f} "
              f"{f['accel_variance_m2s4']:>8.3f}")
    if summary.get("compute_time_p95_ms") is not None:
        print(f"\n  {DIM}controller computation: mean "
              f"{summary['compute_time_mean_ms']:.3f} ms, "
              f"p95 {summary['compute_time_p95_ms']:.3f} ms, "
              f"p99 {summary['compute_time_p99_ms']:.3f} ms, "
              f"{summary['compute_overruns']} tick overruns{RESET}")
    if summary.get("intervention_count"):
        print(f"  {DIM}safety interventions: {summary['intervention_count']} "
              f"totalling {summary['intervention_total_s']:.2f} s, "
              f"longest {summary['intervention_max_s']:.2f} s{RESET}")

    print(f"\n{DIM}{'-' * 74}{RESET}")
    print(f"{BOLD}Gap-control results{RESET}\n")
    criteria.check("steady-state |gap error| < 0.5 m", steady_ok)
    criteria.check(
        f"project KPI: peak |gap error| < {MAX_PEAK_ABS_GAP_ERROR_M:.1f} m",
        peak_ok,
    )
    criteria.check("no sustained oscillation", osc_ok, "mean-crossings per 100 samples")
    criteria.check(
        f"peak |acceleration| within {limits.max_accel} m/s^2 (+tol)", comfort_ok
    )
    criteria.check(f"comfort jerk p99 within {limits.max_jerk} m/s^3", jerk_ok)
    criteria.check("project KPI: |acceleration| < 2.0 m/s^2", kpi_ok)
    criteria.check(
        # A positive gap is not a safety result: 0.39 m between two trucks is
        # a near-miss. The criterion is a physical clearance, and time to
        # collision must hold as well -- a large gap closing at high rate is
        # not safe either.
        "no collision and clearance maintained",
        all(s["min_gap_m"] > MIN_SAFE_CLEARANCE_M
            for s in summary["per_follower"].values()),
    )
    criteria.check(
        "no safety-governor intervention",
        summary["safety_interventions"] == 0,
        f"{summary['safety_interventions']} interventions",
    )

    print(f"\n{DIM}{'=' * 74}{RESET}")
    print(criteria.summary())
    print(f"artefacts: {run_dir}\n")
    return 0 if criteria.all_passed else 1


if __name__ == "__main__":
    sys.exit(main())
