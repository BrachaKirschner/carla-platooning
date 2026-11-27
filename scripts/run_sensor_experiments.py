#!/usr/bin/env python3
"""Run the radar and LiDAR control experiments."""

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


def _sensor_health(
    reports: Dict[str, Dict[str, Dict[str, int]]],
    streaming: Sequence[str],
    attached: Sequence[str],
) -> Tuple[bool, str]:
    """Validate that configured sensors exist and live callbacks are healthy."""
    problems: List[str] = []
    received = 0
    for vehicle_id, report in reports.items():
        for name in attached:
            if name not in report:
                problems.append(f"vehicle {vehicle_id}: missing {name}")
        for name in streaming:
            stats = report.get(name)
            if stats is None:
                continue
            count = int(stats.get("received", 0))
            dropped = int(stats.get("dropped", 0))
            received += count
            if count <= 0:
                problems.append(f"vehicle {vehicle_id}: no {name} callbacks")
            if dropped:
                problems.append(f"vehicle {vehicle_id}: {name} dropped {dropped}")
    if not reports:
        problems.append("no sensor reports")
    detail = "; ".join(problems) if problems else f"{received} streaming callbacks, no drops"
    return not problems, detail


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
    parser = argparse.ArgumentParser(description="Run radar or LiDAR control experiments")
    parser.add_argument(
        "--config",
        default=str(_ROOT / "configs" / "scenarios" / "radar_steady_cruise.yaml"),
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

    print(f"\n{BOLD}Sensor-based control{RESET}")
    print(f"{DIM}{'=' * 78}{RESET}\n")
    print(f"experiment  : {config.experiment.name}  ({manager.hash})")
    source = config.estimation.perception_source
    ranging_sensor = getattr(config.sensors, source)
    print(f"estimator   : {config.estimation.estimator} ({source})")
    if source == "radar":
        print(f"radar       : {ranging_sensor.range_m} m range, "
              f"{ranging_sensor.horizontal_fov_deg} deg FOV")
    else:
        print(f"lidar       : {ranging_sensor.range_m} m range, "
              f"{ranging_sensor.channels} channels, "
              f"{ranging_sensor.points_per_second} points/s")
    print(f"platoon     : {config.platoon.size} vehicles, "
          f"h={config.spacing.time_headway_s} s")
    print(f"leader      : {config.leader.profile} @ {config.leader.cruise_speed_kmh} km/h\n")

    gap_errors: Dict[int, List[float]] = {}
    rate_errors: Dict[int, List[float]] = {}
    associated: Dict[int, List[bool]] = {}
    clutter: Dict[int, List[Tuple[int, int, int]]] = {}
    control_errors: Dict[int, List[Tuple[float, float]]] = {}
    sensor_reports: Dict[str, Dict[str, Dict[str, int]]] = {}
    settle = 0.0

    context = _offline_context() if args.offline else nullcontext()
    with context:
        try:
            with SimulationManager(manager) as sim:
                # Sensors are attached through the same registry that owns the
                # vehicles, so teardown destroys them in the correct order.
                suites = {}
                for vehicle in sim.vehicles:
                    suites[vehicle.id] = attach_sensors(
                        sim.world, sim._registry, vehicle, config.sensors,
                        noise_seed=sim.seeds.seed_for("radar_noise"),
                    )
                sim.prime_sensors(suites)
                # Match the gap-control baseline's lateral input.  The sensor
                # estimator remains radar/LiDAR-only and the PID has no
                # acceleration feedforward; this channel carries the
                # predecessor breadcrumb trail used for path tracking.
                channel = V2VChannelModel(
                    config.v2v, rng=sim.seeds.rng("v2v_channel")
                )

                pipeline = PlatoonPipeline(
                    sim.vehicles, config, carla_map=sim.world.get_map(),
                    profile_start_time=sim.clock.sim_time,
                    traffic_manager=sim.traffic_manager,
                    sensor_suites=suites, channel=channel,
                )
                settle = pipeline.kpi_start_time

                while sim.should_continue():
                    snapshot = sim.tick()
                    for record in pipeline.tick(snapshot):
                        sim.data_logger.write(record)
                        if record.platoon_index == 0 or snapshot.sim_time < settle:
                            continue
                        index = record.platoon_index
                        if record.gap_error is not None and math.isfinite(record.gap_error):
                            control_errors.setdefault(index, []).append(
                                (snapshot.sim_time, record.gap_error)
                            )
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
                end_time = sim.clock.sim_time
                sensor_reports = {
                    str(vid): suite.report() for vid, suite in suites.items()
                }
                sim.run.update_metadata(
                    experiment_group="sensor_experiments",
                    kpi=summary,
                    estimator=config.estimation.estimator,
                    sensors=sensor_reports,
                )
                run_dir = sim.run.run_dir
        except PlatoonError as exc:
            print(f"\n{RED}run failed:{RESET} {type(exc).__name__}: {exc}")
            return 1

    # estimator quality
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

    # control performance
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
        steady_trace = [
            value for when, value in control_errors.get(int(key), [])
            if when >= max(settle, end_time - 5.0)
        ]
        steady_mean = (
            sum(steady_trace) / len(steady_trace) if steady_trace else float("nan")
        )
        steady_abs = (
            sum(abs(value) for value in steady_trace) / len(steady_trace)
            if steady_trace else float("nan")
        )
        print(f"  {key:>3s} {steady_mean:>9.3f} "
              f"{steady_abs:>11.3f} "
              f"{stats['peak_abs_gap_error_m']:>11.3f} {stats['min_gap_m']:>9.2f} "
              f"{stats['peak_accel_ms2']:>7.2f} {stats['peak_decel_ms2']:>7.2f} "
              f"{stats['peak_abs_jerk_ms3']:>9.2f} "
              f"{stats['peak_comfort_jerk_ms3']:>9.2f}")
        control_ok &= bool(steady_trace) and steady_abs < 0.5
        control_ok &= stats["min_gap_m"] > 0.0
        comfort_ok &= stats["peak_abs_accel_ms2"] < 2.0
        # The comfort KPI is evaluated on the band-limited signal; the raw
        # value is reported alongside it and discussed in docs/REPORT.md, Section 5.2.
        comfort_ok &= stats["peak_comfort_jerk_ms3"] <= limits.max_jerk
        raw_jerk_peak = max(raw_jerk_peak, stats["peak_abs_jerk_ms3"])

    print(f"\n{DIM}{'-' * 78}{RESET}")
    print(f"{BOLD}Sensor experiment results{RESET}\n")
    criteria = Criteria()
    streaming_sensors = [
        name for name, enabled in (
            ("radar", config.sensors.radar.enabled),
            ("lidar", config.sensors.lidar.enabled),
            ("imu", config.sensors.imu.enabled),
            ("gnss", config.sensors.gnss.enabled),
        ) if enabled
    ]
    attached_sensors = [*streaming_sensors]
    if config.sensors.collision:
        attached_sensors.append("collision")
    sensors_ok, sensors_detail = _sensor_health(
        sensor_reports, streaming_sensors, attached_sensors,
    )
    criteria.check(
        "every enabled sensor attached and delivered callbacks without overflow",
        sensors_ok,
        sensors_detail,
    )
    criteria.check("gap estimate RMS error < 0.30 m", estimate_ok)
    criteria.check("predecessor associated > 99% of ticks", association_ok)
    criteria.check("steady-state |gap error| < 0.5 m on the estimate", control_ok)
    criteria.check(
        f"comfort KPIs retained (|a| < 2, band-limited jerk <= {limits.max_jerk})",
        comfort_ok,
        f"raw one-tick jerk peaks at {raw_jerk_peak:.2f} m/s^3 -- see docs/REPORT.md, Section 5.2",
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
