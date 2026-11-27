#!/usr/bin/env python3
"""Run the proposal's matched throttle-and-speed-variance experiment."""

from __future__ import annotations

import argparse
import json
import sys
from contextlib import contextmanager, nullcontext
from pathlib import Path
from typing import List, Optional

_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_ROOT / "src"))

from platoon.agents.platoon import PlatoonPipeline  # noqa: E402
from platoon.comms.channel import V2VChannelModel  # noqa: E402
from platoon.analysis.fuel_proxy import evaluate_fuel_proxy  # noqa: E402
from platoon.analysis.kpi import evaluate_original_criteria  # noqa: E402
from platoon.config.manager import ConfigManager  # noqa: E402
from platoon.core.exceptions import PlatoonError  # noqa: E402
from platoon.sensors.factory import attach_sensors  # noqa: E402
from platoon.simulation.simulation_manager import SimulationManager  # noqa: E402

GREEN, RED, YELLOW, BOLD, DIM, RESET = (
    "\033[32m", "\033[31m", "\033[33m", "\033[1m", "\033[2m", "\033[0m"
)


@contextmanager
def _offline_context():
    sys.path.insert(0, str(_ROOT / "tests"))
    from fakes import fake_carla
    from platoon.simulation.carla_api import using_carla_module

    original_straight = fake_carla.ROAD_STRAIGHT_M
    fake_carla.ROAD_STRAIGHT_M = 10_000.0
    try:
        with using_carla_module(fake_carla):
            yield
    finally:
        fake_carla.ROAD_STRAIGHT_M = original_straight


def _percent(value: Optional[float]) -> str:
    return "not measurable" if value is None else f"{value:+.2f}%"


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Matched CARLA fuel-proxy experiment")
    parser.add_argument(
        "--config",
        default=str(_ROOT / "configs" / "scenarios" / "gap_control_sine.yaml"),
        help="dynamic scenario used to excite throttle and speed variation",
    )
    parser.add_argument("--set", dest="overrides", action="append", default=[])
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument("--out", help="optional JSON result path")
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
    if config.leader.profile == "constant":
        print(f"{RED}configuration error:{RESET} a dynamic leader profile is required; "
              "constant speed has near-zero reference variance")
        return 2

    print(f"\n{BOLD}Fuel-efficiency proxy -- matched control-activity comparison{RESET}")
    print(f"{DIM}{'=' * 78}{RESET}\n")
    print(f"experiment  : {config.experiment.name} ({manager.hash})")
    print(f"reference   : leader (index 0, non-following)")
    print(f"platooning  : followers 1-{config.platoon.size - 1}")
    print(f"profile     : {config.leader.profile}; identical vehicle physics")
    print(f"limitation  : control-effort proxy; no aerodynamic drafting model\n")

    records = []
    run_dir = None
    context = _offline_context() if args.offline else nullcontext()
    with context:
        try:
            with SimulationManager(manager) as sim:
                suites = {
                    vehicle.id: attach_sensors(
                        sim.world,
                        sim._registry,
                        vehicle,
                        config.sensors,
                        noise_seed=sim.seeds.seed_for("fuel_proxy_sensors"),
                    )
                    for vehicle in sim.vehicles
                }
                sim.prime_sensors(suites)
                channel = V2VChannelModel(
                    config.v2v, rng=sim.seeds.rng("v2v_channel")
                )
                pipeline = PlatoonPipeline(
                    sim.vehicles,
                    config,
                    carla_map=sim.world.get_map(),
                    profile_start_time=sim.clock.sim_time,
                    traffic_manager=sim.traffic_manager,
                    sensor_suites=suites,
                    channel=channel,
                )
                start_time = pipeline.kpi_start_time
                while sim.should_continue():
                    batch = pipeline.tick(sim.tick())
                    for record in batch:
                        sim.data_logger.write(record)
                    records.extend(batch)

                proxy = evaluate_fuel_proxy(records, start_time_s=start_time)
                summary = pipeline.summary.to_dict()
                original = evaluate_original_criteria(
                    summary,
                    fuel_throttle_variance_improvement_percent=(
                        proxy.throttle_variance_reduction_percent
                    ),
                    fuel_speed_variance_improvement_percent=(
                        proxy.speed_variance_reduction_percent
                    ),
                )
                payload = proxy.to_dict()
                payload["original_criterion"] = original["fuel_efficiency_proxy"]
                sim.run.update_metadata(
                    experiment_group="fuel_proxy",
                    fuel_proxy=payload,
                    kpi=summary,
                    original_criteria=original,
                )
                run_dir = sim.run.run_dir
        except PlatoonError as exc:
            print(f"\n{RED}run failed:{RESET} {type(exc).__name__}: {exc}")
            return 1

    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print(f"{BOLD}measured result{RESET}\n")
    print(f"  throttle variance: {proxy.reference_throttle_variance:.6f} reference, "
          f"{proxy.platoon_throttle_variance:.6f} platoon "
          f"({_percent(proxy.throttle_variance_reduction_percent)} reduction)")
    print(f"  speed variance   : {proxy.reference_speed_variance_m2s2:.6f} reference, "
          f"{proxy.platoon_speed_variance_m2s2:.6f} platoon "
          f"({_percent(proxy.speed_variance_reduction_percent)} reduction)")
    print(f"  tractive effort  : {proxy.reference_tractive_effort_j_per_kg:.3f} reference, "
          f"{proxy.platoon_tractive_effort_j_per_kg:.3f} platoon "
          f"({_percent(proxy.tractive_effort_reduction_percent)} reduction)\n")

    if proxy.passed_original_target is None:
        mark, verdict = YELLOW, "NOT MEASURABLE"
    elif proxy.passed_original_target:
        mark, verdict = GREEN, "PASS"
    else:
        mark, verdict = RED, "FAIL"
    print(f"  [{mark}{verdict}{RESET}] original target: both throttle and speed variance "
          "5-10% lower")
    print(f"  {DIM}{proxy.interpretation}{RESET}")
    print(f"\nartefacts: {run_dir}\n")

    # Exit 1 lets the campaign record an unmet proposal target as a finding.
    return 0 if proxy.passed_original_target else 1


if __name__ == "__main__":
    sys.exit(main())
