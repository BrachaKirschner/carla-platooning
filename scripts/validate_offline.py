#!/usr/bin/env python3
"""Offline Phase 0 validation -- no CARLA server required.

Runs the identical production code path as ``run_phase0_smoke.py`` with the
fake CARLA module injected, and prints the resulting run artefacts. Useful for
verifying an installation, reviewing the pipeline without a GPU, and as the CI
gate before anything touches a real simulator.

Usage:
    python scripts/validate_offline.py
    python scripts/validate_offline.py --set platoon.size=5
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import tempfile
from pathlib import Path
from typing import List, Optional

_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_ROOT / "src"))
sys.path.insert(0, str(_ROOT / "tests"))

from fakes import fake_carla                                        # noqa: E402

from platoon.config.manager import ConfigManager                    # noqa: E402
from platoon.core.types import ControlCommand                       # noqa: E402
from platoon.simulation.carla_api import using_carla_module         # noqa: E402
from platoon.simulation.simulation_manager import SimulationManager  # noqa: E402
from platoon.telemetry.telemetry import TelemetryRecord             # noqa: E402

BOLD, DIM, GREEN, RESET = "\033[1m", "\033[2m", "\033[32m", "\033[0m"


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Offline Phase 0 validation")
    parser.add_argument("--config", default=str(_ROOT / "configs" / "default.yaml"))
    parser.add_argument("--set", dest="overrides", action="append", default=[])
    parser.add_argument(
        "--keep", action="store_true", help="write artefacts to ./runs instead of a temp dir"
    )
    args = parser.parse_args(argv)

    print(f"\n{BOLD}Offline Phase 0 validation{RESET} {DIM}(fake CARLA){RESET}")
    print(f"{DIM}{'=' * 70}{RESET}\n")

    output_root = str(_ROOT / "runs") if args.keep else tempfile.mkdtemp()
    overrides = list(args.overrides) + [
        f"logging.output_root={output_root}",
        "simulation.max_ticks=200",
        "experiment.name=phase0_offline_validation",
    ]
    manager = ConfigManager.load(args.config, set_args=overrides)
    config = manager.config

    print(f"config hash : {manager.hash}")
    print(f"platoon     : {config.platoon.size} vehicles")
    print(f"timestep    : {config.simulation.fixed_delta_seconds} s, "
          f"{config.simulation.max_ticks} ticks\n")

    with using_carla_module(fake_carla):
        with SimulationManager(manager) as sim:
            leader_command = ControlCommand(throttle=0.35)
            while sim.should_continue():
                snapshot = sim.tick()
                sim.leader.apply_control(leader_command)
                for vehicle in sim.vehicles:
                    state = vehicle.get_ground_truth(snapshot.sim_time)
                    predecessor = (
                        sim.vehicles[vehicle.platoon_index - 1]
                        if vehicle.platoon_index > 0 else None
                    )
                    sim.data_logger.write(TelemetryRecord(
                        tick=snapshot.tick,
                        sim_time=snapshot.sim_time,
                        frame=snapshot.frame,
                        dt=snapshot.dt,
                        vehicle_id=vehicle.id,
                        platoon_index=vehicle.platoon_index,
                        role=str(vehicle.role),
                        x=state.position[0], y=state.position[1],
                        heading=state.heading, speed=state.speed, accel=state.accel,
                        gap=vehicle.gap_to(predecessor) if predecessor else None,
                        throttle=vehicle.last_command.throttle,
                        brake=vehicle.last_command.brake,
                        compute_ms=snapshot.compute_time * 1000.0,
                    ))
            run_dir = sim.run.run_dir

    print(f"\n{DIM}{'-' * 70}{RESET}")
    print(f"{BOLD}artefacts{RESET}  {run_dir}\n")
    for path in sorted(run_dir.iterdir()):
        print(f"  {path.name:<20s} {path.stat().st_size:>10,d} bytes")

    metadata = json.loads((run_dir / "metadata.json").read_text())
    print(f"\n{BOLD}metadata{RESET}\n")
    for key in ("status", "termination_reason", "ticks", "telemetry_rows",
                "determinism_violations", "wall_clock_seconds"):
        print(f"  {key:<24s} {metadata.get(key)}")
    print(f"  {'initial gaps (m)':<24s} {metadata['spawn']['initial_gaps_m']}")

    profiling = metadata.get("profiling", {}).get("tick_total", {})
    if profiling:
        print(f"\n{BOLD}per-tick compute{RESET} {DIM}(fake physics; indicative only){RESET}\n")
        for key in ("mean_ms", "p95_ms", "max_ms", "real_time_factor_p95"):
            print(f"  {key:<24s} {profiling.get(key)}")

    with (run_dir / "telemetry.csv").open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    print(f"\n{BOLD}telemetry{RESET}  {len(rows)} rows x {len(rows[0])} columns\n")
    header = f"{'tick':>6s} {'t':>7s} {'idx':>4s} {'x':>10s} {'speed':>8s} {'gap':>8s}"
    print(f"  {DIM}{header}{RESET}")
    for row in rows[-6:]:
        gap = row["gap"] or "-"
        print(f"  {row['tick']:>6s} {float(row['sim_time']):>7.2f} "
              f"{row['platoon_index']:>4s} {float(row['x']):>10.2f} "
              f"{float(row['speed']):>8.2f} {gap:>8s}")

    print(f"\n{GREEN}{BOLD}offline validation complete{RESET}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
