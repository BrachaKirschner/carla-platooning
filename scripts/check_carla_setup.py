#!/usr/bin/env python3
"""Check the connection, timing, spawning, telemetry, and cleanup in CARLA."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import List, Optional, Tuple

_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_ROOT / "src"))

from platoon.config.manager import ConfigManager                    # noqa: E402
from platoon.core.exceptions import PlatoonError, RunAbortedError    # noqa: E402
from platoon.core.types import ControlCommand                       # noqa: E402
from platoon.simulation.simulation_manager import SimulationManager  # noqa: E402
from platoon.telemetry.telemetry import TelemetryRecord             # noqa: E402

GREEN, RED, YELLOW, BOLD, DIM, RESET = (
    "\033[32m", "\033[31m", "\033[33m", "\033[1m", "\033[2m", "\033[0m"
)


class Report:
    """Collect and print correctness checks and performance warnings."""

    def __init__(self) -> None:
        self._results: List[Tuple[str, str, str]] = []

    def _record(self, name: str, status: str, detail: str = "") -> bool:
        self._results.append((name, status, detail))
        colours = {"PASS": GREEN, "WARN": YELLOW, "FAIL": RED}
        mark = f"{colours[status]}{status}{RESET}"
        print(f"  [{mark}] {name}" + (f"  {DIM}{detail}{RESET}" if detail else ""))
        return status == "PASS"

    def check(self, name: str, passed: bool, detail: str = "") -> bool:
        """Record a simulation/infrastructure correctness criterion."""
        return self._record(name, "PASS" if passed else "FAIL", detail)

    def performance(
        self, name: str, passed: bool, detail: str = "", *, strict: bool = False
    ) -> bool:
        """Record hardware-dependent real-time performance separately."""
        status = "PASS" if passed else ("FAIL" if strict else "WARN")
        return self._record(name, status, detail)

    @property
    def all_passed(self) -> bool:
        return all(status != "FAIL" for _name, status, _detail in self._results)

    def summary(self) -> str:
        passed = sum(1 for _name, status, _detail in self._results if status == "PASS")
        warnings = sum(1 for _name, status, _detail in self._results if status == "WARN")
        failures = sum(1 for _name, status, _detail in self._results if status == "FAIL")
        total = len(self._results)
        colour = RED if failures else (YELLOW if warnings else GREEN)
        warning_label = "warning" if warnings == 1 else "warnings"
        failure_label = "failure" if failures == 1 else "failures"
        return (
            f"{colour}{BOLD}{passed} passed, {warnings} {warning_label}, "
            f"{failures} {failure_label} "
            f"({total} checks){RESET}"
        )


def _run_once(
    manager: ConfigManager, collect_trajectory: bool = False
) -> Tuple[Path, List[float], dict]:
    """Execute one run, optionally recording the leader's trajectory."""
    trajectory: List[float] = []

    # Same convention as agents.platoon.PlatoonPipeline._check_leader_alive:
    # a leader below this speed for this long, once it has had a fair chance
    # to accelerate, cannot produce meaningful telemetry. CARLA setup applies raw
    # throttle directly and never goes through that pipeline, so nothing else
    # catches this here -- and a degraded run otherwise reports 6000 ticks of
    # telemetry and "PASS" on every structural criterion while the leader
    # travelled a few metres. This was found live: real, not hypothetical.
    ALIVE_SPEED = 1.0
    STALL_TIMEOUT_S = 4.0
    GRACE_PERIOD_S = 8.0
    VALIDATION_WINDOW_S = 12.0

    with SimulationManager(manager) as sim:
        run_dir = sim.run.run_dir

        # Full throttle makes this a drivetrain liveness test with a clear
        # interpretation.  The Carlacola can remain below 1 m/s for four
        # seconds at throttle=0.35 even when its drivetrain is healthy, which
        # made the previous smoke test abort a valid CARLA session.  CARLA setup
        # judges whether the actor can move, not throttle calibration.
        leader_command = ControlCommand(throttle=1.0)
        stalled_since: Optional[float] = None

        while sim.should_continue():
            snapshot = sim.tick()
            sim.leader.apply_control(leader_command)

            if (
                snapshot.sim_time >= GRACE_PERIOD_S
                and snapshot.sim_time <= VALIDATION_WINDOW_S
            ):
                if sim.leader.speed >= ALIVE_SPEED:
                    stalled_since = None
                elif stalled_since is None:
                    stalled_since = snapshot.sim_time
                elif snapshot.sim_time - stalled_since >= STALL_TIMEOUT_S:
                    raise RunAbortedError(
                        f"leader speed has been below {ALIVE_SPEED} m/s for "
                        f"{snapshot.sim_time - stalled_since:.1f} s under sustained "
                        f"throttle={leader_command.throttle} -- this is not a "
                        f"controller problem (CARLA setup applies no control logic), "
                        f"it is degraded vehicle physics. Measured live: identical "
                        f"code and settings produced normal acceleration on one "
                        f"CARLA session and this crawl on another. Restart the "
                        f"CARLA server and retry before trusting any run."
                    )

            elif snapshot.sim_time > VALIDATION_WINDOW_S:
                # This check intentionally applies no steering. Once the
                # vehicle has been on the road long enough to validate its
                # drivetrain, leaving the lane is expected and not evidence of
                # degraded CARLA physics.
                stalled_since = None

            for vehicle in sim.vehicles:
                state = vehicle.get_ground_truth(snapshot.sim_time)
                predecessor = (
                    sim.vehicles[vehicle.platoon_index - 1]
                    if vehicle.platoon_index > 0
                    else None
                )
                sim.data_logger.write(
                    TelemetryRecord(
                        tick=snapshot.tick,
                        sim_time=snapshot.sim_time,
                        frame=snapshot.frame,
                        dt=snapshot.dt,
                        vehicle_id=vehicle.id,
                        platoon_index=vehicle.platoon_index,
                        role=str(vehicle.role),
                        x=state.position[0],
                        y=state.position[1],
                        z=state.position[2],
                        heading=state.heading,
                        speed=state.speed,
                        accel=state.accel,
                        yaw_rate=state.yaw_rate,
                        gap=vehicle.gap_to(predecessor) if predecessor else None,
                        predecessor_id=predecessor.id if predecessor else None,
                        throttle=vehicle.last_command.throttle,
                        brake=vehicle.last_command.brake,
                        steer=vehicle.last_command.steer,
                        compute_ms=snapshot.compute_time * 1000.0,
                    )
                )

            if collect_trajectory:
                trajectory.append(
                    round(sim.leader.get_ground_truth(snapshot.sim_time).position[0], 6)
                )

        world = sim.world
        run_context = sim.run

    # `sim.run.metadata` is only complete once `__exit__` -> `teardown()` ->
    # `RunContext.finalise()` has run, because status, ticks, telemetry_rows
    # and determinism_violations are written there. Reading it before the
    # `with` block exits captures a pre-teardown snapshot missing exactly the
    # fields this report checks, which made every one of those checks read
    # "None" and FAIL on a run that had in fact completed correctly.
    metadata = dict(run_context.metadata)

    # Read settings after teardown to confirm restoration.
    metadata["_post_teardown_synchronous"] = bool(
        world.get_settings().synchronous_mode
    )
    # Count only actors this project can spawn (vehicles and sensors), not
    # every actor in the world. A populated map's traffic lights, signs and
    # spectator camera are always present and are not this run's to destroy;
    # counting them made this check FAIL on every run on every non-empty map.
    remaining = [
        a for a in world.get_actors()
        if a.type_id.startswith("vehicle.") or a.type_id.startswith("sensor.")
    ]
    metadata["_post_teardown_actors"] = len(remaining)
    return run_dir, trajectory, metadata


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Check the CARLA setup")
    parser.add_argument("--config", default=str(_ROOT / "configs" / "default.yaml"))
    parser.add_argument(
        "--set", dest="overrides", action="append", default=[],
        help="dotted override, e.g. --set platoon.size=5",
    )
    parser.add_argument(
        "--no-determinism-check", action="store_true",
        help="skip the second identical run used to verify determinism",
    )
    parser.add_argument(
        "--strict-realtime", action="store_true",
        help="fail when p95 per-tick compute time exceeds the 50 ms real-time budget",
    )
    args = parser.parse_args(argv)

    print(f"\n{BOLD}CARLA setup check{RESET}  "
          f"{DIM}infrastructure only -- NO control logic{RESET}")
    print(f"{DIM}{'=' * 70}{RESET}\n")
    print(f"{YELLOW}This test validates connection, determinism, spawning, "
          f"telemetry and teardown.{RESET}")
    print(f"{YELLOW}It runs NO platooning logic: the leader is given a constant "
          f"throttle with no{RESET}")
    print(f"{YELLOW}steering, and the followers receive no commands at all. The "
          f"leader will drive{RESET}")
    print(f"{YELLOW}straight off the road, and the followers will not move. That "
          f"is expected here.{RESET}")
    print(f"{DIM}For autonomous platooning, run one of the experiment scripts:")
    print(f"  python scripts/run_gap_control.py   closed-loop gap control + path tracking")
    print(f"  python scripts/run_v2v_experiments.py   with radar and V2V")
    print(f"  python scripts/run_safety_scenarios.py   with the tactical FSM{RESET}\n")

    report = Report()

    # CARLA setup is an infrastructure smoke test.  The project-wide default is a
    # five-minute experiment (6000 ticks), which made this command run for ten
    # simulated minutes because it also repeats the run for determinism.  A
    # short 15 s run is enough to exercise connection, spawning, telemetry and
    # teardown.  An explicit CLI value still wins when a longer soak is wanted.
    overrides = list(args.overrides)
    if not any(item.startswith("simulation.max_ticks=") for item in overrides):
        overrides.append("simulation.max_ticks=300")

    try:
        manager = ConfigManager.load(args.config, set_args=overrides)
    except PlatoonError as exc:
        print(f"{RED}configuration error:{RESET} {exc}")
        return 2

    config = manager.config
    print(f"experiment : {config.experiment.name}")
    print(f"config     : {manager.hash}")
    print(f"map        : {config.carla.map_name}")
    print(f"platoon    : {config.platoon.size} vehicles, {config.platoon.initial_gap_m} m gap")
    print(f"timestep   : {config.simulation.fixed_delta_seconds} s "
          f"({config.simulation.rate_hz:.0f} Hz), {config.simulation.max_ticks} ticks")
    print(f"\n{DIM}{'-' * 70}{RESET}")
    print(f"{BOLD}run 1{RESET}\n")

    try:
        run_dir, trajectory, metadata = _run_once(manager, collect_trajectory=True)
    except PlatoonError as exc:
        print(f"\n{RED}run failed:{RESET} {type(exc).__name__}: {exc}")
        if "SpawnError" in type(exc).__name__:
            print(f"\n{YELLOW}Spawn geometry depends on the map's lane graph, which "
                  f"differs between CARLA builds. Try Town04 or Town06, leave "
                  f"platoon.spawn_point_index=-1 for automatic selection, or "
                  f"reduce the platoon size or initial gap.{RESET}\n")
        return 1

    print(f"\n{DIM}{'-' * 70}{RESET}")
    print(f"{BOLD}criteria{RESET}\n")

    # 1-2. Connection, versions and synchronous ticking.
    report.check(
        "connected and versions matched",
        metadata.get("carla", {}).get("carla_server") is not None,
        f"server {metadata.get('carla', {}).get('carla_server')}",
    )
    report.check(
        "fixed timestep held for the whole run",
        metadata.get("determinism_violations", -1) == 0,
        f"{metadata.get('determinism_violations')} violations",
    )
    report.check(
        "ran to completion",
        metadata.get("status") == "complete",
        f"{metadata.get('ticks')} ticks, reason={metadata.get('termination_reason')}",
    )

    # 3. Spawn geometry and physics matching.
    gaps = metadata.get("spawn", {}).get("initial_gaps_m", [])
    target = config.platoon.initial_gap_m
    gap_ok = bool(gaps) and all(abs(g - target) < 1.0 for g in gaps)
    report.check(
        "platoon spawned in-lane at the configured gap",
        gap_ok,
        f"gaps={gaps} target={target} m",
    )

    vehicles = metadata.get("spawn", {}).get("vehicles", [])
    masses = [v.get("physics", {}).get("mass") for v in vehicles]
    report.check(
        "physics matched across the platoon",
        len(set(m for m in masses if m is not None)) <= 1,
        f"masses={masses}",
    )

    # 4-5. Artefacts.
    expected = ["config.yaml", "metadata.json", "telemetry.csv", "events.jsonl", "run.log"]
    missing = [name for name in expected if not (run_dir / name).exists()]
    report.check("all run artefacts written", not missing, f"missing={missing or 'none'}")

    rows = metadata.get("telemetry_rows", 0)
    final_tick = int(metadata.get("ticks", 0))
    first_logged_tick = final_tick - len(trajectory) + 1
    logged_ticks = sum(
        tick % config.logging.log_every_n_ticks == 0
        for tick in range(first_logged_tick, final_tick + 1)
    )
    expected_rows = logged_ticks * config.platoon.size
    report.check(
        "telemetry is complete",
        rows == expected_rows,
        f"{rows} rows (expected {logged_ticks} logged ticks x "
        f"{config.platoon.size} vehicles = {expected_rows})",
    )

    # 6. Teardown.
    report.check(
        "world settings restored (synchronous mode off)",
        metadata.get("_post_teardown_synchronous") is False,
    )
    report.check(
        "every actor destroyed",
        metadata.get("_post_teardown_actors") == 0,
        f"{metadata.get('_post_teardown_actors')} remaining",
    )

    # 7. Real-time feasibility, reported separately from the synchronous KPIs.
    profiling = metadata.get("profiling", {}).get("tick_total", {})
    rtf = profiling.get("real_time_factor_p95")
    if rtf is not None:
        report.performance(
            "per-tick compute fits the timestep budget",
            rtf < 1.0,
            f"p95 real-time factor = {rtf:.3f} ({profiling.get('p95_ms', 0):.2f} ms "
            f"of {config.simulation.fixed_delta_seconds * 1000:.0f} ms)",
            strict=args.strict_realtime,
        )

    # 8. Determinism, verified rather than assumed.
    if not args.no_determinism_check:
        print(f"\n{DIM}{'-' * 70}{RESET}")
        print(f"{BOLD}run 2 (determinism check: identical seed and config){RESET}\n")
        try:
            _run_dir2, trajectory2, _metadata2 = _run_once(manager, collect_trajectory=True)
        except PlatoonError as exc:
            print(f"{RED}second run failed:{RESET} {exc}")
            return 1

        print()
        identical = trajectory == trajectory2
        if identical:
            detail = f"{len(trajectory)} samples identical"
        else:
            first = next(
                (i for i, (a, b) in enumerate(zip(trajectory, trajectory2)) if a != b),
                -1,
            )
            detail = f"first divergence at sample {first}"
        report.check("identical config and seed reproduce the run", identical, detail)

    print(f"\n{DIM}{'=' * 70}{RESET}")
    print(f"{report.summary()}")
    print(f"artefacts: {run_dir}\n")
    return 0 if report.all_passed else 1


if __name__ == "__main__":
    sys.exit(main())
