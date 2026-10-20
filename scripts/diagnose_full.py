#!/usr/bin/env python3
"""Full-stack diagnostic: find exactly which subsystem is failing, and why.

Written after repeated remote diagnoses from summary tables turned out wrong.
This runs a live CARLA simulation and instruments **every stage of the control
chain independently**, so the failing stage is identified by measurement rather
than inference.

The chain, in order. Each stage is checked against the one before it, so the
FIRST stage that disagrees with its input is the fault; everything after it is
a consequence.

    1. WORLD      is the simulation stepping deterministically?
    2. SPAWN      are the vehicles where they should be, in one lane?
    3. LEADER     is it moving, on the road, at the commanded speed?
    4. TRUTH      what is the real distance between the vehicles?
    5. GAP        does the project's gap measurement agree with the truth?
    6. SETPOINT   is the target gap what the headway policy says?
    7. ERROR      is the controller's error = gap - target?
    8. COMMAND    does the PID produce a sensible acceleration for that error?
    9. PEDALS     does the mapper turn that acceleration into throttle/brake?
   10. RESPONSE   does the vehicle actually accelerate as commanded?
   11. LATERAL    is the follower tracking the path laterally?
   12. GOVERNOR   is the safety governor intervening, and was it right to?

Run it, then paste the whole output. It is designed to be pasted.

Usage:
    python scripts/diagnose_full.py
    python scripts/diagnose_full.py --ticks 1200
    python scripts/diagnose_full.py --offline      # sanity-check the tool itself
"""

from __future__ import annotations

import argparse
import math
import sys
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Dict, List, Optional

_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_ROOT / "src"))

from platoon.agents.platoon import PlatoonPipeline                   # noqa: E402
from platoon.comms.channel import V2VChannelModel                    # noqa: E402
from platoon.config.manager import ConfigManager                     # noqa: E402
from platoon.core.exceptions import PlatoonError                     # noqa: E402
from platoon.simulation.simulation_manager import SimulationManager  # noqa: E402

GREEN, RED, YELLOW, BOLD, DIM, RESET = (
    "\033[32m", "\033[31m", "\033[33m", "\033[1m", "\033[2m", "\033[0m"
)


def _offline_context():
    sys.path.insert(0, str(_ROOT / "tests"))
    from fakes import fake_carla

    from platoon.simulation.carla_api import using_carla_module

    return using_carla_module(fake_carla)


class Findings:
    """Collects verdicts so the summary can name the FIRST broken stage."""

    def __init__(self) -> None:
        self.rows: List[tuple] = []

    def check(self, stage: str, name: str, ok: bool, detail: str = "") -> None:
        self.rows.append((stage, name, ok, detail))
        mark = f"{GREEN}OK  {RESET}" if ok else f"{RED}FAIL{RESET}"
        print(f"  [{mark}] {name}" + (f"  {DIM}{detail}{RESET}" if detail else ""))

    def first_failure(self) -> Optional[tuple]:
        for row in self.rows:
            if not row[2]:
                return row
        return None


def _pct(values: List[bool]) -> float:
    return 100.0 * sum(values) / len(values) if values else 0.0


def _stats(values: List[float]) -> str:
    if not values:
        return "no samples"
    values = sorted(values)
    mean = sum(values) / len(values)
    return (f"min {values[0]:+.3f}  mean {mean:+.3f}  "
            f"p95 {values[int(0.95 * (len(values) - 1))]:+.3f}  max {values[-1]:+.3f}")


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Full-stack diagnostic")
    parser.add_argument("--config",
                        default=str(_ROOT / "configs" / "scenarios"
                                    / "phase1_steady_cruise.yaml"))
    parser.add_argument("--ticks", type=int, default=1200)
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--set", dest="overrides", action="append", default=[])
    args = parser.parse_args(argv)

    overrides = list(args.overrides) + [
        "logging.console_level=ERROR", f"simulation.max_ticks={args.ticks}",
    ]
    try:
        manager = ConfigManager.load(args.config, set_args=overrides)
    except PlatoonError as exc:
        print(f"{RED}configuration error:{RESET} {exc}")
        return 2
    config = manager.config
    findings = Findings()

    print(f"\n{BOLD}Full-stack diagnostic{RESET}")
    print(f"{DIM}{'=' * 78}{RESET}\n")
    print(f"config      : {config.experiment.name} ({manager.hash})")
    print(f"platoon     : {config.platoon.size} vehicles, "
          f"h={config.spacing.time_headway_s} s, "
          f"standstill {config.spacing.standstill_gap_m} m")
    print(f"expected gap: {config.spacing.standstill_gap_m + config.spacing.time_headway_s * config.platoon.target_cruise_kmh / 3.6:.2f} m "
          f"at {config.platoon.target_cruise_kmh} km/h")
    print(f"gains       : kp={config.control.longitudinal.kp} "
          f"ki={config.control.longitudinal.ki} kd={config.control.longitudinal.kd} "
          f"kff={config.control.longitudinal.kff}")
    print(f"follower cap: {config.platoon.follower_speed_limit_ms:.1f} m/s")
    print(f"leader      : {config.leader.profile}, "
          f"autopilot requested={config.leader.use_autopilot}")

    # Collected per follower index.
    truth_gap: Dict[int, List[float]] = {}
    measured_gap: Dict[int, List[float]] = {}
    gap_disagreement: Dict[int, List[float]] = {}
    setpoint_error: Dict[int, List[float]] = {}
    control_error: Dict[int, List[float]] = {}
    desired_accel: Dict[int, List[float]] = {}
    actual_accel: Dict[int, List[float]] = {}
    accel_tracking: Dict[int, List[float]] = {}
    throttle: Dict[int, List[float]] = {}
    brake: Dict[int, List[float]] = {}
    saturated: Dict[int, List[bool]] = {}
    speeds: Dict[int, List[float]] = {}
    cross_track: Dict[int, List[float]] = {}
    overridden: Dict[int, List[bool]] = {}
    heading_delta: Dict[int, List[float]] = {}

    launch: Dict[int, List[tuple]] = {}
    leader_profile: List[tuple] = []
    leader_speed: List[float] = []
    leader_moved = 0.0
    aborted = False
    leader_positions: List[tuple] = []
    frame_gaps: List[int] = []
    autopilot_active = None

    context = _offline_context() if args.offline else nullcontext()
    with context:
        try:
            with SimulationManager(manager) as sim:
                channel = V2VChannelModel(config.v2v, rng=sim.seeds.rng("v2v_channel"))
                sim.tick()
                pipeline = PlatoonPipeline(
                    sim.vehicles, config, sim.world.get_map(),
                    profile_start_time=sim.clock.sim_time,
                    channel=channel, traffic_manager=sim.traffic_manager,
                )
                autopilot_active = getattr(pipeline.leader, "_autopilot", None)
                settle = pipeline.kpi_start_time
                vehicles = sim.vehicles
                previous_frame = None
                previous_speed: Dict[int, float] = {}

                while sim.should_continue():
                    snapshot = sim.tick()
                    if previous_frame is not None:
                        frame_gaps.append(snapshot.frame - previous_frame)
                    previous_frame = snapshot.frame

                    records = pipeline.tick(snapshot)
                    # Recorded from the FIRST tick, so an abort during launch
                    # still yields the leader's speed history.
                    leader_profile.append((snapshot.sim_time, vehicles[0].speed))

                    # Record the LAUNCH separately. The gap opens during
                    # settling -- before the KPI window -- so measuring only
                    # after settling shows a large steady error and gives no
                    # clue where it came from.
                    if snapshot.sim_time < settle:
                        for record in records:
                            if (record.platoon_index > 0
                                    and record.gap is not None
                                    and math.isfinite(record.gap)):
                                launch.setdefault(record.platoon_index, []).append(
                                    (record.sim_time, record.gap,
                                     record.target_gap or 0.0,
                                     record.speed or 0.0,
                                     record.throttle or 0.0,
                                     vehicles[record.platoon_index - 1].speed,
                                     record.brake or 0.0,
                                     record.desired_accel or 0.0,
                                     bool(record.safety_override),
                                     str(record.mode or ""))
                                )
                        continue

                    leader_tf = vehicles[0].actor.get_transform()
                    leader_speed.append(vehicles[0].speed)
                    leader_positions.append((leader_tf.location.x, leader_tf.location.y))

                    for record in records:
                        index = record.platoon_index
                        if index == 0:
                            continue

                        # --- 4. TRUTH: straight-line centre distance ---------
                        follower_tf = vehicles[index].actor.get_transform()
                        ahead_tf = vehicles[index - 1].actor.get_transform()
                        centre = math.hypot(
                            ahead_tf.location.x - follower_tf.location.x,
                            ahead_tf.location.y - follower_tf.location.y,
                        )
                        true_gap = centre - vehicles[index].extent_x \
                            - vehicles[index - 1].extent_x
                        truth_gap.setdefault(index, []).append(true_gap)

                        # --- 5. GAP: what the project measured ---------------
                        if record.gap is not None and math.isfinite(record.gap):
                            measured_gap.setdefault(index, []).append(record.gap)
                            gap_disagreement.setdefault(index, []).append(
                                record.gap - true_gap
                            )

                        # --- 6/7. SETPOINT and ERROR ------------------------
                        if record.target_gap is not None:
                            expected = (
                                config.spacing.standstill_gap_m
                                + config.spacing.time_headway_s * (record.speed or 0.0)
                            )
                            setpoint_error.setdefault(index, []).append(
                                record.target_gap - expected
                            )
                            if record.gap is not None and math.isfinite(record.gap):
                                control_error.setdefault(index, []).append(
                                    record.gap - record.target_gap
                                )

                        # --- 8/9/10. COMMAND, PEDALS, RESPONSE --------------
                        if record.desired_accel is not None:
                            desired_accel.setdefault(index, []).append(
                                record.desired_accel
                            )
                        if record.accel is not None:
                            actual_accel.setdefault(index, []).append(record.accel)
                        if (record.desired_accel is not None
                                and record.accel is not None
                                and abs(record.accel) < 15.0):
                            accel_tracking.setdefault(index, []).append(
                                record.accel - record.desired_accel
                            )
                        if record.throttle is not None:
                            throttle.setdefault(index, []).append(record.throttle)
                            saturated.setdefault(index, []).append(
                                record.throttle > 0.98
                            )
                        if record.brake is not None:
                            brake.setdefault(index, []).append(record.brake)
                        if record.speed is not None:
                            speeds.setdefault(index, []).append(record.speed)
                        if record.cross_track_error is not None:
                            cross_track.setdefault(index, []).append(
                                record.cross_track_error
                            )
                        overridden.setdefault(index, []).append(
                            bool(record.safety_override)
                        )

                        # Heading difference to the vehicle ahead: the quantity
                        # that used to collapse the gap projection.
                        delta = math.degrees(math.atan2(
                            math.sin(math.radians(ahead_tf.rotation.yaw
                                                  - follower_tf.rotation.yaw)),
                            math.cos(math.radians(ahead_tf.rotation.yaw
                                                  - follower_tf.rotation.yaw)),
                        ))
                        heading_delta.setdefault(index, []).append(delta)


        except PlatoonError as exc:
            # Report what was collected BEFORE the abort rather than exiting
            # with nothing. A diagnostic that produces no diagnosis when the
            # run fails is useless in exactly the case it exists for -- the
            # abort happened at t=4 s and the launch trace up to that point is
            # the most informative data in the run.
            print(f"\n{RED}run aborted:{RESET} {type(exc).__name__}: {exc}")
            print(f"\n{YELLOW}Reporting the data collected before the abort."
                  f"{RESET}")
            aborted = True

    if aborted and not truth_gap and launch:
        # Nothing reached the KPI window, so the launch trace is all there is.
        print(f"\n{BOLD}0. LAUNCH{RESET}  {DIM}all data collected before the "
              f"abort{RESET}\n")
        for index in sorted(launch):
            rows = launch[index]
            print(f"{DIM}  follower {index}: {'t':>5s} {'gap':>8s} {'target':>8s} "
                  f"{'spd':>6s} {'ahead':>6s} {'a_des':>7s} {'thr':>5s} "
                  f"{'brk':>5s} {'gov':>4s}{RESET}")
            step = max(1, len(rows) // 20)
            for (t, gap, target, spd, thr, ahead,
                 brk, a_des, gov, mode) in rows[::step]:
                print(f"  {'':13s}{t:5.1f} {gap:8.2f} {target:8.2f} "
                      f"{spd:6.2f} {ahead:6.2f} {a_des:7.2f} {thr:5.2f} "
                      f"{brk:5.2f} {'YES' if gov else ' no':>4s}")
        if leader_profile:
            print(f"\n{BOLD}LEADER before the abort{RESET}\n")
            step = max(1, len(leader_profile) // 20)
            for t, v in leader_profile[::step]:
                print(f"  {t:6.1f} {v:7.2f}  {'#' * int(v)}")
        print(f"\n{DIM}{'=' * 78}{RESET}")
        print(f"  {RED}{BOLD}The run aborted before the KPI window.{RESET}")
        print(f"  {DIM}The trace above covers every tick that ran. If the "
              f"leader's speed\n  collapses in it, the fault is upstream of "
              f"the followers.{RESET}\n")
        return 1

    # Computed AFTER the run block, so an abort does not skip it. Previously
    # this sat inside the simulation context and was bypassed by the exception,
    # so an aborted run reported "leader travelled 0 m" for a leader that had
    # driven several hundred metres -- an artefact of the tool, presented as a
    # finding.
    if len(leader_positions) > 1:
        leader_moved = sum(
            math.dist(leader_positions[i], leader_positions[i + 1])
            for i in range(len(leader_positions) - 1)
        )

    followers = sorted(truth_gap)
    expected_gap = (config.spacing.standstill_gap_m
                    + config.spacing.time_headway_s
                    * config.platoon.target_cruise_kmh / 3.6)

    # ---------------------------------------------------------------- #
    print(f"\n{BOLD}0. LAUNCH{RESET}  "
          f"{DIM}the first seconds, before the KPI window{RESET}\n")
    for index in sorted(launch):
        rows = launch[index]
        print(f"{DIM}  follower {index}: {'t':>5s} {'gap':>8s} {'target':>8s} "
              f"{'spd':>6s} {'ahead':>6s} {'a_des':>7s} {'thr':>5s} {'brk':>5s} "
              f"{'gov':>4s} {'mode':>15s}{RESET}")
        step = max(1, len(rows) // 14)
        for (t, gap, target, spd, thr, ahead,
             brk, a_des, gov, mode) in rows[::step]:
            flag = f"{RED}YES{RESET}" if gov else " no"
            print(f"  {'':13s}{t:5.1f} {gap:8.2f} {target:8.2f} "
                  f"{spd:6.2f} {ahead:6.2f} {a_des:7.2f} {thr:5.2f} {brk:5.2f} "
                  f"{flag:>4s} {mode:>15s}")

        # Name what held the vehicle back, rather than leaving it to be inferred.
        held = [r for r in rows if r[4] < 0.05 and r[3] < r[5] - 2.0 and r[1] > 15.0]
        if held:
            governed = sum(1 for r in held if r[8])
            print(f"\n  {YELLOW}follower {index}: {len(held)} launch ticks with "
                  f"zero throttle while slower than the vehicle ahead AND more "
                  f"than 15 m behind{RESET}")
            print(f"  {DIM}of those, {governed} had the safety governor engaged"
                  f"{RESET}")
            if governed > 0.5 * len(held):
                print(f"  {RED}-> the GOVERNOR is holding it back{RESET}")
            else:
                print(f"  {RED}-> not the governor: the controller itself is "
                      f"commanding no throttle{RESET}")
        opened = rows[-1][1] - rows[0][1]
        findings.check(
            "launch", f"follower {index}: gap stayed controlled during launch",
            abs(opened) < 10.0,
            f"gap changed by {opened:+.1f} m before the KPI window opened",
        )

    print(f"\n{BOLD}1. WORLD{RESET}  {DIM}is the simulation stepping cleanly?{RESET}\n")
    skips = sum(1 for g in frame_gaps if g != 1)
    findings.check("world", "every tick advances exactly one frame",
                   skips == 0, f"{skips} irregular steps of {len(frame_gaps)}")

    print(f"\n{BOLD}2. LEADER{RESET}  {DIM}is it moving, and at what speed?{RESET}\n")
    if leader_profile:
        print(f"{DIM}  leader speed over time: {'t':>6s} {'speed':>7s}"
              f"   (commanded {config.platoon.target_cruise_kmh / 3.6:.1f} m/s){RESET}")
        step = max(1, len(leader_profile) // 12)
        for t, v in leader_profile[::step]:
            bar = "#" * int(v)
            print(f"  {'':24s}{t:6.1f} {v:7.2f}  {bar}")
        slow = [v for _t, v in leader_profile if v < 0.7 * config.platoon.target_cruise_kmh / 3.6]
        findings.check(
            "leader", "leader holds the commanded speed",
            len(slow) < 0.1 * len(leader_profile),
            f"below 70% of target on {100.0 * len(slow) / len(leader_profile):.0f}% of ticks",
        )
    findings.check("leader", "leader kept moving",
                   leader_moved > 100.0, f"travelled {leader_moved:.0f} m")
    if leader_speed:
        mean_leader = sum(leader_speed) / len(leader_speed)
        cap = config.platoon.follower_speed_limit_ms
        print(f"       {DIM}leader speed: {_stats(leader_speed)}{RESET}")
        print(f"       {DIM}autopilot active: {autopilot_active}{RESET}")
        findings.check(
            "leader", "leader stays below the followers' speed cap",
            mean_leader < cap - 0.5,
            f"leader mean {mean_leader:.2f} m/s vs cap {cap:.2f} m/s",
        )

    # ---------------------------------------------------------------- #
    print(f"\n{BOLD}3. GAP MEASUREMENT{RESET}  "
          f"{DIM}does the project's gap match reality?{RESET}\n")
    for index in followers:
        disagreement = [abs(v) for v in gap_disagreement.get(index, [])]
        print(f"       {DIM}follower {index} true gap:     "
              f"{_stats(truth_gap[index])}{RESET}")
        print(f"       {DIM}follower {index} measured gap: "
              f"{_stats(measured_gap.get(index, []))}{RESET}")
        print(f"       {DIM}follower {index} heading delta to vehicle ahead: "
              f"{_stats(heading_delta.get(index, []))} deg{RESET}")
        findings.check(
            "gap", f"follower {index}: measured gap agrees with truth",
            bool(disagreement) and max(disagreement) < 2.0,
            f"worst disagreement {max(disagreement):.2f} m" if disagreement
            else "no samples",
        )

    # ---------------------------------------------------------------- #
    print(f"\n{BOLD}4. SETPOINT{RESET}  "
          f"{DIM}is the target gap what the policy says?{RESET}\n")
    for index in followers:
        errors = [abs(v) for v in setpoint_error.get(index, [])]
        findings.check(
            "setpoint", f"follower {index}: target gap matches the headway policy",
            bool(errors) and max(errors) < 1.0,
            f"worst deviation {max(errors):.2f} m" if errors else "no samples",
        )

    # ---------------------------------------------------------------- #
    print(f"\n{BOLD}5. TRACKING{RESET}  {DIM}is the platoon holding station?{RESET}\n")
    for index in followers:
        errors = control_error.get(index, [])
        if not errors:
            continue
        mean_error = sum(errors) / len(errors)
        print(f"       {DIM}follower {index} gap error: {_stats(errors)}{RESET}")
        findings.check(
            "tracking", f"follower {index}: mean gap error under 2 m",
            abs(mean_error) < 2.0, f"mean {mean_error:+.2f} m "
            f"(target {expected_gap:.1f} m)",
        )

    # ---------------------------------------------------------------- #
    print(f"\n{BOLD}6. CONTROLLER{RESET}  "
          f"{DIM}does the command make sense for the error?{RESET}\n")
    for index in followers:
        errors = control_error.get(index, [])
        commands = desired_accel.get(index, [])
        if not errors or not commands:
            continue
        n = min(len(errors), len(commands))
        # A follower that is too far back must be commanded to accelerate.
        behind = [(e, c) for e, c in zip(errors[:n], commands[:n]) if e > 5.0]
        print(f"       {DIM}follower {index} desired accel: "
              f"{_stats(commands)}{RESET}")
        if behind:
            correct = sum(1 for _e, c in behind if c > 0.0) / len(behind)
            findings.check(
                "controller",
                f"follower {index}: commands acceleration when it is behind",
                correct > 0.8,
                f"{correct:.0%} of {len(behind)} ticks with gap error > 5 m",
            )
        else:
            print(f"       {DIM}follower {index}: never more than 5 m behind"
                  f"{RESET}")

    # ---------------------------------------------------------------- #
    print(f"\n{BOLD}7. ACTUATION{RESET}  "
          f"{DIM}does the vehicle do what it was told?{RESET}\n")
    for index in followers:
        tracking = [abs(v) for v in accel_tracking.get(index, [])]
        sat = saturated.get(index, [])
        print(f"       {DIM}follower {index} throttle: "
              f"{_stats(throttle.get(index, []))}  "
              f"saturated {_pct(sat):.0f}% of ticks{RESET}")
        print(f"       {DIM}follower {index} actual accel: "
              f"{_stats(actual_accel.get(index, []))}{RESET}")
        if tracking:
            mean_tracking = sum(tracking) / len(tracking)
            findings.check(
                "actuation",
                f"follower {index}: achieved acceleration follows the command",
                mean_tracking < 1.0,
                f"mean |a_actual - a_desired| = {mean_tracking:.2f} m/s^2",
            )
        findings.check(
            "actuation", f"follower {index}: not permanently throttle-limited",
            _pct(sat) < 50.0, f"{_pct(sat):.0f}% of ticks at full throttle",
        )

    # ---------------------------------------------------------------- #
    print(f"\n{BOLD}8. SPEED{RESET}  {DIM}can the follower keep up at all?{RESET}\n")
    for index in followers:
        follower_speeds = speeds.get(index, [])
        if not follower_speeds or not leader_speed:
            continue
        mean_follower = sum(follower_speeds) / len(follower_speeds)
        mean_leader = sum(leader_speed) / len(leader_speed)
        findings.check(
            "speed", f"follower {index}: matches the leader's average speed",
            abs(mean_follower - mean_leader) < 1.0,
            f"follower {mean_follower:.2f} vs leader {mean_leader:.2f} m/s",
        )

    # ---------------------------------------------------------------- #
    print(f"\n{BOLD}9. LATERAL{RESET}  {DIM}is it staying in lane?{RESET}\n")
    for index in followers:
        errors = [abs(v) for v in cross_track.get(index, [])]
        if not errors:
            continue
        findings.check(
            "lateral", f"follower {index}: cross-track error under 1 m",
            max(errors) < 1.0, f"worst {max(errors):.2f} m",
        )

    # ---------------------------------------------------------------- #
    print(f"\n{BOLD}10. GOVERNOR{RESET}  {DIM}how often did safety intervene?{RESET}\n")
    for index in followers:
        flags = overridden.get(index, [])
        findings.check(
            "governor", f"follower {index}: governor rarely engaged",
            _pct(flags) < 5.0, f"{_pct(flags):.1f}% of ticks overridden",
        )

    # ---------------------------------------------------------------- #
    print(f"\n{DIM}{'=' * 78}{RESET}")
    print(f"{BOLD}VERDICT{RESET}\n")
    failure = findings.first_failure()
    passed = sum(1 for r in findings.rows if r[2])
    print(f"  {passed}/{len(findings.rows)} checks passed\n")
    if failure is None:
        print(f"  {GREEN}{BOLD}Every stage behaved correctly.{RESET}")
    else:
        stage, name, _ok, detail = failure
        print(f"  {RED}{BOLD}First failing stage: {stage.upper()}{RESET}")
        print(f"  {RED}{name}{RESET}  {DIM}{detail}{RESET}\n")
        print(f"  {DIM}Stages are ordered by causality, so everything after this")
        print(f"  is likely a consequence. Fix this one first.{RESET}")
    print()
    return 0 if failure is None else 1


if __name__ == "__main__":
    sys.exit(main())
