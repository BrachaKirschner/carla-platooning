#!/usr/bin/env python3
"""Analyse an archived run and locate the FIRST thing that went wrong.

Written because the author cannot run CARLA. Every previous attempt to explain a
live failure was inference from a console summary, and inference was repeatedly
wrong. This reads the per-tick telemetry the run already wrote and reports the
facts: where each vehicle went, what it was commanded to do, and the earliest
tick at which the run departed from intended behaviour.

The output is deliberately compact enough to paste back in full.

Usage:
    python scripts/diagnose_run.py                 # newest run in runs/
    python scripts/diagnose_run.py runs/<dir>
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence

_ROOT = Path(__file__).resolve().parents[1]

BOLD, DIM, RED, YELLOW, GREEN, RESET = (
    "\033[1m", "\033[2m", "\033[31m", "\033[33m", "\033[32m", "\033[0m"
)


def _newest_run() -> Optional[Path]:
    runs = _ROOT / "runs"
    if not runs.is_dir():
        return None
    candidates = [p for p in runs.iterdir() if (p / "telemetry.csv").is_file()]
    return max(candidates, key=lambda p: p.stat().st_mtime) if candidates else None


def _f(row: dict, key: str) -> Optional[float]:
    value = row.get(key)
    if value in (None, "", "None"):
        return None
    try:
        return float(value)
    except ValueError:
        return None


def _by_vehicle(rows: Sequence[dict]) -> Dict[str, List[dict]]:
    grouped: Dict[str, List[dict]] = {}
    for row in rows:
        grouped.setdefault(row.get("platoon_index", "?"), []).append(row)
    for series in grouped.values():
        series.sort(key=lambda r: _f(r, "sim_time") or 0.0)
    return grouped


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Diagnose an archived run")
    parser.add_argument("run_dir", nargs="?", default=None)
    args = parser.parse_args(argv)

    run_dir = Path(args.run_dir) if args.run_dir else _newest_run()
    if run_dir is None or not (run_dir / "telemetry.csv").is_file():
        print(f"{RED}no run with telemetry.csv found. Run a phase script "
              f"first.{RESET}")
        return 2

    with (run_dir / "telemetry.csv").open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        print(f"{RED}telemetry.csv is empty{RESET}")
        return 2

    print(f"\n{BOLD}Run diagnosis{RESET}  {DIM}{run_dir.name}{RESET}")
    print(f"{DIM}{'=' * 76}{RESET}\n")

    metadata = {}
    meta_path = run_dir / "metadata.json"
    if meta_path.is_file():
        try:
            metadata = json.loads(meta_path.read_text(encoding="utf-8"))
        except Exception:
            pass

    spawn = metadata.get("spawn") if isinstance(metadata.get("spawn"), dict) else {}
    def nested(section: str, key: str, default: str = "?") -> str:
        value = metadata.get(section)
        if isinstance(value, dict):
            return str(value.get(key, default))
        return str(value) if value is not None else default

    print(f"experiment : {metadata.get('experiment', '?')}")
    print(f"map        : {nested('carla', 'map')}")
    print(f"status     : {metadata.get('status', '?')} "
          f"({metadata.get('termination_reason', '?')})")
    print(f"spawn point: {spawn.get('spawn_point_index', '?')} "
          f"(auto={spawn.get('spawn_point_auto_selected', '?')})")
    print(f"ticks       : {len(rows)} rows, "
          f"{len({r.get('platoon_index') for r in rows})} vehicles\n")

    grouped = _by_vehicle(rows)

    # -- 1. did each vehicle move at all? ----------------------------------- #
    print(f"{BOLD}1. did each vehicle move?{RESET}\n")
    print(f"{DIM}  {'idx':>3s} {'rows':>5s} {'start x,y':>18s} {'end x,y':>18s} "
          f"{'dist':>8s} {'max spd':>8s} {'max thr':>7s}{RESET}")
    displacements = {}
    for index in sorted(grouped):
        series = grouped[index]
        xs = [_f(r, "x") for r in series if _f(r, "x") is not None]
        ys = [_f(r, "y") for r in series if _f(r, "y") is not None]
        if not xs:
            print(f"  {index:>3s} {len(series):>5d}   {RED}no position logged{RESET}")
            continue
        distance = sum(
            math.hypot(xs[i + 1] - xs[i], ys[i + 1] - ys[i])
            for i in range(len(xs) - 1)
        )
        displacements[index] = distance
        speeds = [s for s in (_f(r, "speed") for r in series) if s is not None]
        throttles = [t for t in (_f(r, "throttle") for r in series) if t is not None]
        print(f"  {index:>3s} {len(series):>5d} "
              f"{xs[0]:>8.1f},{ys[0]:>8.1f} {xs[-1]:>8.1f},{ys[-1]:>8.1f} "
              f"{distance:>7.1f}m {max(speeds) if speeds else 0:>7.1f} "
              f"{max(throttles) if throttles else 0:>7.2f}")

    stalled = [i for i, d in displacements.items() if d < 5.0]
    if stalled:
        print(f"\n  {RED}vehicles that never moved: {stalled}{RESET}")
        print(f"  {DIM}A follower that does not move received no throttle, or its "
              f"controller\n  produced none. Check 'max thr' above.{RESET}")

    # -- 2. the leader's path ------------------------------------------------ #
    print(f"\n{BOLD}2. the leader's trajectory and steering{RESET}\n")
    leader = grouped.get("0", [])
    if leader:
        print(f"{DIM}  {'t':>6s} {'x':>9s} {'y':>9s} {'yaw deg':>8s} {'speed':>6s} "
              f"{'steer':>7s} {'xtrack':>7s} {'path?':>6s}{RESET}")
        step = max(1, len(leader) // 14)
        for row in leader[::step]:
            t = _f(row, "sim_time") or 0.0
            xtrack = _f(row, "cross_track_error")
            available = row.get("path_available", "?")
            print(f"  {t:>6.2f} {_f(row,'x') or 0:>9.1f} {_f(row,'y') or 0:>9.1f} "
                  f"{math.degrees(_f(row,'heading') or 0.0):>8.1f} "
                  f"{_f(row,'speed') or 0:>6.2f} {_f(row,'steer') or 0:>7.3f} "
                  f"{(f'{xtrack:.2f}' if xtrack is not None else '-'):>7s} "
                  f"{str(available):>6s}")

        # Where did it stop?
        speeds = [(_f(r, "sim_time") or 0.0, _f(r, "speed") or 0.0) for r in leader]
        moving = [t for t, v in speeds if v > 1.0]
        if moving:
            last_moving = max(moving)
            final = speeds[-1][0]
            if final - last_moving > 2.0:
                print(f"\n  {RED}the leader stopped moving at t={last_moving:.1f}s "
                      f"and the run continued to t={final:.1f}s{RESET}")
                print(f"  {DIM}That is the primary fault. Everything after it -- "
                      f"gaps, jerk,\n  governor interventions -- is a consequence."
                      f"{RESET}")

        # Steering saturation is the signature of chasing an unreachable path.
        steers = [abs(_f(r, "steer") or 0.0) for r in leader]
        saturated = sum(1 for s in steers if s > 0.9)
        if saturated > len(steers) * 0.05:
            print(f"\n  {RED}steering saturated on {saturated} of {len(steers)} "
                  f"ticks ({100*saturated/len(steers):.0f}%){RESET}")
            print(f"  {DIM}The leader is chasing a path it cannot follow: the lane "
                  f"query is\n  returning points off its route.{RESET}")

        unavailable = sum(1 for r in leader if str(r.get("path_available")) in ("0", "False"))
        if unavailable:
            print(f"\n  {YELLOW}path unavailable on {unavailable} ticks: the lane "
                  f"query failed{RESET}")

    # -- 2b. followers: why is the gap wrong? -------------------------------- #
    print(f"\n{BOLD}3. follower gap and speed tracking{RESET}\n")
    for index in sorted(k for k in grouped if k not in ("0", "?")):
        series = [r for r in grouped[index]
                  if _f(r, "gap") is not None and math.isfinite(_f(r, "gap"))]
        if not series:
            print(f"  follower {index}: {RED}no gap ever measured{RESET}")
            continue
        print(f"{DIM}  follower {index}: "
              f"{'t':>6s} {'gap':>8s} {'target':>8s} {'err':>8s} {'spd':>6s} "
              f"{'pred spd':>8s} {'a_des':>7s} {'thr':>5s} {'brk':>5s}{RESET}")
        step = max(1, len(series) // 8)
        for row in series[::step]:
            pred = _f(row, "predecessor_speed")
            print(f"  {'':13s}{_f(row,'sim_time') or 0:>6.1f} "
                  f"{_f(row,'gap') or 0:>8.2f} {_f(row,'target_gap') or 0:>8.2f} "
                  f"{(_f(row,'gap') or 0) - (_f(row,'target_gap') or 0):>8.2f} "
                  f"{_f(row,'speed') or 0:>6.2f} "
                  f"{(f'{pred:.2f}' if pred is not None else '-'):>8s} "
                  f"{_f(row,'desired_accel') or 0:>7.2f} "
                  f"{_f(row,'throttle') or 0:>5.2f} {_f(row,'brake') or 0:>5.2f}")

        # A follower that is far behind AND at full throttle is speed-limited,
        # not mis-controlled. Those need opposite fixes.
        behind = [r for r in series
                  if (_f(r, "gap") or 0) - (_f(r, "target_gap") or 0) > 20.0]
        if behind:
            throttles = [_f(r, "throttle") or 0.0 for r in behind]
            speeds = [_f(r, "speed") or 0.0 for r in behind]
            preds = [_f(r, "predecessor_speed") or 0.0 for r in behind]
            saturated = sum(1 for t in throttles if t > 0.95) / len(throttles)
            print(f"\n  {YELLOW}follower {index} was >20 m behind on "
                  f"{len(behind)} ticks{RESET}")
            print(f"  {DIM}mean speed {sum(speeds)/len(speeds):.1f} m/s, "
                  f"predecessor {sum(preds)/len(preds):.1f} m/s, "
                  f"throttle saturated {saturated:.0%} of the time{RESET}")
            if saturated > 0.5:
                print(f"  {RED}-> speed-limited: it cannot physically catch up."
                      f"{RESET}")
            elif sum(speeds)/len(speeds) >= sum(preds)/len(preds) - 0.5:
                print(f"  {RED}-> matching the predecessor's speed but not "
                      f"closing: the gap CONTROLLER is not acting.{RESET}")
            else:
                print(f"  {RED}-> slower than the predecessor without full "
                      f"throttle: it is being held back (governor or "
                      f"speed cap).{RESET}")

    # -- 3. the first departure from intent --------------------------------- #
    print(f"\n{BOLD}4. earliest fault{RESET}\n")
    findings = []
    for index in sorted(grouped):
        if index == "0":
            continue
        for row in grouped[index]:
            t = _f(row, "sim_time") or 0.0
            gap = _f(row, "gap")
            if gap is not None and gap < 0.0:
                findings.append((t, f"follower {index}: gap {gap:.2f} m (collision)"))
                break
    for index in sorted(grouped):
        for row in grouped[index]:
            t = _f(row, "sim_time") or 0.0
            accel = _f(row, "accel")
            if accel is not None and abs(accel) > 15.0:
                findings.append((t, f"vehicle {index}: |accel| {abs(accel):.0f} m/s^2 "
                                    f"(impact, not control)"))
                break
    findings.sort()
    if findings:
        for t, text in findings[:6]:
            print(f"  t={t:>6.2f}s  {text}")
        print(f"\n  {BOLD}Fix the earliest one first.{RESET} The rest are "
              f"downstream of it.")
    else:
        print(f"  {GREEN}no collision or impact detected{RESET}")

    print(f"\n{DIM}{'=' * 76}{RESET}")
    print(f"{DIM}Paste this whole output back. Sections 1 and 2 identify whether "
          f"the fault is\nthe leader's path, the followers' control, or the "
          f"spawn geometry.{RESET}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
