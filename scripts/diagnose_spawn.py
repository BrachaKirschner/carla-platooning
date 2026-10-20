#!/usr/bin/env python3
"""Diagnose platoon spawn geometry against a live CARLA server.

Written in response to a spawn failure on CARLA 0.9.16 / Town04, where all
three vehicles were placed at the same point: the reported bumper-to-bumper gap
was exactly -8.47 m, which is exactly minus one vehicle length, meaning the
longitudinal separation was exactly zero.

Rather than guess at the cause, this measures what the map actually does:

1. what `get_spawn_points()` returns at the configured index,
2. what `get_waypoint()` projects that to,
3. what `waypoint.previous(step)` returns at each step, and crucially **how far
   the waypoint actually moved** versus how far it was asked to move,
4. whether the resulting transforms are distinct,
5. which spawn points on this map have enough continuous lane behind them to
   hold the configured platoon.

Point 3 is the one that matters. `VehicleFactory._walk_back` decrements its
distance budget by the step size on every iteration, but if `previous()` returns
a waypoint at (or very near) the same position — which it can at a road
boundary, in a junction, or where the lane's `s` parameter does not advance —
the budget is consumed without the waypoint moving, and every follower is
placed on top of the leader.

Usage:
    python scripts/diagnose_spawn.py
    python scripts/diagnose_spawn.py --set carla.map_name=Town06
    python scripts/diagnose_spawn.py --scan          # rank all spawn points
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path
from typing import List, Optional, Tuple

_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_ROOT / "src"))

from platoon.config.manager import ConfigManager                # noqa: E402
from platoon.core.exceptions import PlatoonError                # noqa: E402
from platoon.simulation.carla_api import get_carla              # noqa: E402
from platoon.simulation.carla_client import CarlaConnection     # noqa: E402
from platoon.simulation.world_manager import (                  # noqa: E402
    tm_achievable_speed_kmh,
)

GREEN, RED, YELLOW, BOLD, DIM, RESET = (
    "\033[32m", "\033[31m", "\033[33m", "\033[1m", "\033[2m", "\033[0m"
)

_STEP = 2.0          # metres, matching VehicleFactory._LANE_WALK_STEP

#: Total heading change tolerated across the platoon, radians. Mirrors
#: VehicleFactory._MAX_SPAWN_HEADING_CHANGE.
_MAX_HEADING_CHANGE = 0.35


#: Distance ahead searched for a posted speed limit, metres. Mirrors what
#: VehicleFactory asks of the same OpenDRIVE signals ("274" is a speed limit).
_LIMIT_LOOKAHEAD_M = 1000.0


def _posted_limit_kmh(waypoint) -> Optional[float]:
    """Lowest posted limit ahead of ``waypoint``, or None if not discoverable."""
    try:
        landmarks = waypoint.get_landmarks_of_type(_LIMIT_LOOKAHEAD_M, "274")
    except Exception:
        return None
    limits = []
    for landmark in landmarks or ():
        try:
            value = float(landmark.value)
        except (AttributeError, TypeError, ValueError):
            continue
        if value > 1.0:
            limits.append(value)
    return min(limits) if limits else None


def _heading_delta(a, b) -> float:
    """Absolute heading change between two transforms, radians."""
    delta = math.radians(b.rotation.yaw) - math.radians(a.rotation.yaw)
    return abs(math.atan2(math.sin(delta), math.cos(delta)))


def _walk(carla_map, start, budget: float):
    """Walk backwards, returning (arc, heading change, junction, completed).

    Arc length is the measure that matters: vehicles are placed ALONG the lane,
    so the platoon needs that much lane, not that much straight-line distance.
    Comparing straight-line displacement to the required length -- as an earlier
    version of this script did -- reports FAIL on any curved but perfectly
    usable stretch.

    Heading change is reported separately, because it is a different failure:
    spacing is measured bumper-to-bumper along the follower's heading, so on a
    bend the achieved gap is smaller than the configured one.
    """
    current, arc, turned, junction, remaining = start, 0.0, 0.0, False, budget
    steps = 0
    while remaining > 1e-3 and steps < 400:
        options = current.previous(min(_STEP, remaining))
        if not options:
            return arc, turned, junction, False
        same = [o for o in options
                if o.road_id == current.road_id and o.lane_id == current.lane_id]
        chosen = same[0] if same else options[0]
        moved = _distance(current.transform, chosen.transform)
        if moved < 1e-3:
            return arc, turned, junction, False
        turned += _heading_delta(current.transform, chosen.transform)
        junction = junction or bool(getattr(chosen, "is_junction", False))
        arc += moved
        remaining -= moved
        current = chosen
        steps += 1
    return arc, turned, junction, True


def _distance(a, b) -> float:
    return math.hypot(a.location.x - b.location.x, a.location.y - b.location.y)


def _walk_report(carla, carla_map, start, budget: float) -> Tuple[float, int, bool]:
    """Walk backwards, reporting requested versus achieved displacement."""
    print(f"\n{BOLD}walking {budget:.1f} m backwards in {_STEP:.1f} m steps{RESET}\n")
    print(f"{DIM}  {'step':>4s} {'asked':>7s} {'moved':>8s} {'cumulative':>11s} "
          f"{'road':>6s} {'lane':>5s} {'junction':>9s}{RESET}")

    current = start
    cumulative = 0.0
    stalled = 0
    consecutive = 0
    steps = 0
    remaining = budget

    while remaining > 1e-3 and steps < 200:
        step = min(_STEP, remaining)
        options = current.previous(step)
        if not options:
            print(f"  {steps:>4d} {step:>7.2f} {'—':>8s} {cumulative:>11.2f}   "
                  f"{RED}lane ends here{RESET}")
            return cumulative, stalled, False

        same = [o for o in options
                if o.road_id == current.road_id and o.lane_id == current.lane_id]
        chosen = same[0] if same else options[0]

        moved = _distance(current.transform, chosen.transform)
        cumulative += moved
        if moved < step * 0.5:
            stalled += 1
            consecutive += 1
        else:
            consecutive = 0

        flag = ""
        if moved < 1e-3:
            flag = f"  {RED}<-- DID NOT MOVE{RESET}"
        elif moved < step * 0.5:
            flag = f"  {YELLOW}<-- moved less than asked{RESET}"
        if not same and len(options) > 1:
            flag += f"  {YELLOW}(branch: {len(options)} options){RESET}"

        if steps < 20 or moved < step * 0.5:
            print(f"  {steps:>4d} {step:>7.2f} {moved:>8.2f} {cumulative:>11.2f} "
                  f"{chosen.road_id:>6d} {chosen.lane_id:>5d} "
                  f"{str(chosen.is_junction):>9s}{flag}")

        current = chosen
        # Budget what was ACHIEVED, matching VehicleFactory._walk_back. Budgeting
        # the requested step is the defect this script exists to diagnose.
        remaining -= max(moved, 1e-3)
        steps += 1

        # A run of non-advancing steps will not recover; stop rather than
        # printing the same line two hundred times.
        if consecutive >= 5:
            print(f"\n  {RED}stopped after {consecutive} consecutive "
                  f"non-advancing steps{RESET}")
            break

    total = _distance(start.transform, current.transform)
    print(f"\n  requested {budget:.2f} m, path length {cumulative:.2f} m, "
          f"straight-line displacement {total:.2f} m")
    return total, stalled, True


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Diagnose spawn geometry")
    parser.add_argument("--config", default=str(_ROOT / "configs" / "default.yaml"))
    parser.add_argument("--set", dest="overrides", action="append", default=[])
    parser.add_argument("--scan", action="store_true",
                        help="rank every spawn point by usable lane behind it")
    args = parser.parse_args(argv)

    try:
        manager = ConfigManager.load(args.config, set_args=args.overrides)
    except PlatoonError as exc:
        print(f"{RED}configuration error:{RESET} {exc}")
        return 2
    config = manager.config

    print(f"\n{BOLD}Spawn geometry diagnostic{RESET}")
    print(f"{DIM}{'=' * 74}{RESET}\n")

    connection = CarlaConnection(config.carla)
    connection.connect()
    world = connection.load_world()
    carla = get_carla()
    carla_map = world.get_map()

    print(f"server      : {connection.server_version}")
    print(f"map         : {carla_map.name}")

    spawn_points = carla_map.get_spawn_points()
    print(f"spawn points: {len(spawn_points)}")

    # The platoon needs this much continuous lane behind the head vehicle.
    length = 8.5           # measured on the firetruck asset
    needed = (config.platoon.size - 1) * (config.platoon.initial_gap_m + length)
    print(f"platoon     : {config.platoon.size} vehicles, "
          f"{config.platoon.initial_gap_m} m gap -> needs ~{needed:.1f} m of lane")
    target = config.platoon.target_cruise_kmh
    print(f"cruise      : {target:.0f} km/h -> needs road posted at "
          f"{target / (tm_achievable_speed_kmh(1.0)):.0f} km/h or above\n")

    if args.scan:
        print(f"{BOLD}scanning every spawn point{RESET}  "
              f"{DIM}(usable = straight-line displacement achieved){RESET}\n")
        results = []
        for index, point in enumerate(spawn_points):
            waypoint = carla_map.get_waypoint(
                point.location, project_to_road=True,
                lane_type=carla.LaneType.Driving,
            )
            arc, turned, junction, walked = _walk(carla_map, waypoint, needed)
            usable_here = (
                walked and arc >= needed * 0.99
                and turned <= _MAX_HEADING_CHANGE and not junction
            )
            # Geometry is not the only precondition: a straight, junction-free
            # stretch posted at 30 km/h cannot carry an 80 km/h platoon, and a
            # scan that reported only the geometry recommended exactly such a
            # point on Town04.
            limit = _posted_limit_kmh(waypoint)
            fast_enough = limit is None or tm_achievable_speed_kmh(limit) >= target
            results.append(
                (usable_here and fast_enough, usable_here, -turned, arc,
                 index, junction, limit)
            )

        results.sort(reverse=True)
        usable = [r for r in results if r[0]]
        geometry_only = [r for r in results if r[1] and not r[0]]
        print(f"  {len([r for r in results if r[1]])} of {len(spawn_points)} "
              f"spawn points offer {needed:.1f} m of straight, junction-free "
              f"lane; {len(usable)} of those are also on road fast enough for "
              f"{target:.0f} km/h\n")
        print(f"{DIM}  {'rank':>4s} {'index':>7s} {'lane':>9s} {'bend':>8s} "
              f"{'junction':>9s} {'limit':>9s} {'usable':>7s}{RESET}")
        for rank, row in enumerate(results[:10]):
            ok_here, geom_ok, neg_turn, arc, index, junction, limit = row
            mark = GREEN if ok_here else RED
            shown = "unknown" if limit is None else f"{limit:.0f} km/h"
            print(f"  {rank:>4d} {index:>7d} {arc:>8.1f} m "
                  f"{math.degrees(-neg_turn):>7.0f}d {str(junction):>9s} "
                  f"{shown:>9s} {mark}{str(ok_here):>7s}{RESET}")
        if geometry_only and not usable:
            print(f"\n{YELLOW}Every geometrically usable spawn point is on road "
                  f"too slow for platoon.target_cruise_kmh={target:.0f}. The "
                  f"leader will cruise below the commanded speed there, and the "
                  f"spacing KPIs will describe the map rather than the "
                  f"controller.{RESET}")
        if usable:
            best = usable[0][4]
            print(f"\n{GREEN}{BOLD}Recommended:{RESET} "
                  f"--set platoon.spawn_point_index={best}")
            print(f"{DIM}  Make it permanent by setting platoon.spawn_point_index: "
                  f"{best} in your config.{RESET}")
        else:
            print(f"\n{RED}No spawn point on this map has enough continuous lane. "
                  f"Try a highway map (Town04, Town06) or reduce platoon.size / "
                  f"initial_gap_m.{RESET}")
        return 0 if usable else 1

    index = config.platoon.spawn_point_index
    if index >= len(spawn_points):
        print(f"{RED}spawn_point_index={index} exceeds "
              f"{len(spawn_points)} spawn points{RESET}")
        return 1

    point = spawn_points[index]
    print(f"{BOLD}spawn point {index}{RESET}")
    print(f"  location  ({point.location.x:.2f}, {point.location.y:.2f}, "
          f"{point.location.z:.2f})")
    print(f"  rotation  yaw={point.rotation.yaw:.2f}")

    waypoint = carla_map.get_waypoint(
        point.location, project_to_road=True, lane_type=carla.LaneType.Driving
    )
    print(f"\n{BOLD}projected waypoint{RESET}")
    print(f"  location  ({waypoint.transform.location.x:.2f}, "
          f"{waypoint.transform.location.y:.2f})")
    print(f"  yaw       {waypoint.transform.rotation.yaw:.2f}")
    print(f"  road_id   {waypoint.road_id}   lane_id {waypoint.lane_id}   "
          f"junction {waypoint.is_junction}")

    achieved, stalled, completed = _walk_report(carla, carla_map, waypoint, needed)
    arc, turned, junction, walked = _walk(carla_map, waypoint, needed)

    print(f"\n{DIM}{'-' * 74}{RESET}")
    print(f"{BOLD}verdict{RESET}\n")
    print(f"  arc length available  {arc:.1f} m of {needed:.1f} m needed")
    print(f"  heading change        {math.degrees(turned):.0f} deg "
          f"(limit {math.degrees(_MAX_HEADING_CHANGE):.0f} deg)")
    print(f"  passes a junction     {junction}\n")

    ok = True
    if not completed or not walked:
        ok = False
        print(f"  [{RED}FAIL{RESET}] the lane ends before the platoon fits")
    elif stalled:
        ok = False
        print(f"  [{RED}FAIL{RESET}] the waypoint stalled on {stalled} step(s): "
              f"previous() returned a waypoint at (or near) the same position")
        print(f"         This is the failure mode that placed every follower on "
              f"top of the\n         leader. Run with --scan to find a usable "
              f"spawn point.")
    elif arc < needed * 0.99:
        ok = False
        print(f"  [{RED}FAIL{RESET}] only {arc:.1f} m of lane, "
              f"{needed:.1f} m needed")
    elif turned > _MAX_HEADING_CHANGE:
        ok = False
        print(f"  [{RED}FAIL{RESET}] the lane turns "
              f"{math.degrees(turned):.0f} degrees within the platoon's length"
              + (" and crosses a junction" if junction else ""))
        print(f"         Spacing is measured along the follower's heading, so "
              f"across a bend\n         this sharp the achieved gap is far "
              f"smaller than configured.")
    else:
        print(f"  [{GREEN} OK {RESET}] {arc:.1f} m of straight, junction-free "
              f"lane ({math.degrees(turned):.0f} deg of bend)")

    if not ok:
        print(f"\n  Next: {BOLD}python scripts/diagnose_spawn.py --scan{RESET} "
              f"to find a usable spawn point.")
    print()
    # The exit code must agree with the verdict, or automation cannot use it.
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
