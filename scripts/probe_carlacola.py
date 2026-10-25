#!/usr/bin/env python3
"""Measure one Carlacola's longitudinal response in live CARLA."""

from __future__ import annotations

import argparse
import math
import sys
from collections import defaultdict
from contextlib import nullcontext
from pathlib import Path
from typing import Optional

_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_ROOT / "src"))

from platoon.config.manager import ConfigManager  # noqa: E402
from platoon.core.exceptions import PlatoonError  # noqa: E402
from platoon.core.types import ControlCommand  # noqa: E402
from platoon.simulation.carla_api import get_carla  # noqa: E402
from platoon.simulation.simulation_manager import SimulationManager  # noqa: E402
from platoon.utils.geometry import normalise_angle  # noqa: E402


def _steer(vehicle) -> float:
    carla = get_carla()
    transform = vehicle.actor.get_transform()
    waypoint = vehicle.actor.get_world().get_map().get_waypoint(
        transform.location, project_to_road=True
    )
    if waypoint is None:
        return 0.0
    error = normalise_angle(math.radians(
        waypoint.transform.rotation.yaw - transform.rotation.yaw
    ))
    return max(-0.25, min(0.25, 1.2 * error))


def _mean(values):
    return sum(values) / len(values) if values else float("nan")


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ticks-per-stage", type=int, default=120)
    parser.add_argument(
        "--initial-speed-kmh",
        type=float,
        default=80.0,
        help="speed injected before the probe; use 0 to diagnose launch/gear behaviour",
    )
    parser.add_argument(
        "--max-rpm",
        type=float,
        default=None,
        help="optional engine limiter override for an A/B powertrain probe",
    )
    parser.add_argument(
        "--full-only",
        action="store_true",
        help="run only the full-throttle stage (useful for top-speed A/B tests)",
    )
    parser.add_argument(
        "--brake-only",
        action="store_true",
        help="run only the 0.4-brake stage (useful for low-speed downshift tests)",
    )
    parser.add_argument(
        "--brake-level", type=float, default=0.4,
        help="constant brake used with --brake-only (default: 0.4)",
    )
    parser.add_argument(
        "--manual-gear", type=int, default=None,
        help="hold this forward gear during the probe",
    )
    parser.add_argument("--set", dest="overrides", action="append", default=[])
    args = parser.parse_args(argv)
    overrides = list(args.overrides) + [
        "experiment.name=carlacola_probe",
        "simulation.max_ticks=2000",
        f"platoon.initial_speed_kmh={args.initial_speed_kmh}",
        "control.safety_monitor=passthrough",
        "logging.console_level=ERROR",
    ]
    try:
        manager = ConfigManager.load(
            str(_ROOT / "configs" / "default.yaml"), set_args=overrides
        )
    except PlatoonError as exc:
        print(f"configuration error: {exc}")
        return 2

    stages = [
        ("full", 1.0, 0.0),
        ("coast", 0.0, 0.0),
        ("brake_02", 0.0, 0.2),
        ("brake_04", 0.0, 0.4),
        ("brake_08", 0.0, 0.8),
    ]
    if args.full_only:
        stages = stages[:1]
    elif args.brake_only:
        level = max(0.0, min(1.0, args.brake_level))
        stages = [(f"brake_{level:.2f}", 0.0, level)]
    rows = defaultdict(list)
    collisions = []
    physics_summary = {}
    context = nullcontext()
    with context:
        try:
            with SimulationManager(manager) as sim:
                if args.max_rpm is not None:
                    for vehicle in sim.vehicles:
                        tuned = vehicle.get_physics_control()
                        tuned.max_rpm = args.max_rpm
                        vehicle.apply_physics_control(tuned)
                physics = sim.leader.get_physics_control()
                physics_summary = {
                    "mass": float(physics.mass),
                    "max_rpm": float(physics.max_rpm),
                    "final_ratio": float(physics.final_ratio),
                    "torque_curve": [
                        (float(point.x), float(point.y))
                        for point in physics.torque_curve
                    ],
                    "forward_gears": [
                        (float(gear.ratio), float(gear.down_ratio),
                         float(gear.up_ratio))
                        for gear in physics.forward_gears
                    ],
                }
                carla = get_carla()
                sensor_bp = sim.world.get_blueprint_library().find(
                    "sensor.other.collision"
                )
                sensor = sim.world.spawn_actor(
                    sensor_bp, carla.Transform(), attach_to=sim.leader.actor
                )
                sensor.listen(lambda event: collisions.append(event))
                previous_speed = sim.leader.speed
                for stage, throttle, brake in stages:
                    for _ in range(args.ticks_per_stage):
                        # Apply the same manoeuvre to the whole matched fleet.
                        # Braking only the leader makes the probe's followers
                        # strike it, contaminating the measured deceleration
                        # with collision impulses exactly where low-speed brake
                        # authority is being diagnosed.
                        for vehicle in sim.vehicles:
                            steer = _steer(vehicle)
                            if args.manual_gear is None:
                                vehicle.apply_control(ControlCommand(
                                    throttle=throttle, brake=brake, steer=steer,
                                ))
                            else:
                                vehicle.actor.apply_control(carla.VehicleControl(
                                    throttle=throttle, brake=brake, steer=steer,
                                    manual_gear_shift=True, gear=args.manual_gear,
                                ))
                        snapshot = sim.tick()
                        state = sim.leader.get_ground_truth(snapshot.sim_time)
                        try:
                            control = sim.leader.actor.get_control()
                            gear = int(control.gear)
                            hand_brake = bool(control.hand_brake)
                        except AttributeError:
                            gear, hand_brake = -1, False
                        finite_diff = (state.speed - previous_speed) / snapshot.dt
                        rows[stage].append({
                            "speed": state.speed,
                            "carla_accel": state.accel,
                            "finite_diff_accel": finite_diff,
                            "throttle": throttle,
                            "brake": brake,
                            "gear": gear,
                            "hand_brake": hand_brake,
                        })
                        previous_speed = state.speed
                sensor.stop()
                sensor.destroy()
        except PlatoonError as exc:
            print(f"probe failed: {type(exc).__name__}: {exc}")
            return 1

    print("Carlacola live longitudinal probe")
    print("CARLA 0.9.16 expected; samples are post-tick and command-aligned")
    print(f"physics: {physics_summary}")
    print(f"collision events: {len(collisions)}")
    print("stage       n   speed mean/min/max     CARLA a mean/min/max     FD a mean/min/max")
    for stage, _throttle, _brake in stages:
        data = rows[stage][10:]
        speed = [r["speed"] for r in data]
        accel = [r["carla_accel"] for r in data]
        fd = [r["finite_diff_accel"] for r in data]
        gears = sorted(set(r["gear"] for r in data))
        holds = sum(r["hand_brake"] for r in data)
        print(
            f"{stage:9s} {len(data):3d} "
            f"{_mean(speed):5.2f}/{min(speed):5.2f}/{max(speed):5.2f}  "
            f"{_mean(accel):+6.2f}/{min(accel):+6.2f}/{max(accel):+6.2f}  "
            f"{_mean(fd):+6.2f}/{min(fd):+6.2f}/{max(fd):+6.2f}  "
            f"gears={gears} handbrake={holds}"
        )
        if _brake > 0.0:
            for low, high in ((0, 2), (2, 5), (5, 8), (8, 11), (11, 15), (15, 20), (20, 30)):
                band = [
                    r["carla_accel"] for r in data
                    if low <= r["speed"] < high and r["speed"] > 0.2
                ]
                if band:
                    print(
                        f"  speed {low:>2}-{high:<2} m/s: n={len(band):>3} "
                        f"mean a={_mean(band):+6.2f} min={min(band):+6.2f} "
                        f"max={max(band):+6.2f}"
                    )
    return 0 if not collisions else 1


if __name__ == "__main__":
    raise SystemExit(main())
