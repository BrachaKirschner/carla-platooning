#!/usr/bin/env python3
"""Fit the longitudinal inverse model to the actual vehicle."""

from __future__ import annotations

import argparse
import sys
from contextlib import nullcontext
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import numpy as np

_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_ROOT / "src"))

from platoon.config.manager import ConfigManager  # noqa: E402
from platoon.control.lateral import PurePursuitController  # noqa: E402
from platoon.control.mapper import LongitudinalModel  # noqa: E402
from platoon.control.path import LaneCentrePath  # noqa: E402
from platoon.core.exceptions import PlatoonError  # noqa: E402
from platoon.core.types import ControlCommand  # noqa: E402
from platoon.simulation.simulation_manager import SimulationManager  # noqa: E402

GREEN, RED, YELLOW, BOLD, DIM, RESET = (
    "\033[32m", "\033[31m", "\033[33m", "\033[1m", "\033[2m", "\033[0m"
)

Sample = Tuple[float, float, float, float]  # (speed, accel, throttle, brake)


def _offline_context():
    sys.path.insert(0, str(_ROOT / "tests"))
    from fakes import fake_carla

    from platoon.simulation.carla_api import using_carla_module

    return using_carla_module(fake_carla)


def _collect(sim, throttle: float, brake: float, ticks: int,
             settle: int, lateral_config, dt: float,
             min_speed: float = 0.0) -> List[Sample]:
    """Hold a pedal pair and record ``(v, a)`` samples.

    The first ``settle`` ticks are discarded: the drivetrain takes several
    steps to reach the commanded operating point, and including that transient
    would bias the fit towards the transition rather than the steady response.
    """
    samples: List[Sample] = []
    vehicle = sim.leader
    # Each manoeuvre receives a fresh route anchored at its current position.
    # A calibration run covers several kilometres around Town04; the former
    # heading-only correction ignored lateral displacement and eventually put
    # the truck into a barrier.  Those impact/departure accelerations produced
    # an impossible 3 m/s^2 rolling-resistance fit.  Use the same validated
    # lane-centre path and Pure Pursuit controller as the experiment itself.
    path = LaneCentrePath(sim.world.get_map(), lateral_config, horizon_m=800.0)
    lateral = PurePursuitController(lateral_config)
    for i in range(ticks):
        ego = vehicle.get_ground_truth(sim.clock.sim_time)
        steer = lateral.compute(ego, path, dt)
        command = ControlCommand(
            throttle=throttle, brake=brake, steer=steer
        )
        # CARLA applies this command during the following fixed step.  Reading
        # the state before the tick pairs the sample with the previous pedal
        # command and can turn a transition impulse into a calibration point.
        vehicle.apply_control(command)
        snapshot = sim.tick()
        state = vehicle.get_ground_truth(snapshot.sim_time)
        on_route = (
                lateral.diagnostics.path_available
                and abs(lateral.diagnostics.cross_track_error) <= 1.5
        )
        # Reject collision/gear impulses from the model fit while retaining
        # genuine low-speed brake nonlinearity for the brake-specific fitter.
        plausible = (
            -20.0 <= state.accel <= 1.0
            if brake > 0.0
            else -2.0 <= state.accel <= 6.0
        )
        if (i >= settle and state.speed >= min_speed
                and on_route and plausible):
            samples.append((state.speed, state.accel, throttle, brake))
        if brake > 0.0 and i >= settle and state.speed < 0.5:
            break
    return samples


def _bin_by_speed(
        speeds: np.ndarray, values: np.ndarray, bins: int = 40
) -> Tuple[np.ndarray, np.ndarray]:
    """Average ``values`` into uniform speed bins."""
    lo, hi = float(np.min(speeds)), float(np.max(speeds))
    if hi - lo < 1e-6:
        return speeds, values
    edges = np.linspace(lo, hi, bins + 1)
    index = np.clip(np.digitize(speeds, edges) - 1, 0, bins - 1)
    centres, means = [], []
    for b in range(bins):
        mask = index == b
        if np.any(mask):
            centres.append(float(np.mean(speeds[mask])))
            means.append(float(np.mean(values[mask])))
    return np.array(centres), np.array(means)


def _fit_coast(samples: Sequence[Sample]) -> Tuple[float, float]:
    """Least squares of ``-a = c0 + c2 * v^2`` on speed-binned data."""
    speeds = np.array([s[0] for s in samples])
    decel = np.array([-s[1] for s in samples])
    speeds, decel = _bin_by_speed(speeds, decel)
    design = np.column_stack([np.ones_like(speeds), speeds ** 2])
    (c0, c2), *_ = np.linalg.lstsq(design, decel, rcond=None)
    return float(max(c0, 0.0)), float(max(c2, 0.0))


def _fit_traction(
        samples: Sequence[Sample], roll_c0: float, drag_c2: float
) -> Tuple[float, float]:
    """Jointly fit ``a_open(v) = min(a_max_0, specific_power / v)``."""
    speeds = np.array([s[0] for s in samples])
    accel = np.array([s[1] for s in samples])
    # Full-throttle NET acceleration minus the (negative) resistance leaves the
    # drivetrain's tractive contribution, which is what the two coefficients
    # describe.
    tractive = accel + roll_c0 + drag_c2 * speeds ** 2
    speeds, tractive = _bin_by_speed(speeds, tractive)

    peak = float(np.max(tractive))
    # specific_power = a*v on the power-limited branch; the top-speed samples
    # bound it from below.
    power_estimate = float(np.max(tractive * speeds))

    a_lo, a_hi = 0.5 * peak, 1.5 * peak  # noqa: E501
    p_lo, p_hi = 0.2 * power_estimate, 2.0 * power_estimate
    best_a, best_p = peak, power_estimate

    for _ in range(4):  # coarse to fine
        a_grid = np.linspace(a_lo, a_hi, 60)
        p_grid = np.linspace(p_lo, p_hi, 60)
        predicted = np.minimum(
            a_grid[:, None, None],
            p_grid[None, :, None] / np.maximum(speeds[None, None, :], 0.5),
        )
        residual = np.sum((predicted - tractive[None, None, :]) ** 2, axis=2)
        ia, ip = np.unravel_index(int(np.argmin(residual)), residual.shape)
        best_a, best_p = float(a_grid[ia]), float(p_grid[ip])
        da, dp = a_grid[1] - a_grid[0], p_grid[1] - p_grid[0]
        a_lo, a_hi = best_a - 2 * da, best_a + 2 * da
        p_lo, p_hi = best_p - 2 * dp, best_p + 2 * dp

    return float(max(best_a, 0.1)), float(max(best_p, 1.0))


def _fit_brake(
        samples: Sequence[Sample], roll_c0: float, drag_c2: float
) -> Tuple[float, float]:
    """Fit brake authority and the pedal response curve together."""
    cleaned = []
    for speed, accel, _throttle, brake in samples:
        if brake <= 0.05:
            continue
        coast = -(roll_c0 + drag_c2 * speed * speed)
        effort = coast - accel
        if 0.0 < effort <= 20.0 and -20.0 <= accel <= 5.0:
            cleaned.append((speed, effort, brake))
    if not cleaned:
        raise ValueError("no physically plausible brake samples")

    best = (float("inf"), 1.0, 1.0)
    for exponent in np.linspace(0.3, 3.0, 136):
        authorities = [effort / pedal ** exponent for _speed, effort, pedal in cleaned]
        authority = float(np.median(authorities))
        error = float(np.mean([
            (authority * pedal ** exponent - effort) ** 2
            for _speed, effort, pedal in cleaned
        ]))
        if error < best[0]:
            best = error, authority, float(exponent)
    _error, authority, exponent = best
    if not 0.5 <= authority <= 20.0:
        raise ValueError(f"fitted brake authority is implausible: {authority:.3f}")
    return authority, exponent


def _fit_throttle_exponent(
        samples: Sequence[Sample], model: LongitudinalModel
) -> float:
    """Fit the non-linear throttle response at intermediate pedal levels."""
    observations = []
    for speed, accel, throttle, _brake in samples:
        if not 0.05 < throttle < 0.95:
            continue
        tractive = model.tractive_max(speed)
        fraction = (accel - model.accel_coast(speed)) / max(tractive, 1e-6)
        if 0.01 < fraction < 1.5:
            observations.append((throttle, fraction))
    if not observations:
        raise ValueError("no physically plausible intermediate-throttle samples")
    candidates = np.linspace(0.3, 3.0, 136)
    return float(min(candidates, key=lambda exponent: np.mean([
        (pedal ** exponent - fraction) ** 2
        for pedal, fraction in observations
    ])))


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Fit the longitudinal inverse model")
    parser.add_argument("--config", default=str(_ROOT / "configs" / "default.yaml"))
    parser.add_argument("--out", default=str(_ROOT / "calibration" / "vehicle.json"))
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--set", dest="overrides", action="append", default=[])
    args = parser.parse_args(argv)

    overrides = list(args.overrides) + [
        "logging.console_level=CRITICAL",
        "experiment.name=throttle_calibration",
        # A long single run: the sweep is a sequence of manoeuvres, not
        # separate simulations, so the vehicle state carries across stages.
        "simulation.max_ticks=5000",
        "platoon.size=2",
        "platoon.initial_speed_kmh=0.0",
        "control.safety_monitor=passthrough",
    ]
    try:
        manager = ConfigManager.load(args.config, set_args=overrides)
    except PlatoonError as exc:
        print(f"{RED}configuration error:{RESET} {exc}")
        return 2

    print(f"\n{BOLD}Longitudinal model calibration{RESET}")
    if args.offline:
        print(f"{YELLOW}offline vehicle model -- the fitted coefficients describe "
              f"the stand-in, not CARLA{RESET}")
    print(f"{DIM}{'=' * 70}{RESET}\n")

    context = _offline_context() if args.offline else nullcontext()
    coast_samples: List[Sample] = []
    throttle_samples: List[Sample] = []
    brake_samples: List[Sample] = []
    holdout: List[Sample] = []
    pedal_fit: List[Sample] = []
    brake_holdout: List[Sample] = []

    with context:
        try:
            with SimulationManager(manager) as sim:
                # Only the lead vehicle is exercised; the second is spawned
                # because the platoon schema requires >= 2 and is left parked.
                print(f"{DIM}  stage 1/4  full throttle 0 -> top speed{RESET}")
                lateral_cfg = manager.config.control.lateral
                dt = manager.config.simulation.fixed_delta_seconds
                throttle_samples = _collect(
                    sim, 1.0, 0.0, ticks=400, settle=10,
                    lateral_config=lateral_cfg, dt=dt,
                )

                print(f"{DIM}  stage 2/4  coast down{RESET}")
                coast_samples = _collect(
                    sim, 0.0, 0.0, ticks=400, settle=10,
                    lateral_config=lateral_cfg, dt=dt, min_speed=2.0,
                )

                print(f"{DIM}  stage 3/4  intermediate throttle (held out){RESET}")
                for level in (0.25, 0.50, 0.75):
                    _collect(
                        sim, 0.0, 0.6, ticks=80, settle=0,
                        lateral_config=lateral_cfg, dt=dt,
                    )  # slow down
                    samples = _collect(
                        sim, level, 0.0, ticks=200, settle=15,
                        lateral_config=lateral_cfg, dt=dt,
                    )
                    pedal_fit += [sample for i, sample in enumerate(samples) if i % 5]
                    holdout += [sample for i, sample in enumerate(samples) if i % 5 == 0]

                print(f"{DIM}  stage 4/4  brake levels{RESET}")
                for level in (0.2, 0.4, 0.8):
                    _collect(
                        sim, 1.0, 0.0, ticks=250, settle=0,
                        lateral_config=lateral_cfg, dt=dt,
                    )  # speed up
                    samples = _collect(
                        sim, 0.0, level, ticks=100, settle=8,
                        lateral_config=lateral_cfg, dt=dt,
                    )
                    brake_samples += [sample for i, sample in enumerate(samples) if i % 5]
                    brake_holdout += [
                        sample for i, sample in enumerate(samples) if i % 5 == 0
                    ]
        except PlatoonError as exc:
            print(f"\n{RED}calibration run failed:{RESET} {type(exc).__name__}: {exc}")
            return 1

    if len(coast_samples) < 20 or len(throttle_samples) < 20:
        print(f"{RED}insufficient samples "
              f"(coast={len(coast_samples)}, throttle={len(throttle_samples)}){RESET}")
        return 1

    roll_c0, drag_c2 = _fit_coast(coast_samples)
    a_max_0, specific_power = _fit_traction(throttle_samples, roll_c0, drag_c2)
    try:
        linear_model = LongitudinalModel(
            a_max_0=a_max_0,
            specific_power=specific_power,
            roll_c0=roll_c0,
            drag_c2=drag_c2,
        )
        throttle_exponent = _fit_throttle_exponent(pedal_fit, linear_model)
        brake_authority, brake_exponent = _fit_brake(
            brake_samples, roll_c0, drag_c2
        )
    except ValueError as exc:
        print(f"{RED}calibration rejected:{RESET} {exc}")
        return 1

    model = LongitudinalModel(
        a_max_0=round(a_max_0, 4),
        specific_power=round(specific_power, 4),
        roll_c0=round(roll_c0, 5),
        drag_c2=round(drag_c2, 7),
        brake_authority=round(brake_authority, 4),
        throttle_exponent=round(throttle_exponent, 4),
        brake_exponent=round(brake_exponent, 4),
    )

    # validation on the held-out intermediate throttle levels
    default = LongitudinalModel.from_config(manager.config.control.mapper)

    def rms(candidate: LongitudinalModel, samples: Sequence[Sample]) -> float:
        if not samples:
            return float("nan")
        errors = [
            candidate.accel_for(t, b, v) - a for v, a, t, b in samples
        ]
        return float(np.sqrt(np.mean(np.square(errors))))

    validation = holdout + brake_holdout
    fitted_rms = rms(model, validation)
    default_rms = rms(default, validation)

    print(f"\n{BOLD}fitted coefficients{RESET}\n")
    print(f"  {'':<20s} {'default':>10s} {'fitted':>10s}")
    for name in (
            "a_max_0", "specific_power", "roll_c0", "drag_c2",
            "brake_authority", "throttle_exponent", "brake_exponent",
    ):
        print(f"  {name:<20s} {getattr(default, name):>10.4f} "
              f"{getattr(model, name):>10.4f}")

    print(f"\n{BOLD}validation{RESET}  {DIM}held-out samples from every "
          f"intermediate pedal level, n={len(validation)}{RESET}\n")
    print(f"  default model RMS error   {default_rms:7.4f} m/s^2")
    print(f"  fitted  model RMS error   {fitted_rms:7.4f} m/s^2")
    if fitted_rms < default_rms:
        factor = default_rms / max(fitted_rms, 1e-9)
        print(f"  {GREEN}improvement: {factor:.1f}x lower prediction error{RESET}")
    else:
        print(f"  {YELLOW}no improvement -- the defaults already matched this "
              f"vehicle, or the sweep did not cover its operating range{RESET}")
        print(f"  {RED}calibration rejected; no file was written{RESET}")
        return 1

    path = model.save(
        Path(args.out),
        metadata={
            "created": datetime.now(timezone.utc).isoformat(),
            "offline": args.offline,
            "blueprint": manager.config.platoon.leader_blueprint,
            "map": manager.config.carla.map_name,
            "samples": {
                "coast": len(coast_samples),
                "throttle": len(throttle_samples),
                "brake": len(brake_samples),
                "holdout": len(holdout),
                "brake_holdout": len(brake_holdout),
            },
            "validation_rms_ms2": round(fitted_rms, 5),
            "default_rms_ms2": round(default_rms, 5),
        },
    )
    print(f"\n{GREEN}{BOLD}written:{RESET} {path}")
    print(f"{DIM}  use it with: --set control.mapper.calibration_path={path}{RESET}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
