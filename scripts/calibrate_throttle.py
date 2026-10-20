#!/usr/bin/env python3
"""Fit the longitudinal inverse model to the actual vehicle.

The mapper's feedforward inverts a five-coefficient model of the vehicle's
longitudinal response. The schema ships order-of-magnitude defaults, which are
deliberately not assumed correct: a mismatched model leaves the residual inner
loop doing work it should not have to, and shows up as transient overshoot on
every aggressive demand.

This script measures the real response and fits the coefficients.

Procedure
---------
1. **Coast.** Accelerate to top speed, release both pedals, and record
   ``a(v)`` while the vehicle decelerates. Least-squares fit of
   ``-a = roll_c0 + drag_c2 * v^2`` gives the resistance terms.
2. **Throttle.** From rest, hold full throttle and record ``a(v)`` across the
   whole speed range in a single pass. Subtracting the fitted coast term gives
   the tractive contribution, from which ``a_max_0`` (the low-speed, torque
   limited plateau) and ``specific_power`` (the high-speed, power limited
   branch) are fitted on their respective regions.
3. **Brake.** From top speed, apply several brake levels and fit
   ``brake_authority`` from ``(a_coast - a) / brake``.

The fit is validated by predicting the held-out intermediate throttle levels
and reporting the RMS residual, so a bad fit is visible rather than silent.

Usage:
    python scripts/calibrate_throttle.py --offline --out calibration/offline.json
    python scripts/calibrate_throttle.py --out calibration/firetruck.json
"""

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

from platoon.config.manager import ConfigManager                     # noqa: E402
from platoon.control.mapper import LongitudinalModel                 # noqa: E402
from platoon.core.exceptions import PlatoonError                     # noqa: E402
from platoon.core.types import ControlCommand                        # noqa: E402
from platoon.simulation.simulation_manager import SimulationManager  # noqa: E402

GREEN, RED, YELLOW, BOLD, DIM, RESET = (
    "\033[32m", "\033[31m", "\033[33m", "\033[1m", "\033[2m", "\033[0m"
)

Sample = Tuple[float, float, float, float]   # (speed, accel, throttle, brake)


def _offline_context():
    sys.path.insert(0, str(_ROOT / "tests"))
    from fakes import fake_carla

    from platoon.simulation.carla_api import using_carla_module

    return using_carla_module(fake_carla)


def _collect(sim, throttle: float, brake: float, ticks: int,
             settle: int, min_speed: float = 0.0) -> List[Sample]:
    """Hold a pedal pair and record ``(v, a)`` samples.

    The first ``settle`` ticks are discarded: the drivetrain takes several
    steps to reach the commanded operating point, and including that transient
    would bias the fit towards the transition rather than the steady response.
    """
    command = ControlCommand(throttle=throttle, brake=brake)
    samples: List[Sample] = []
    vehicle = sim.leader
    for i in range(ticks):
        snapshot = sim.tick()
        vehicle.apply_control(command)
        state = vehicle.get_ground_truth(snapshot.sim_time)
        if i >= settle and state.speed >= min_speed:
            samples.append((state.speed, state.accel, throttle, brake))
        if brake > 0.0 and state.speed < 0.5:
            break
    return samples


def _bin_by_speed(
    speeds: np.ndarray, values: np.ndarray, bins: int = 40
) -> Tuple[np.ndarray, np.ndarray]:
    """Average ``values`` into uniform speed bins.

    Essential, not cosmetic. The sweep is sampled in *time*, and a vehicle
    spends far longer near its top speed (where acceleration is small) than at
    low speed. Fitting the raw samples therefore weights the high-speed tail by
    an order of magnitude more than the torque-limited region, and the
    low-speed plateau -- the very coefficient being fitted -- is drowned out.
    Binning by speed restores uniform weighting across the operating range and
    incidentally averages out measurement noise.
    """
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
    design = np.column_stack([np.ones_like(speeds), speeds**2])
    (c0, c2), *_ = np.linalg.lstsq(design, decel, rcond=None)
    return float(max(c0, 0.0)), float(max(c2, 0.0))


def _fit_traction(
    samples: Sequence[Sample], roll_c0: float, drag_c2: float
) -> Tuple[float, float]:
    """Jointly fit ``a_open(v) = min(a_max_0, specific_power / v)``.

    The two coefficients are coupled through the crossover speed
    ``v_c = specific_power / a_max_0``, so they cannot be fitted
    independently. A coarse-to-fine grid search over both is used rather than
    a gradient method: the objective is non-smooth at the crossover, which is
    exactly where a gradient method stalls, and the parameter space is small
    enough that exhaustive search is both fast and guaranteed to find the
    global optimum.
    """
    speeds = np.array([s[0] for s in samples])
    accel = np.array([s[1] for s in samples])
    # Full-throttle NET acceleration minus the (negative) resistance leaves the
    # drivetrain's tractive contribution, which is what the two coefficients
    # describe.
    tractive = accel + roll_c0 + drag_c2 * speeds**2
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
) -> float:
    """``brake_authority = mean((a_coast - a) / brake)``."""
    values, speeds = [], []
    for speed, accel, _throttle, brake in samples:
        if brake <= 0.05:
            continue
        coast = -(roll_c0 + drag_c2 * speed * speed)
        values.append((coast - accel) / brake)
        speeds.append(speed)
    if not values:
        return 6.0
    _centres, binned = _bin_by_speed(np.array(speeds), np.array(values), bins=20)
    return float(np.mean(binned))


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
        "simulation.max_ticks=20000",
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

    with context:
        try:
            with SimulationManager(manager) as sim:
                # Only the lead vehicle is exercised; the second is spawned
                # because the platoon schema requires >= 2 and is left parked.
                print(f"{DIM}  stage 1/4  full throttle 0 -> top speed{RESET}")
                throttle_samples = _collect(sim, 1.0, 0.0, ticks=1200, settle=10)

                print(f"{DIM}  stage 2/4  coast down{RESET}")
                coast_samples = _collect(sim, 0.0, 0.0, ticks=900, settle=10, min_speed=2.0)

                print(f"{DIM}  stage 3/4  intermediate throttle (held out){RESET}")
                for level in (0.25, 0.50, 0.75):
                    _collect(sim, 0.0, 0.6, ticks=200, settle=0)      # slow down
                    holdout += _collect(sim, level, 0.0, ticks=400, settle=15)

                print(f"{DIM}  stage 4/4  brake levels{RESET}")
                for level in (0.2, 0.4, 0.8):
                    _collect(sim, 1.0, 0.0, ticks=500, settle=0)      # speed up
                    brake_samples += _collect(sim, 0.0, level, ticks=200, settle=8)
        except PlatoonError as exc:
            print(f"\n{RED}calibration run failed:{RESET} {type(exc).__name__}: {exc}")
            return 1

    if len(coast_samples) < 20 or len(throttle_samples) < 20:
        print(f"{RED}insufficient samples "
              f"(coast={len(coast_samples)}, throttle={len(throttle_samples)}){RESET}")
        return 1

    roll_c0, drag_c2 = _fit_coast(coast_samples)
    a_max_0, specific_power = _fit_traction(throttle_samples, roll_c0, drag_c2)
    brake_authority = _fit_brake(brake_samples, roll_c0, drag_c2)

    model = LongitudinalModel(
        a_max_0=round(a_max_0, 4),
        specific_power=round(specific_power, 4),
        roll_c0=round(roll_c0, 5),
        drag_c2=round(drag_c2, 7),
        brake_authority=round(brake_authority, 4),
    )

    # --- validation on the held-out intermediate throttle levels ------------ #
    default = LongitudinalModel.from_config(manager.config.control.mapper)

    def rms(candidate: LongitudinalModel, samples: Sequence[Sample]) -> float:
        if not samples:
            return float("nan")
        errors = [
            candidate.accel_for(t, b, v) - a for v, a, t, b in samples
        ]
        return float(np.sqrt(np.mean(np.square(errors))))

    fitted_rms = rms(model, holdout)
    default_rms = rms(default, holdout)

    print(f"\n{BOLD}fitted coefficients{RESET}\n")
    print(f"  {'':<20s} {'default':>10s} {'fitted':>10s}")
    for name in ("a_max_0", "specific_power", "roll_c0", "drag_c2", "brake_authority"):
        print(f"  {name:<20s} {getattr(default, name):>10.4f} "
              f"{getattr(model, name):>10.4f}")

    print(f"\n{BOLD}validation{RESET}  {DIM}held-out throttle levels "
          f"0.25 / 0.50 / 0.75, n={len(holdout)}{RESET}\n")
    print(f"  default model RMS error   {default_rms:7.4f} m/s^2")
    print(f"  fitted  model RMS error   {fitted_rms:7.4f} m/s^2")
    if fitted_rms < default_rms:
        factor = default_rms / max(fitted_rms, 1e-9)
        print(f"  {GREEN}improvement: {factor:.1f}x lower prediction error{RESET}")
    else:
        print(f"  {YELLOW}no improvement -- the defaults already matched this "
              f"vehicle, or the sweep did not cover its operating range{RESET}")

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
