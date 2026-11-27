"""Shared acceptance thresholds.

Defined once so the scripts cannot drift apart. A criterion duplicated across
five scripts is a criterion that will eventually mean five different things.
"""

from __future__ import annotations

import math
from typing import Any, Mapping, Optional

# Thresholds copied from the original project-design presentation.  Keep the
# strict inequalities strict: a measured value exactly on a limit does not
# pass a criterion written as "<" or ">".
MAX_MEAN_ABS_GAP_ERROR_M = 2.0
MAX_PEAK_ABS_GAP_ERROR_M = 5.0
MAX_REACTION_TIME_S = 0.300
MIN_FUEL_PROXY_IMPROVEMENT_PERCENT = 5.0
MAX_FUEL_PROXY_IMPROVEMENT_PERCENT = 10.0
MAX_ABS_ACCEL_MS2 = 2.0
MAX_ABS_JERK_MS3 = 1.0
MIN_WITHIN_TARGET_BAND_PERCENT = 98.0

#: Minimum bumper-to-bumper clearance for a run to count as collision-free, metres. A
#: merely positive gap is not a safety result: a live cut-in run passed the "no
#: collisions" criterion with a minimum gap of 0.39 m and a worst time to collision of
#: 0.04 s, which is a near-miss reported as a success.
MIN_SAFE_CLEARANCE_M = 1.0

#: Minimum time to collision during normal operation, seconds. Taken from the
#: project brief. Emergency braking is evaluated separately, because safety may
#: require violating a comfort-derived margin.
MIN_SAFE_TTC_S = 1.0


def evaluate_original_criteria(
    summary: Mapping[str, Any],
    *,
    reaction_time_s: Optional[float] = None,
    fuel_proxy_improvement_percent: Optional[float] = None,
    fuel_throttle_variance_improvement_percent: Optional[float] = None,
    fuel_speed_variance_improvement_percent: Optional[float] = None,
) -> dict[str, dict[str, Any]]:
    """Evaluate the proposal's KPIs without substituting easier thresholds.

    ``None`` means that this run did not measure that criterion.  This is
    intentionally different from a pass: steady cruise cannot provide braking
    reaction time, and a single platoon run cannot provide a solo comparison.
    Jerk uses the raw physical acceleration derivative stored in telemetry;
    the separately reported band-limited comfort value is useful diagnostics
    but is not silently substituted for the presentation's plain ``jerk``.
    """
    followers = list(summary.get("per_follower", {}).values())
    have_followers = bool(followers)

    def metric_or(value: Any, fallback: float) -> float:
        return float(value) if value is not None else fallback

    def reported(value: float) -> Optional[float]:
        return value if math.isfinite(value) else None

    max_mean_gap = max(
        (metric_or(s.get("mean_abs_gap_error_m"), float("inf")) for s in followers),
        default=float("inf"),
    )
    max_peak_gap = max(
        (metric_or(s.get("peak_abs_gap_error_m"), float("inf")) for s in followers),
        default=float("inf"),
    )
    max_accel = max(
        (metric_or(s.get("peak_abs_accel_ms2"), float("inf")) for s in followers),
        default=float("inf"),
    )
    max_jerk = max(
        (metric_or(s.get("peak_abs_jerk_ms3"), float("inf")) for s in followers),
        default=float("inf"),
    )
    min_stability = min(
        (metric_or(s.get("within_band_percent"), float("-inf")) for s in followers),
        default=float("-inf"),
    )
    finite_ttc = [float(s["min_ttc_s"]) for s in followers if s.get("min_ttc_s") is not None]
    min_ttc = min(finite_ttc, default=None)
    collisions = list(summary.get("collisions", []))

    separate_fuel_metrics = (
        fuel_throttle_variance_improvement_percent is not None
        and fuel_speed_variance_improvement_percent is not None
    )
    if separate_fuel_metrics:
        fuel_passed = (
            MIN_FUEL_PROXY_IMPROVEMENT_PERCENT
            <= fuel_throttle_variance_improvement_percent
            <= MAX_FUEL_PROXY_IMPROVEMENT_PERCENT
            and MIN_FUEL_PROXY_IMPROVEMENT_PERCENT
            <= fuel_speed_variance_improvement_percent
            <= MAX_FUEL_PROXY_IMPROVEMENT_PERCENT
        )
    elif fuel_proxy_improvement_percent is not None:
        # Retained for compatibility with older stored analyses that reported
        # one pre-combined value.
        fuel_passed = (
            MIN_FUEL_PROXY_IMPROVEMENT_PERCENT
            <= fuel_proxy_improvement_percent
            <= MAX_FUEL_PROXY_IMPROVEMENT_PERCENT
        )
    else:
        fuel_passed = None

    return {
        "gap_control": {
            "passed": have_followers
            and max_mean_gap < MAX_MEAN_ABS_GAP_ERROR_M
            and max_peak_gap < MAX_PEAK_ABS_GAP_ERROR_M,
            "observed_max_mean_abs_error_m": reported(max_mean_gap),
            "observed_max_peak_abs_error_m": reported(max_peak_gap),
            "criteria": "mean absolute error < 2 m and peak absolute error < 5 m",
        },
        "reaction_time": {
            "passed": None if reaction_time_s is None else reaction_time_s < MAX_REACTION_TIME_S,
            "observed_s": reaction_time_s,
            "criterion": "< 0.300 s in braking events",
        },
        "fuel_efficiency_proxy": {
            "passed": fuel_passed,
            "observed_improvement_percent": fuel_proxy_improvement_percent,
            "observed_throttle_variance_improvement_percent": (
                fuel_throttle_variance_improvement_percent
            ),
            "observed_speed_variance_improvement_percent": (
                fuel_speed_variance_improvement_percent
            ),
            "criterion": "5-10% lower throttle/speed variation than solo drive",
        },
        "smoothness": {
            "passed": have_followers
            and max_accel < MAX_ABS_ACCEL_MS2
            and max_jerk < MAX_ABS_JERK_MS3,
            "observed_max_abs_accel_ms2": reported(max_accel),
            "observed_max_abs_raw_jerk_ms3": reported(max_jerk),
            "criteria": "absolute acceleration < 2 m/s^2 and absolute raw jerk < 1 m/s^3",
        },
        "safety": {
            "passed": have_followers
            and not collisions
            and (min_ttc is None or min_ttc > MIN_SAFE_TTC_S),
            "collisions": collisions,
            "observed_min_ttc_s": min_ttc,
            "criteria": "zero collisions and TTC always > 1 s",
        },
        "platoon_stability": {
            "passed": have_followers and min_stability >= MIN_WITHIN_TARGET_BAND_PERCENT,
            "observed_min_within_10m_percent": reported(min_stability),
            "criterion": "each follower within 10 m of target gap >= 98% of scored time",
        },
        "traffic_impact_optional": {
            "passed": None,
            "reason": "not measured unless a scenario supplies ambient-traffic evidence",
        },
    }


__all__ = [
    "MAX_MEAN_ABS_GAP_ERROR_M",
    "MAX_PEAK_ABS_GAP_ERROR_M",
    "MAX_REACTION_TIME_S",
    "MIN_FUEL_PROXY_IMPROVEMENT_PERCENT",
    "MAX_FUEL_PROXY_IMPROVEMENT_PERCENT",
    "MAX_ABS_ACCEL_MS2",
    "MAX_ABS_JERK_MS3",
    "MIN_WITHIN_TARGET_BAND_PERCENT",
    "MIN_SAFE_CLEARANCE_M",
    "MIN_SAFE_TTC_S",
    "evaluate_original_criteria",
]
