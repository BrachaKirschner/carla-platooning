"""Relative control-effort proxy for the proposal's fuel-efficiency KPI.

CARLA does not expose a validated fuel-flow or platoon-aerodynamics model.  The
project proposal therefore specified a proxy based on throttle and speed
variation.  This module makes that comparison explicit and reproducible: the
leader is the non-following reference vehicle and the identically modelled
followers are the platooning condition, all measured during the same run.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Iterable, Mapping, Optional, Union

from platoon.telemetry.telemetry import TelemetryRecord

__all__ = ["FuelProxyResult", "evaluate_fuel_proxy"]


def _value(row: Union[TelemetryRecord, Mapping[str, object]], name: str):
    return row.get(name) if isinstance(row, Mapping) else getattr(row, name)


def _variance(values: list[float]) -> float:
    if len(values) < 2:
        return 0.0
    mean = sum(values) / len(values)
    return sum((value - mean) ** 2 for value in values) / len(values)


def _reduction(reference: float, observed: float) -> Optional[float]:
    if reference <= 1e-12:
        return None
    return 100.0 * (reference - observed) / reference


@dataclass(frozen=True)
class FuelProxyResult:
    """Matched reference-versus-platoon proxy result."""

    reference_index: int
    follower_indices: tuple[int, ...]
    sample_count_reference: int
    sample_count_followers: int
    reference_throttle_variance: float
    platoon_throttle_variance: float
    throttle_variance_reduction_percent: Optional[float]
    reference_speed_variance_m2s2: float
    platoon_speed_variance_m2s2: float
    speed_variance_reduction_percent: Optional[float]
    reference_tractive_effort_j_per_kg: float
    platoon_tractive_effort_j_per_kg: float
    tractive_effort_reduction_percent: Optional[float]
    passed_original_target: Optional[bool]
    interpretation: str

    def to_dict(self) -> dict:
        return asdict(self)


def evaluate_fuel_proxy(
    records: Iterable[Union[TelemetryRecord, Mapping[str, object]]],
    *,
    reference_index: int = 0,
    start_time_s: float = 0.0,
    lower_target_percent: float = 5.0,
    upper_target_percent: float = 10.0,
) -> FuelProxyResult:
    """Compare matched leader and follower activity after ``start_time_s``.

    Variances are first computed per vehicle and then averaged across followers;
    pooling samples would add between-vehicle offsets to the variability being
    measured. Positive ``acceleration * speed`` is integrated as a secondary
    tractive-effort proxy. It is reported separately and is not substituted for
    the proposal's stated throttle-and-speed-variance target.
    """
    by_vehicle: dict[int, dict[str, list[float]]] = {}
    effort: dict[int, float] = {}

    for row in records:
        sim_time = _value(row, "sim_time")
        index = _value(row, "platoon_index")
        if sim_time is None or index is None or float(sim_time) < start_time_s:
            continue
        index = int(index)
        samples = by_vehicle.setdefault(index, {"throttle": [], "speed": []})
        throttle = _value(row, "throttle")
        speed = _value(row, "speed")
        accel = _value(row, "accel")
        dt = _value(row, "dt")
        if throttle is not None:
            samples["throttle"].append(float(throttle))
        if speed is not None:
            samples["speed"].append(float(speed))
        if speed is not None and accel is not None and float(accel) > 0.0:
            effort[index] = effort.get(index, 0.0) + (
                float(accel) * float(speed) * float(dt or 0.0)
            )

    reference = by_vehicle.get(reference_index, {"throttle": [], "speed": []})
    followers = tuple(sorted(index for index in by_vehicle if index != reference_index))
    valid_followers = tuple(
        index
        for index in followers
        if len(by_vehicle[index]["throttle"]) >= 2 and len(by_vehicle[index]["speed"]) >= 2
    )

    ref_throttle = _variance(reference["throttle"])
    ref_speed = _variance(reference["speed"])
    follower_throttle = (
        sum(_variance(by_vehicle[i]["throttle"]) for i in valid_followers) / len(valid_followers)
        if valid_followers else 0.0
    )
    follower_speed = (
        sum(_variance(by_vehicle[i]["speed"]) for i in valid_followers) / len(valid_followers)
        if valid_followers else 0.0
    )
    ref_effort = effort.get(reference_index, 0.0)
    follower_effort = (
        sum(effort.get(i, 0.0) for i in valid_followers) / len(valid_followers)
        if valid_followers else 0.0
    )

    throttle_reduction = _reduction(ref_throttle, follower_throttle)
    speed_reduction = _reduction(ref_speed, follower_speed)
    effort_reduction = _reduction(ref_effort, follower_effort)
    measurable = (
        len(reference["throttle"]) >= 2
        and len(reference["speed"]) >= 2
        and bool(valid_followers)
        and throttle_reduction is not None
        and speed_reduction is not None
    )
    passed = (
        lower_target_percent <= throttle_reduction <= upper_target_percent
        and lower_target_percent <= speed_reduction <= upper_target_percent
        if measurable else None
    )

    return FuelProxyResult(
        reference_index=reference_index,
        follower_indices=valid_followers,
        sample_count_reference=min(len(reference["throttle"]), len(reference["speed"])),
        sample_count_followers=sum(
            min(len(by_vehicle[i]["throttle"]), len(by_vehicle[i]["speed"]))
            for i in valid_followers
        ),
        reference_throttle_variance=ref_throttle,
        platoon_throttle_variance=follower_throttle,
        throttle_variance_reduction_percent=throttle_reduction,
        reference_speed_variance_m2s2=ref_speed,
        platoon_speed_variance_m2s2=follower_speed,
        speed_variance_reduction_percent=speed_reduction,
        reference_tractive_effort_j_per_kg=ref_effort,
        platoon_tractive_effort_j_per_kg=follower_effort,
        tractive_effort_reduction_percent=effort_reduction,
        passed_original_target=passed,
        interpretation=(
            "Relative control-effort proxy only; CARLA does not model validated fuel "
            "flow or aerodynamic drafting between platoon vehicles."
        ),
    )
