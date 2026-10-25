"""Original-presentation acceptance criteria."""

from platoon.analysis.kpi import evaluate_original_criteria


def _summary(**overrides):
    follower = {
        "mean_abs_gap_error_m": 1.5,
        "peak_abs_gap_error_m": 4.0,
        "peak_abs_accel_ms2": 1.5,
        "peak_abs_jerk_ms3": 0.8,
        "within_band_percent": 99.0,
        "min_ttc_s": 1.5,
    }
    follower.update(overrides)
    return {"per_follower": {"1": follower}, "collisions": []}


def test_original_criteria_pass_only_the_presented_strict_limits():
    result = evaluate_original_criteria(
        _summary(), reaction_time_s=0.299, fuel_proxy_improvement_percent=7.0
    )
    assert all(item["passed"] is True for item in result.values()
               if item["passed"] is not None)


def test_values_on_strict_boundaries_fail():
    result = evaluate_original_criteria(
        _summary(mean_abs_gap_error_m=2.0, peak_abs_accel_ms2=2.0),
        reaction_time_s=0.300,
    )
    assert result["gap_control"]["passed"] is False
    assert result["smoothness"]["passed"] is False
    assert result["reaction_time"]["passed"] is False


def test_unmeasured_criteria_are_not_reported_as_passes():
    result = evaluate_original_criteria(_summary())
    assert result["reaction_time"]["passed"] is None
    assert result["fuel_efficiency_proxy"]["passed"] is None
    assert result["traffic_impact_optional"]["passed"] is None


def test_fuel_target_requires_both_presented_variance_measures():
    passing = evaluate_original_criteria(
        _summary(),
        fuel_throttle_variance_improvement_percent=6.0,
        fuel_speed_variance_improvement_percent=9.0,
    )
    failing = evaluate_original_criteria(
        _summary(),
        fuel_throttle_variance_improvement_percent=7.0,
        fuel_speed_variance_improvement_percent=12.0,
    )
    partial = evaluate_original_criteria(
        _summary(), fuel_throttle_variance_improvement_percent=7.0
    )
    assert passing["fuel_efficiency_proxy"]["passed"] is True
    assert failing["fuel_efficiency_proxy"]["passed"] is False
    assert partial["fuel_efficiency_proxy"]["passed"] is None


def test_raw_jerk_is_used_instead_of_a_filtered_surrogate():
    result = evaluate_original_criteria(_summary(peak_abs_jerk_ms3=1.01))
    assert result["smoothness"]["passed"] is False


def test_collision_or_ttc_boundary_fails_safety():
    at_boundary = evaluate_original_criteria(_summary(min_ttc_s=1.0))
    collision_summary = _summary()
    collision_summary["collisions"] = [1]
    collision = evaluate_original_criteria(collision_summary)
    assert at_boundary["safety"]["passed"] is False
    assert collision["safety"]["passed"] is False
