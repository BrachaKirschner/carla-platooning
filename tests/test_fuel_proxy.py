"""Tests for the proposal's throttle-and-speed-variance proxy."""

from platoon.analysis.fuel_proxy import evaluate_fuel_proxy


def _records(follower_throttle_scale=0.93, follower_speed_scale=0.93):
    rows = []
    for tick in range(20):
        wave = -1.0 if tick % 2 else 1.0
        for index, throttle_scale, speed_scale in (
            (0, 1.0, 1.0),
            (1, follower_throttle_scale, follower_speed_scale),
            (2, follower_throttle_scale, follower_speed_scale),
        ):
            rows.append({
                "sim_time": tick * 0.05,
                "platoon_index": index,
                "throttle": 0.4 + 0.1 * wave * throttle_scale,
                "speed": 20.0 + wave * speed_scale,
                "accel": 0.2 if wave > 0 else -0.2,
                "dt": 0.05,
            })
    return rows


def test_fuel_proxy_compares_each_vehicle_before_averaging():
    # sqrt(0.93) gives a 7% variance reduction because variance scales with the
    # square of amplitude.
    scale = (1.0 - 0.07) ** 0.5
    result = evaluate_fuel_proxy(_records(scale, scale))
    assert result.follower_indices == (1, 2)
    assert abs(result.throttle_variance_reduction_percent - 7.0) < 1e-9
    assert abs(result.speed_variance_reduction_percent - 7.0) < 1e-9
    assert result.passed_original_target is True


def test_fuel_proxy_does_not_pass_an_unexcited_reference():
    rows = [
        {"sim_time": tick * 0.05, "platoon_index": index, "throttle": 0.4,
         "speed": 20.0, "accel": 0.0, "dt": 0.05}
        for tick in range(5) for index in (0, 1)
    ]
    result = evaluate_fuel_proxy(rows)
    assert result.passed_original_target is None
    assert result.throttle_variance_reduction_percent is None


def test_fuel_proxy_reports_a_failed_target_without_clipping_the_result():
    result = evaluate_fuel_proxy(_records(0.5, 1.1))
    assert result.passed_original_target is False
    assert result.throttle_variance_reduction_percent > 10.0
    assert result.speed_variance_reduction_percent < 0.0
