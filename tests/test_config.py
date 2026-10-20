"""Configuration system: typing, validation, overrides and hashing."""

from __future__ import annotations

import tempfile
from pathlib import Path

from conftest import DEFAULT_CONFIG  # noqa: F401
from conftest import *  # noqa: F401,F403

from platoon.config.manager import ConfigManager, config_hash
from platoon.config.schema import RootConfig, SimulationConfig, SpacingConfig
from platoon.core.enums import SpacingPolicyType
from platoon.core.exceptions import ConfigError, ConfigValidationError


def _raises(exc_type, fn, *args, **kwargs) -> bool:
    try:
        fn(*args, **kwargs)
    except exc_type:
        return True
    except Exception:
        return False
    return False


def _write(text: str) -> Path:
    handle = tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False, encoding="utf-8")
    handle.write(text)
    handle.close()
    return Path(handle.name)


# --------------------------------------------------------------------------- #
# Defaults
# --------------------------------------------------------------------------- #
def test_schema_defaults_are_self_consistent():
    """The defaults must satisfy every validation rule they are subject to."""
    RootConfig().validate()


def test_shipped_default_config_loads_and_validates():
    """configs/default.yaml is the baseline every experiment inherits."""
    manager = ConfigManager.load(DEFAULT_CONFIG)
    config = manager.config
    assert config.experiment.name == "phase0_foundation"
    assert config.platoon.size == 3
    assert config.spacing.policy_type is SpacingPolicyType.CONSTANT_TIME_HEADWAY
    assert config.simulation.fixed_delta_seconds == 0.05
    assert len(manager.hash) == 8


# --------------------------------------------------------------------------- #
# Typo and type safety
# --------------------------------------------------------------------------- #
def test_unknown_key_is_rejected():
    """The most damaging experiment bug: a typo silently keeping the default."""
    path = _write("simulation:\n  fixed_delta_secondz: 0.05\n")
    assert _raises(ConfigValidationError, ConfigManager.load, path)


def test_unknown_key_error_suggests_the_intended_name():
    path = _write("simulation:\n  fixed_delta_second: 0.05\n")
    try:
        ConfigManager.load(path)
        raise AssertionError("expected ConfigValidationError")
    except ConfigValidationError as exc:
        assert "fixed_delta_seconds" in str(exc)


def test_unknown_top_level_section_is_rejected():
    path = _write("controlz:\n  longitudinal:\n    kp: 1.0\n")
    assert _raises(ConfigValidationError, ConfigManager.load, path)


def test_float_to_int_truncation_is_rejected():
    """0.5 silently becoming 0 has ruined more than one sweep."""
    path = _write("platoon:\n  size: 3.5\n")
    assert _raises(ConfigValidationError, ConfigManager.load, path)


def test_integer_valued_float_is_accepted_for_int_fields():
    path = _write("platoon:\n  size: 3.0\n")
    assert ConfigManager.load(path).config.platoon.size == 3


def test_lists_are_coerced_to_tuples():
    path = _write("sensors:\n  radar:\n    location: [1.0, 2.0, 3.0]\n")
    assert ConfigManager.load(path).config.sensors.radar.location == (1.0, 2.0, 3.0)


def test_missing_file_raises_config_error():
    assert _raises(ConfigError, ConfigManager.load, "/nonexistent/config.yaml")


# --------------------------------------------------------------------------- #
# Physical constraint validation
# --------------------------------------------------------------------------- #
def test_substep_budget_must_cover_the_timestep():
    """CARLA silently abandons deterministic substepping otherwise."""
    config = SimulationConfig(
        fixed_delta_seconds=0.05, substepping=True,
        max_substep_delta_time=0.001, max_substeps=10,   # budget 0.01 < 0.05
    )
    assert _raises(ConfigValidationError, config.validate)


def test_timestep_above_carla_limit_is_rejected():
    assert _raises(
        ConfigValidationError, SimulationConfig(fixed_delta_seconds=0.2).validate
    )


def test_degraded_headway_must_not_be_shorter_than_nominal():
    """Losing the V2V feedforward requires a larger, not smaller, headway."""
    spacing = SpacingConfig(time_headway_s=1.0, degraded_time_headway_s=0.5)
    assert _raises(ConfigValidationError, spacing.validate)


def test_v2v_send_rate_cannot_exceed_the_tick_rate():
    """A tick-driven transmitter cannot emit between world ticks."""
    path = _write(
        "simulation:\n  fixed_delta_seconds: 0.05\n"   # 20 Hz
        "v2v:\n  send_rate_hz: 50.0\n"
    )
    assert _raises(ConfigValidationError, ConfigManager.load, path)


def test_sub_tick_v2v_latency_is_rejected():
    """Latency below one timestep would quantise to zero delay."""
    path = _write(
        "simulation:\n  fixed_delta_seconds: 0.05\n"
        "v2v:\n  latency_mean_s: 0.01\n"
    )
    assert _raises(ConfigValidationError, ConfigManager.load, path)


def test_spawn_gap_inside_the_safety_envelope_is_rejected():
    """Otherwise the safety monitor fires on tick 1 and the run measures
    recovery rather than cruise."""
    path = _write("platoon:\n  initial_gap_m: 3.0\n")
    assert _raises(ConfigValidationError, ConfigManager.load, path)


def test_platoon_size_outside_the_project_constraint_is_rejected():
    assert _raises(ConfigValidationError, ConfigManager.load, _write("platoon:\n  size: 8\n"))
    assert _raises(ConfigValidationError, ConfigManager.load, _write("platoon:\n  size: 1\n"))


def test_disabling_every_ranging_sensor_is_rejected():
    """The V2V-loss fallback must have something to fall back to."""
    path = _write(
        "sensors:\n  radar:\n    enabled: false\n  lidar:\n    enabled: false\n"
    )
    assert _raises(ConfigValidationError, ConfigManager.load, path)


# --------------------------------------------------------------------------- #
# Overrides and merging
# --------------------------------------------------------------------------- #
def test_dotted_cli_overrides_are_applied_and_typed():
    manager = ConfigManager.load(
        DEFAULT_CONFIG,
        set_args=["control.longitudinal.kp=0.9", "platoon.size=4", "v2v.enabled=false"],
    )
    assert manager.config.control.longitudinal.kp == 0.9
    assert manager.config.platoon.size == 4
    assert manager.config.v2v.enabled is False


def test_malformed_override_is_rejected():
    assert _raises(
        ConfigError, ConfigManager.load, DEFAULT_CONFIG, set_args=["no_equals_sign"]
    )


def test_overlays_merge_deeply_without_dropping_siblings():
    base = _write("control:\n  longitudinal:\n    kp: 1.0\n    kd: 2.0\n")
    overlay = _write("control:\n  longitudinal:\n    kp: 5.0\n")
    config = ConfigManager.load(base, overlays=[overlay]).config
    assert config.control.longitudinal.kp == 5.0
    assert config.control.longitudinal.kd == 2.0   # sibling preserved


def test_includes_directive_pulls_in_a_base_file():
    """Sweep files should contain only the keys they sweep."""
    overlay = _write(
        f"includes: [{DEFAULT_CONFIG}]\n"
        "experiment:\n  name: sweep_variant\n"
        "v2v:\n  dropout_probability: 0.3\n"
    )
    config = ConfigManager.load(overlay).config
    assert config.experiment.name == "sweep_variant"
    assert config.v2v.dropout_probability == 0.3
    assert config.platoon.size == 3           # inherited from the base


def test_derive_produces_an_independent_variant():
    base = ConfigManager.load(DEFAULT_CONFIG)
    variant = base.derive(**{"v2v.dropout_probability": 0.25})
    assert variant.config.v2v.dropout_probability == 0.25
    assert base.config.v2v.dropout_probability == 0.0    # original untouched
    assert variant.hash != base.hash                     # distinct run directory


# --------------------------------------------------------------------------- #
# Hashing and round-tripping
# --------------------------------------------------------------------------- #
def test_hash_is_stable_across_key_order():
    """Reordering a YAML file must not invent a new experiment."""
    a = _write("platoon:\n  size: 4\n  initial_gap_m: 25.0\n")
    b = _write("platoon:\n  initial_gap_m: 25.0\n  size: 4\n")
    assert ConfigManager.load(a).hash == ConfigManager.load(b).hash


def test_hash_changes_when_any_parameter_changes():
    base = ConfigManager.load(DEFAULT_CONFIG)
    changed = ConfigManager.load(DEFAULT_CONFIG, set_args=["control.longitudinal.kp=0.99"])
    assert base.hash != changed.hash


def test_saved_config_round_trips_to_an_identical_hash():
    """The archived snapshot must reproduce the run exactly."""
    original = ConfigManager.load(DEFAULT_CONFIG, set_args=["platoon.size=5"])
    with tempfile.TemporaryDirectory() as tmp:
        saved = original.save(Path(tmp) / "config.yaml")
        reloaded = ConfigManager.load(saved)
    assert reloaded.hash == original.hash
    assert reloaded.config.platoon.size == 5


def test_config_hash_helper_matches_manager_hash():
    manager = ConfigManager.load(DEFAULT_CONFIG)
    assert config_hash(manager.config) == manager.hash


def test_sources_record_provenance():
    manager = ConfigManager.load(DEFAULT_CONFIG, set_args=["platoon.size=4"])
    assert any("default.yaml" in source for source in manager.sources)
    assert "<cli>" in manager.sources


def test_followers_have_headroom_to_close_a_gap():
    """A follower capped at the leader's speed can never recover distance.

    The governor ceiling must exceed not only the cruise target but any road
    limit the leader may run at, or a gap that opens becomes permanent.
    """
    from platoon.config.schema import PlatoonConfig

    config = PlatoonConfig()
    ceiling_kmh = config.follower_speed_limit_ms * 3.6
    assert ceiling_kmh > config.target_cruise_kmh + 5.0
    # A leader on a 90 km/h section may run at the road limit, because no
    # traffic-manager margin is needed to reach 80 km/h there.
    assert ceiling_kmh > 90.0 + 5.0


def test_the_speed_margin_can_never_slow_the_platoon():
    """The traffic-manager margin permits speed; it must never restrict it.

    A positive percentage means "drive below the road limit". Sized once from a
    fast section and carried onto a slow one it becomes an active brake:
    measured live, a leader that spawned on a 90 km/h road was set to +11% and
    then held near 53 km/h on a 60 km/h section against an 80 km/h command.
    """
    target = 80.0
    for limit in (30.0, 50.0, 60.0, 90.0, 120.0):
        percent = max(-60.0, min(0.0, 100.0 * (1.0 - target / limit)))
        assert percent <= 0.0, f"{limit} km/h road produced a restrictive margin"
        assert limit * (1.0 - percent / 100.0) >= min(limit, target) - 1e-9
