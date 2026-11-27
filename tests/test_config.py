"""Configuration system: typing, validation, overrides and hashing."""

from __future__ import annotations

import math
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


# Defaults
def test_schema_defaults_are_self_consistent():
    """The defaults must satisfy every validation rule they are subject to."""
    RootConfig().validate()


def test_shipped_default_config_loads_and_validates():
    """configs/default.yaml is the baseline every experiment inherits."""
    manager = ConfigManager.load(DEFAULT_CONFIG)
    config = manager.config
    assert config.experiment.name == "carla_setup"
    assert config.platoon.size == 3
    assert config.spacing.policy_type is SpacingPolicyType.CONSTANT_TIME_HEADWAY
    assert config.simulation.fixed_delta_seconds == 0.05
    assert config.carla.reload_map is False
    assert len(manager.hash) == 8


def test_shipped_configs_reuse_the_loaded_map():
    paths = [DEFAULT_CONFIG, *sorted((DEFAULT_CONFIG.parent / "scenarios").glob("*.yaml"))]
    for path in paths:
        assert ConfigManager.load(path).config.carla.reload_map is False, path


# Typo and type safety
def test_unknown_key_is_rejected():
    """The most damaging experiment bug: a typo silently keeping the default."""
    path = _write("simulation:\n  fixed_delta_secondz: 0.05\n")
    assert _raises(ConfigValidationError, ConfigManager.load, path)


def test_non_finite_and_overflowing_floats_are_rejected_with_the_field_path():
    for value in (".nan", ".inf", "1e100000", "9" * 400):
        try:
            ConfigManager.load(_write(f"simulation:\n  fixed_delta_seconds: {value}\n"))
            raise AssertionError("expected ConfigValidationError")
        except ConfigValidationError as exc:
            assert "simulation.fixed_delta_seconds" in str(exc)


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


def test_lifecycle_requires_fsm_and_a_visibly_open_initial_gap():
    assert _raises(
        ConfigValidationError,
        ConfigManager.load,
        DEFAULT_CONFIG,
        set_args=["lifecycle.enabled=true", "control.planner=comm_aware"],
    )
    assert _raises(
        ConfigValidationError,
        ConfigManager.load,
        DEFAULT_CONFIG,
        set_args=[
            "lifecycle.enabled=true",
            "lifecycle.start_unjoined=true",
            "control.planner=fsm",
            "platoon.initial_gap_m=25.0",
        ],
    )


def test_v2v_send_rate_cannot_exceed_the_tick_rate():
    """A tick-driven transmitter cannot emit between world ticks."""
    path = _write(
        "simulation:\n  fixed_delta_seconds: 0.05\n"   # 20 Hz
        "v2v:\n  send_rate_hz: 50.0\n"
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


def test_sensor_range_covers_the_widest_fsm_gap():
    assert _raises(
        ConfigValidationError,
        ConfigManager.load,
        DEFAULT_CONFIG,
        set_args=[
            "estimation.estimator=sensor",
            "control.planner=fsm",
            "sensors.radar.range_m=70.0",
        ],
    )


def test_dotted_cli_overrides_are_applied_and_typed():
    manager = ConfigManager.load(
        DEFAULT_CONFIG,
        set_args=["control.longitudinal.kp=0.9", "platoon.size=4", "v2v.enabled=false"],
    )
    assert manager.config.control.longitudinal.kp == 0.9
    assert manager.config.platoon.size == 4
    assert manager.config.v2v.enabled is False


def test_include_cycle_reports_the_chain_in_order():
    with tempfile.TemporaryDirectory() as tmp:
        directory = Path(tmp)
        first = directory / "first.yaml"
        second = directory / "second.yaml"
        third = directory / "third.yaml"
        first.write_text("includes: second.yaml\n", encoding="utf-8")
        second.write_text("includes: third.yaml\n", encoding="utf-8")
        third.write_text("includes: first.yaml\n", encoding="utf-8")
        try:
            ConfigManager.load(first)
            raise AssertionError("expected ConfigError")
        except ConfigError as exc:
            chain = str(exc)
            assert (
                chain.index(str(first))
                < chain.index(str(second))
                < chain.index(str(third))
            )


def test_derive_produces_an_independent_variant():
    base = ConfigManager.load(DEFAULT_CONFIG)
    variant = base.derive(**{"v2v.dropout_probability": 0.25})
    assert variant.config.v2v.dropout_probability == 0.25
    assert base.config.v2v.dropout_probability == 0.0    # original untouched
    assert variant.hash != base.hash                     # distinct run directory


# Hashing and round-tripping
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

