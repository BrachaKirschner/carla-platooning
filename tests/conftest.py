"""Shared test configuration.

Adds ``src/`` to the import path so the suite runs from a clean checkout
without an editable install, and exposes the fake CARLA module as a fixture.
"""

from __future__ import annotations

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
_SRC = _ROOT / "src"
for path in (str(_SRC), str(Path(__file__).resolve().parent)):
    if path not in sys.path:
        sys.path.insert(0, path)

CONFIG_DIR = _ROOT / "configs"
DEFAULT_CONFIG = CONFIG_DIR / "default.yaml"

try:  # The application has no pytest dependency; pytest is used only for tests.
    import pytest
except ImportError:  # pragma: no cover
    pytest = None  # type: ignore[assignment]


if pytest is not None:

    @pytest.fixture
    def fake_carla():
        """Inject the fake CARLA module for the duration of a test."""
        from fakes import fake_carla as fake_module
        from platoon.simulation.carla_api import using_carla_module

        with using_carla_module(fake_module):
            yield fake_module

    @pytest.fixture
    def default_config_path() -> Path:
        return DEFAULT_CONFIG
