"""Run artefacts, diagnostic logging and time-series telemetry."""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

# Re-exports are resolved lazily (PEP 562). Importing a submodule must not drag
# in the whole package: eager re-exports here previously made `carla_api` --
# a dependency-free leaf -- pull in the entire simulation stack, which created
# an import cycle with `vehicles`. Lazy access removes that by construction and
# keeps `from platoon.telemetry import X` working unchanged.
_EXPORTS = {
    "DataLogger": "telemetry",
    "EventLogger": "telemetry",
    "RunContext": "run_context",
    "TELEMETRY_FIELDS": "telemetry",
    "TelemetryRecord": "telemetry",
    "close_log_file": "console",
    "get_logger": "console",
    "set_sim_time": "console",
    "setup_logging": "console",
}

__all__ = list(_EXPORTS)


def __getattr__(name: str) -> Any:
    try:
        module = _EXPORTS[name]
    except KeyError:
        raise AttributeError(
            f"module {__name__!r} has no attribute {name!r}"
        ) from None
    return getattr(importlib.import_module(f".{module}", __name__), name)


def __dir__() -> list[str]:
    return sorted(__all__)


if TYPE_CHECKING:  # pragma: no cover - static analysers only
    from platoon.telemetry.console import (
        close_log_file,
        get_logger,
        set_sim_time,
        setup_logging,
    )
    from platoon.telemetry.run_context import RunContext
    from platoon.telemetry.telemetry import DataLogger, EventLogger, TELEMETRY_FIELDS, TelemetryRecord
