"""Typed configuration schema and loader."""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

# Re-exports are resolved lazily (PEP 562). Importing a submodule must not drag
# in the whole package: eager re-exports here previously made `carla_api` --
# a dependency-free leaf -- pull in the entire simulation stack, which created
# an import cycle with `vehicles`. Lazy access removes that by construction and
# keeps `from platoon.config import X` working unchanged.
_EXPORTS = {
    "ConfigManager": "manager",
    "RootConfig": "schema",
    "config_hash": "manager",
    "config_to_dict": "manager",
    "load_config": "manager",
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
    from platoon.config.manager import ConfigManager, config_hash, config_to_dict, load_config
    from platoon.config.schema import RootConfig
