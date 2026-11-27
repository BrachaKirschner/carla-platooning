"""Typed configuration schema and loader."""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

# Lazy exports keep schema-only imports from loading the YAML-backed manager.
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
