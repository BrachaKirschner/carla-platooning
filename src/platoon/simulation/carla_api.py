"""Single point of access to the ``carla`` Python module."""

from __future__ import annotations

import importlib
from contextlib import contextmanager
from types import ModuleType
from typing import Iterator, Optional

from platoon.core.exceptions import CarlaUnavailableError

__all__ = [
    "get_carla",
    "set_carla_module",
    "reset_carla_module",
    "is_carla_available",
    "using_carla_module",
]

_carla_module: Optional[ModuleType] = None
_import_error: Optional[ImportError] = None

_IMPORT_HELP = (
    "CARLA's Python client could not be imported. Install the client matching "
    "the simulator version; see the Setup section in README.md."
)


def get_carla() -> ModuleType:
    """Return the active CARLA module, importing it on first use.

    Raises:
        CarlaUnavailableError: if the module is neither injected nor
            importable.
    """
    global _carla_module, _import_error
    if _carla_module is not None:
        return _carla_module
    if _import_error is not None:
        raise CarlaUnavailableError(_IMPORT_HELP) from _import_error
    try:
        _carla_module = importlib.import_module("carla")
    except ImportError as exc:
        _import_error = exc
        raise CarlaUnavailableError(_IMPORT_HELP) from exc
    return _carla_module


def set_carla_module(module: Optional[ModuleType]) -> None:
    """Inject a CARLA module (or a stand-in). Pass ``None`` to clear."""
    global _carla_module, _import_error
    _carla_module = module
    _import_error = None


def reset_carla_module() -> None:
    """Forget any injected module and re-attempt the real import next time."""
    global _carla_module, _import_error
    _carla_module = None
    _import_error = None


def is_carla_available() -> bool:
    """Whether a CARLA module can currently be obtained."""
    try:
        get_carla()
        return True
    except CarlaUnavailableError:
        return False


@contextmanager
def using_carla_module(module: ModuleType) -> Iterator[ModuleType]:
    """Temporarily install a CARLA module and restore the previous state."""
    global _carla_module, _import_error
    previous = _carla_module, _import_error
    set_carla_module(module)
    try:
        yield module
    finally:
        _carla_module, _import_error = previous
