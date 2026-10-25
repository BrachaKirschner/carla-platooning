"""Single point of access to the ``carla`` Python module."""

from __future__ import annotations

import importlib
from types import ModuleType
from typing import Optional

from platoon.core.exceptions import CarlaUnavailableError

__all__ = [
    "get_carla",
    "set_carla_module",
    "reset_carla_module",
    "is_carla_available",
    "using_carla_module",
]

_carla_module: Optional[ModuleType] = None
_import_attempted = False


def get_carla() -> ModuleType:
    """Return the active CARLA module, importing it on first use.

    Raises:
        CarlaUnavailableError: if the module is neither injected nor
            importable.
    """
    global _carla_module, _import_attempted
    if _carla_module is not None:
        return _carla_module
    if not _import_attempted:
        _import_attempted = True
        try:
            _carla_module = importlib.import_module("carla")
        except ImportError:
            _carla_module = None
    if _carla_module is None:
        raise CarlaUnavailableError(
            "The 'carla' Python module is not importable.\n"
            "  * Install the client matching your simulator build, e.g.\n"
            "        pip install carla==0.9.15\n"
            "    or add the packaged egg to PYTHONPATH:\n"
            "        export PYTHONPATH=$PYTHONPATH:"
            "<CARLA>/PythonAPI/carla/dist/carla-<ver>-py3.x-linux-x86_64.egg\n"
            "  * To run offline tests without a simulator, inject a stand-in "
            "via platoon.simulation.carla_api.set_carla_module()."
        )
    return _carla_module


def set_carla_module(module: Optional[ModuleType]) -> None:
    """Inject a CARLA module (or a stand-in). Pass ``None`` to clear."""
    global _carla_module, _import_attempted
    _carla_module = module
    _import_attempted = module is not None


def reset_carla_module() -> None:
    """Forget any injected module and re-attempt the real import next time."""
    global _carla_module, _import_attempted
    _carla_module = None
    _import_attempted = False


def is_carla_available() -> bool:
    """Whether a CARLA module can currently be obtained, without raising."""
    try:
        get_carla()
        return True
    except CarlaUnavailableError:
        return False


class using_carla_module:
    """Context manager temporarily installing a CARLA module.

    Keeps test isolation intact: the previous module is restored on exit even
    if the test body raises.
    """

    def __init__(self, module: ModuleType) -> None:
        self._module = module
        self._previous: Optional[ModuleType] = None
        self._previous_attempted = False

    def __enter__(self) -> ModuleType:
        global _carla_module, _import_attempted
        self._previous = _carla_module
        self._previous_attempted = _import_attempted
        set_carla_module(self._module)
        return self._module

    def __exit__(self, *exc_info: object) -> None:
        global _carla_module, _import_attempted
        _carla_module = self._previous
        _import_attempted = self._previous_attempted
