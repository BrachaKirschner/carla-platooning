"""Diagnostic logging (distinct from telemetry).

Two channels are deliberately kept apart:

* **Telemetry** -- dense, schema-fixed, machine-read time series for the KPIs.
* **Diagnostics** -- sparse human-readable narration of what the system is
  doing, handled here.

Mixing them is the usual mistake: it produces logs too verbose to read and
telemetry too irregular to parse.

The formatter injects the current *simulation* time alongside wall-clock time.
When something goes wrong at t=42.35 s in the sim, that is the number needed
to find the corresponding telemetry row -- wall-clock time is unusable for
that because synchronous mode decouples the two.
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import Optional, Union

__all__ = [
    "setup_logging", "get_logger", "SimTimeFilter", "set_sim_time",
    "close_log_file",
]

_LOGGER_ROOT = "platoon"
_SIM_TIME = {"t": 0.0, "tick": 0}


def set_sim_time(sim_time: float, tick: int = 0) -> None:
    """Publish the current simulation time to the logging subsystem.

    Called once per tick by the simulation manager. A module-level store is
    used rather than threading context through every logger call, because a
    synchronous simulation is single-threaded by construction.
    """
    _SIM_TIME["t"] = sim_time
    _SIM_TIME["tick"] = tick


class SimTimeFilter(logging.Filter):
    """Attaches ``sim_time`` and ``sim_tick`` to every record."""

    def filter(self, record: logging.LogRecord) -> bool:
        record.sim_time = _SIM_TIME["t"]
        record.sim_tick = _SIM_TIME["tick"]
        return True


class _ConsoleFormatter(logging.Formatter):
    """Compact console format with optional ANSI colour."""

    COLOURS = {
        "DEBUG": "\033[38;5;244m",
        "INFO": "\033[38;5;39m",
        "WARNING": "\033[38;5;214m",
        "ERROR": "\033[38;5;196m",
        "CRITICAL": "\033[1;38;5;196m",
    }
    RESET = "\033[0m"

    def __init__(self, use_colour: bool = True) -> None:
        super().__init__("%(message)s")
        self._use_colour = use_colour

    def format(self, record: logging.LogRecord) -> str:
        sim_time = getattr(record, "sim_time", 0.0)
        name = record.name.replace(f"{_LOGGER_ROOT}.", "")
        level = record.levelname
        prefix = f"[{sim_time:8.3f}s] {level:<8s} {name:<28s}"
        message = record.getMessage()
        if record.exc_info:
            message = f"{message}\n{self.formatException(record.exc_info)}"
        if self._use_colour and level in self.COLOURS:
            prefix = f"{self.COLOURS[level]}{prefix}{self.RESET}"
        return f"{prefix} | {message}"


def setup_logging(
    console_level: str = "INFO",
    file_level: str = "DEBUG",
    log_file: Optional[Union[str, Path]] = None,
    use_colour: Optional[bool] = None,
) -> logging.Logger:
    """Configure the project logger. Safe to call repeatedly.

    The file handler always records at full verbosity regardless of the
    console level: when a run fails at 3 a.m. during a batch sweep, the DEBUG
    trace must already be on disk. There is no second chance to reproduce it.
    """
    logger = logging.getLogger(_LOGGER_ROOT)
    logger.setLevel(logging.DEBUG)
    #: Prevent duplicate output if the host application configured the root.
    logger.propagate = False

    for handler in list(logger.handlers):
        logger.removeHandler(handler)
        handler.close()

    sim_filter = SimTimeFilter()

    if use_colour is None:
        use_colour = hasattr(sys.stderr, "isatty") and sys.stderr.isatty()

    console = logging.StreamHandler(sys.stderr)
    console.setLevel(getattr(logging, console_level.upper(), logging.INFO))
    console.setFormatter(_ConsoleFormatter(use_colour=use_colour))
    console.addFilter(sim_filter)
    logger.addHandler(console)

    if log_file is not None:
        path = Path(log_file)
        path.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(path, mode="w", encoding="utf-8")
        file_handler.setLevel(getattr(logging, file_level.upper(), logging.DEBUG))
        file_handler.setFormatter(
            logging.Formatter(
                "%(asctime)s | sim=%(sim_time)10.4f tick=%(sim_tick)-7d | "
                "%(levelname)-8s | %(name)s | %(message)s"
            )
        )
        file_handler.addFilter(sim_filter)
        logger.addHandler(file_handler)

    return logger


def close_log_file() -> int:
    """Detach and close any file handlers on the project logger.

    Must be called when a run ends. Until it is, the handler holds ``run.log``
    open, and on Windows an open file cannot be deleted -- so a caller that
    writes its run into a temporary directory (which every integration test
    does) fails at cleanup with ``PermissionError: [WinError 32]``.

    POSIX allows unlinking an open file, which is why this went unnoticed:
    every test passed on Linux and 35 of them failed on Windows. The handler
    was also being closed only by the *next* ``setup_logging`` call, so the
    last run of any process leaked it regardless of platform.

    Returns the number of handlers closed.
    """
    logger = logging.getLogger(_LOGGER_ROOT)
    closed = 0
    for handler in list(logger.handlers):
        if isinstance(handler, logging.FileHandler):
            logger.removeHandler(handler)
            handler.close()
            closed += 1
    return closed


def get_logger(name: str) -> logging.Logger:
    """Get a namespaced child logger. Use ``get_logger(__name__)``."""
    if name.startswith(_LOGGER_ROOT):
        return logging.getLogger(name)
    return logging.getLogger(f"{_LOGGER_ROOT}.{name}")
