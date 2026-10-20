"""Exception hierarchy.

A typed hierarchy lets the experiment runner (Phase 6) distinguish an
infrastructure failure that should abort the whole sweep (no CARLA server)
from a per-run failure that should be recorded and skipped (spawn collision),
so a 200-run batch is not lost to one bad seed.
"""

from __future__ import annotations

__all__ = [
    "PlatoonError",
    "ConfigError",
    "ConfigValidationError",
    "SimulationError",
    "CarlaUnavailableError",
    "CarlaConnectionError",
    "CarlaVersionError",
    "WorldSetupError",
    "DeterminismError",
    "VehicleError",
    "BlueprintNotFoundError",
    "SpawnError",
    "TelemetryError",
]


class PlatoonError(Exception):
    """Base class for every error raised by this project."""


# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #
class ConfigError(PlatoonError):
    """Configuration could not be loaded."""


class ConfigValidationError(ConfigError):
    """Configuration loaded but violates a schema or physical constraint."""

    def __init__(self, message: str, path: str = "") -> None:
        self.path = path
        super().__init__(f"[{path}] {message}" if path else message)


# --------------------------------------------------------------------------- #
# Simulation / CARLA
# --------------------------------------------------------------------------- #
class SimulationError(PlatoonError):
    """Base class for simulation-layer failures."""


class CarlaUnavailableError(SimulationError):
    """The ``carla`` Python module is not importable.

    Distinct from a connection error: this means the *client library* is
    missing, which is a setup problem, not a running-server problem.
    """


class CarlaConnectionError(SimulationError):
    """Could not reach the CARLA server after the configured retries."""


class CarlaVersionError(SimulationError):
    """Client and server versions are incompatible."""


class WorldSetupError(SimulationError):
    """World could not be configured (map load, settings, weather)."""


class DeterminismError(SimulationError):
    """The simulation violated a determinism guarantee.

    Raised when the server-reported timestep diverges from the configured
    fixed timestep, or when a frame is skipped. Both silently corrupt every
    time-derived metric, so they are treated as hard failures rather than
    warnings.
    """


# --------------------------------------------------------------------------- #
# Vehicles
# --------------------------------------------------------------------------- #
class RunAbortedError(SimulationError):
    """The run cannot produce meaningful data and was stopped early.

    Raised when the platoon has left the regime the experiment is measuring --
    the clearest case being a leader that has crashed and stopped while still
    commanded to cruise. Continuing produces telemetry that looks like control
    data but is not: a live run on Town04 carried on for 52 seconds after the
    leader hit a barrier, and reported the resulting impact impulses as peak
    deceleration of 2072 m/s^2 and thousands of governor interventions.

    Failing fast with a diagnosis is more useful than a full-length log of a
    stationary vehicle.
    """


class VehicleError(SimulationError):
    """Base class for vehicle-layer failures."""


class BlueprintNotFoundError(VehicleError):
    """No blueprint matched the requested filter on this CARLA build."""


class SpawnError(VehicleError):
    """An actor could not be spawned (occupied point, invalid transform)."""


# --------------------------------------------------------------------------- #
# Telemetry
# --------------------------------------------------------------------------- #
class TelemetryError(PlatoonError):
    """Logging or run-artefact failure."""
