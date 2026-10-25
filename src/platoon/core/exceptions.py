"""Exception hierarchy."""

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


# Configuration
class ConfigError(PlatoonError):
    """Configuration could not be loaded."""


class ConfigValidationError(ConfigError):
    """Configuration loaded but violates a schema or physical constraint."""

    def __init__(self, message: str, path: str = "") -> None:
        self.path = path
        super().__init__(f"[{path}] {message}" if path else message)


# Simulation / CARLA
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


# Vehicles
class RunAbortedError(SimulationError):
    """The run cannot produce meaningful data and was stopped early."""


class VehicleError(SimulationError):
    """Base class for vehicle-layer failures."""


class BlueprintNotFoundError(VehicleError):
    """No blueprint matched the requested filter on this CARLA build."""


class SpawnError(VehicleError):
    """An actor could not be spawned (occupied point, invalid transform)."""


# Telemetry
class TelemetryError(PlatoonError):
    """Logging or run-artefact failure."""
