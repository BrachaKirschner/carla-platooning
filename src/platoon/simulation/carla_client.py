"""CARLA server connection management."""

from __future__ import annotations

import time
from typing import Any, Optional

from platoon.config.schema import CarlaConfig
from platoon.core.exceptions import (
    CarlaConnectionError,
    CarlaVersionError,
    WorldSetupError,
)
from platoon.simulation.carla_api import get_carla
from platoon.telemetry.console import get_logger

__all__ = ["CarlaConnection"]

_log = get_logger(__name__)


class CarlaConnection:
    """Owns the client handle and the loaded world."""

    def __init__(self, config: CarlaConfig) -> None:
        self._config = config
        self._client: Optional[Any] = None
        self._world: Optional[Any] = None
        self._traffic_manager: Optional[Any] = None
        self._server_version: str = "unknown"
        self._client_version: str = "unknown"
        self._backend: str = "unknown"

    # connection
    def connect(self) -> Any:
        """Connect with bounded retries and exponential backoff."""
        carla = get_carla()
        cfg = self._config
        last_error: Optional[Exception] = None
        delay = cfg.retry_backoff_s

        for attempt in range(1, cfg.connect_retries + 1):
            try:
                _log.debug(
                    "connecting to CARLA at %s:%d (attempt %d/%d)",
                    cfg.host, cfg.port, attempt, cfg.connect_retries,
                )
                client = carla.Client(cfg.host, cfg.port)
                client.set_timeout(cfg.timeout_s)
                # get_server_version() is the cheapest call that forces an
                # actual round trip; constructing a Client alone does not
                # contact the server and would "succeed" against nothing.
                server_version = str(client.get_server_version())
                client_version = str(client.get_client_version())
                self._check_version(client_version, server_version)

                backend = (
                    "live_carla" if getattr(carla, "__name__", "") == "carla"
                    else "offline_test_double"
                )
                self._client = client
                self._server_version = server_version
                self._client_version = client_version
                self._backend = backend
                _log.info(
                    "connected to CARLA %s:%d (server=%s, client=%s)",
                    cfg.host, cfg.port, self._server_version, self._client_version,
                )
                return client
            except CarlaVersionError:
                raise
            except Exception as exc:  # CARLA raises RuntimeError for RPC errors
                last_error = exc
                if attempt < cfg.connect_retries:
                    _log.warning(
                        "connection attempt %d/%d failed (%s); retrying in %.1f s",
                        attempt, cfg.connect_retries, exc, delay,
                    )
                    time.sleep(delay)
                    delay *= 2.0  # exponential backoff

        raise CarlaConnectionError(
            f"could not connect to CARLA at {cfg.host}:{cfg.port} after "
            f"{cfg.connect_retries} attempts. Is the simulator running? "
            f"Last error: {last_error}"
        ) from last_error

    def _check_version(self, client_version: str, server_version: str) -> None:
        """Require the client and server to report the same version.

        A mismatch usually presents as inexplicable attribute errors on
        blueprints or settings, which are very hard to diagnose from the
        symptom. Failing fast here saves hours.
        """
        if client_version.strip() == server_version.strip():
            return
        message = (
            f"CARLA version mismatch: client {client_version} vs "
            f"server {server_version}. Blueprint and settings APIs differ "
            f"between versions; align the Python client with the simulator build."
        )
        if self._config.enforce_version_match:
            raise CarlaVersionError(message)
        _log.warning("%s (continuing: enforce_version_match is disabled)", message)

    # world
    def load_world(self) -> Any:
        """Load the configured map, reusing it when reload is disabled."""
        if self._client is None:
            raise CarlaConnectionError("connect() must be called before load_world()")

        cfg = self._config
        try:
            current = self._client.get_world()
            current_map = current.get_map().name
        except Exception as exc:
            raise WorldSetupError(f"could not query the current world: {exc}") from exc

        wanted = cfg.map_name
        already_loaded = self._map_basename(current_map) == self._map_basename(wanted)

        if already_loaded and not cfg.reload_map:
            _log.info("reusing already-loaded map %s", current_map)
            self._world = current
            return current

        last_error: Optional[Exception] = None
        delay = cfg.retry_backoff_s
        for attempt in range(1, cfg.connect_retries + 1):
            try:
                if already_loaded:
                    _log.info(
                        "reloading map %s (attempt %d/%d)",
                        current_map, attempt, cfg.connect_retries,
                    )
                    self._world = self._client.reload_world()
                else:
                    _log.info(
                        "loading map %s (current: %s, attempt %d/%d)",
                        wanted, current_map, attempt, cfg.connect_retries,
                    )
                    self._world = self._client.load_world(wanted)
                _log.info("map loaded: %s", self._world.get_map().name)
                return self._world
            except Exception as exc:
                last_error = exc
                if attempt < cfg.connect_retries:
                    _log.warning(
                        "map load attempt %d/%d failed (%s); retrying in %.1f s",
                        attempt, cfg.connect_retries, exc, delay,
                    )
                    time.sleep(delay)
                    delay *= 2.0

        available = self._safe_available_maps()
        raise WorldSetupError(
            f"could not load map {wanted!r} after {cfg.connect_retries} attempts: "
            f"{last_error}. Available maps: {available}"
        ) from last_error

    @staticmethod
    def _map_basename(map_name: str) -> str:
        """Return a map name without CARLA's package path."""
        return map_name.replace("\\", "/").rstrip("/").rsplit("/", 1)[-1]

    def _safe_available_maps(self) -> str:
        try:
            assert self._client is not None
            names = [m.split("/")[-1] for m in self._client.get_available_maps()]
            return ", ".join(sorted(set(names)))
        except Exception:  # pragma: no cover - diagnostic path only
            return "<unavailable>"

    def get_traffic_manager(self) -> Any:
        """Return the TrafficManager bound to the configured port."""
        if self._client is None:
            raise CarlaConnectionError("connect() must be called first")
        if self._traffic_manager is None:
            self._traffic_manager = self._client.get_trafficmanager(
                self._config.traffic_manager_port
            )
        return self._traffic_manager

    # accessors
    @property
    def client(self) -> Any:
        if self._client is None:
            raise CarlaConnectionError("not connected; call connect() first")
        return self._client

    @property
    def world(self) -> Any:
        if self._world is None:
            raise WorldSetupError("no world loaded; call load_world() first")
        return self._world

    @property
    def connected(self) -> bool:
        return self._client is not None

    @property
    def server_version(self) -> str:
        return self._server_version

    @property
    def client_version(self) -> str:
        return self._client_version

    def version_info(self) -> dict:
        """Version provenance, archived in the run metadata."""
        return {
            "backend": self._backend,
            "carla_client": self._client_version,
            "carla_server": self._server_version,
            "host": self._config.host,
            "port": self._config.port,
            "map": self._config.map_name,
        }
