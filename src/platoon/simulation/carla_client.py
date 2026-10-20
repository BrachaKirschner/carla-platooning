"""CARLA server connection management.

Responsibilities are kept narrow: establish and validate a connection, load
the map, and expose the client/world handles. World *settings* belong to
:mod:`platoon.simulation.world_manager`; conflating the two is what produces
the classic bug where a failed connection leaves the server stuck in
synchronous mode.

The retry loop exists because a CARLA server that is still loading refuses
connections for several seconds. In a batch sweep that restarts the simulator
between conditions, retrying is the difference between an unattended run and
a babysat one.
"""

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

    # -- connection --------------------------------------------------------- #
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
                self._server_version = str(client.get_server_version())
                self._client_version = str(client.get_client_version())
                self._client = client
                _log.info(
                    "connected to CARLA %s:%d (server=%s, client=%s)",
                    cfg.host, cfg.port, self._server_version, self._client_version,
                )
                self._check_version()
                return client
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
            f"{cfg.connect_retries} attempts. Is the simulator running "
            f"(./CarlaUE4.sh)? Last error: {last_error}"
        )

    def _check_version(self) -> None:
        """Compare client and server major.minor versions.

        A mismatch usually presents as inexplicable attribute errors on
        blueprints or settings, which are very hard to diagnose from the
        symptom. Failing fast here saves hours.
        """
        def major_minor(version: str) -> str:
            parts = version.strip().split(".")
            return ".".join(parts[:2]) if len(parts) >= 2 else version.strip()

        if major_minor(self._client_version) == major_minor(self._server_version):
            return
        message = (
            f"CARLA version mismatch: client {self._client_version} vs "
            f"server {self._server_version}. Blueprint and settings APIs differ "
            f"between versions; align the Python client with the simulator build."
        )
        if self._config.enforce_version_match:
            raise CarlaVersionError(message)
        _log.warning("%s (continuing: enforce_version_match is disabled)", message)

    # -- world -------------------------------------------------------------- #
    def load_world(self) -> Any:
        """Load the configured map, or clean and reuse the loaded one.

        The original design called ``reload_world()`` whenever the wanted map
        was already loaded, on the reasoning that a full reload guarantees no
        actor leaked from a crashed previous run survives into this one.
        Measured directly against a real CARLA 0.9.16 server on Windows,
        ``reload_world()`` on an already-loaded large map (Town04) routinely
        exceeded the 30 s RPC timeout and, once, failed all 5 retries outright
        (over 4 minutes) -- not a transient hiccup but a systematically
        unreliable operation in this environment.

        The actual requirement is a clean world, not specifically a reloaded
        one. Since teardown is independently verified to destroy every actor
        it registers (see ``run_phase0_smoke.py``'s actor-count check), the
        only actors that can legitimately be left behind are from a run that
        crashed before its own teardown ran. Destroying those directly is
        exactly as clean as a reload and does not depend on the server
        rebuilding its streaming state, so it is used instead whenever the
        wanted map is already loaded. A genuine map *switch* still goes
        through ``load_world()``, which has not shown this failure mode.
        """
        if self._client is None:
            raise CarlaConnectionError("connect() must be called before load_world()")

        cfg = self._config
        try:
            current = self._client.get_world()
            current_map = current.get_map().name
        except Exception as exc:
            raise WorldSetupError(f"could not query the current world: {exc}") from exc

        wanted = cfg.map_name
        already_loaded = wanted in current_map or current_map.endswith(wanted)

        if already_loaded:
            if cfg.reload_map:
                self._clean_leaked_actors(current)
            else:
                _log.info("reusing already-loaded map %s", current_map)
            self._world = current
            return current

        last_error: Optional[Exception] = None
        delay = cfg.retry_backoff_s
        for attempt in range(1, cfg.connect_retries + 1):
            try:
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
    def _clean_leaked_actors(world: Any) -> None:
        """Destroy any vehicle/sensor actors surviving from a prior run.

        Restricted to vehicle and sensor actors: those are the only actor
        types this project ever spawns, so anything else (traffic lights,
        signs, the spectator) is the map's own permanent furniture and must
        not be touched.
        """
        leaked = [
            a for a in world.get_actors()
            if a.type_id.startswith("vehicle.") or a.type_id.startswith("sensor.")
        ]
        if not leaked:
            _log.info("world already clean, no reload needed")
            return
        _log.warning(
            "found %d leaked actor(s) from a prior run, destroying directly "
            "instead of reloading the map: %s",
            len(leaked), ", ".join(f"{a.type_id}#{a.id}" for a in leaked),
        )
        for actor in leaked:
            try:
                actor.destroy()
            except Exception as exc:  # pragma: no cover - actor may already be gone
                _log.warning("could not destroy leaked actor %s: %s", actor.type_id, exc)
        world.tick() if world.get_settings().synchronous_mode else world.wait_for_tick()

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

    # -- accessors ---------------------------------------------------------- #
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
            "carla_client": self._client_version,
            "carla_server": self._server_version,
            "host": self._config.host,
            "port": self._config.port,
            "map": self._config.map_name,
        }
