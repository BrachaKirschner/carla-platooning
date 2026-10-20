"""Central registry guaranteeing destruction of every spawned actor.

Leaked actors are the most common operational failure in CARLA research code.
Because the server outlives the client process, a crashed run leaves its
trucks and sensors in the world; the next run then spawns into occupied space,
sees phantom radar returns from an abandoned vehicle, and produces results
that look merely "noisy" rather than obviously broken.

The registry makes cleanup unconditional:

* every spawn is recorded centrally,
* destruction happens in reverse order (sensors before their parent vehicles,
  since a destroyed parent orphans its sensors),
* sensors are stopped before destruction, otherwise queued callbacks can fire
  against freed memory and hard-crash the client,
* destruction uses ``apply_batch_sync`` -- one RPC round trip instead of N,
  which for a 5-truck platoon with 4 sensors each is 20 round trips saved,
* it is idempotent and exception-safe, so a failure to destroy one actor never
  prevents the rest from being cleaned up.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

from platoon.simulation.carla_api import get_carla
from platoon.telemetry.console import get_logger

__all__ = ["ActorRegistry"]

_log = get_logger(__name__)


class ActorRegistry:
    """Tracks spawned actors and guarantees their destruction."""

    def __init__(self, client: Any) -> None:
        self._client = client
        #: (actor, label, is_sensor), retained in spawn order.
        self._actors: List[Tuple[Any, str, bool]] = []
        self._destroyed = False

    # -- registration ------------------------------------------------------- #
    def register(self, actor: Any, label: str = "", is_sensor: bool = False) -> Any:
        """Record an actor for later destruction. Returns the actor."""
        if actor is None:
            return None
        self._actors.append((actor, label or self._describe(actor), is_sensor))
        return actor

    def register_sensor(self, sensor: Any, label: str = "") -> Any:
        return self.register(sensor, label=label, is_sensor=True)

    @staticmethod
    def _describe(actor: Any) -> str:
        try:
            return f"{actor.type_id}#{actor.id}"
        except AttributeError:  # pragma: no cover - stand-in actors
            return repr(actor)

    # -- teardown ----------------------------------------------------------- #
    def destroy_all(self) -> int:
        """Destroy every registered actor. Idempotent; never raises.

        Returns the number of actors successfully destroyed.
        """
        if self._destroyed or not self._actors:
            self._destroyed = True
            return 0

        # Reverse spawn order: sensors are spawned attached to vehicles, so
        # destroying in reverse naturally removes children before parents.
        ordered = list(reversed(self._actors))

        # Sensors must stop listening first. A callback that fires after the
        # actor is freed crashes the client process, not just the run.
        for actor, label, is_sensor in ordered:
            if not is_sensor:
                continue
            try:
                if hasattr(actor, "is_listening") and actor.is_listening:
                    actor.stop()
                elif hasattr(actor, "stop"):
                    actor.stop()
            except Exception as exc:
                _log.debug("could not stop sensor %s: %s", label, exc)

        destroyed = self._batch_destroy(ordered)
        if destroyed < len(ordered):
            destroyed += self._individual_destroy(ordered)

        _log.info("destroyed %d/%d registered actors", destroyed, len(ordered))
        self._actors.clear()
        self._destroyed = True
        return destroyed

    def _batch_destroy(self, ordered: List[Tuple[Any, str, bool]]) -> int:
        """Single-round-trip batch destruction."""
        try:
            carla = get_carla()
            commands = []
            for actor, _label, _is_sensor in ordered:
                try:
                    commands.append(carla.command.DestroyActor(actor.id))
                except AttributeError:
                    continue
            if not commands:
                return 0
            responses = self._client.apply_batch_sync(commands, True)
            failures = [r for r in responses if getattr(r, "error", "")]
            for failure in failures:
                _log.debug("batch destroy error: %s", failure.error)
            return len(responses) - len(failures)
        except Exception as exc:
            _log.warning("batch destroy failed (%s); falling back to individual", exc)
            return 0

    def _individual_destroy(self, ordered: List[Tuple[Any, str, bool]]) -> int:
        """Per-actor fallback when the batch path is unavailable."""
        destroyed = 0
        for actor, label, _is_sensor in ordered:
            try:
                if hasattr(actor, "is_alive") and not actor.is_alive:
                    continue
                if actor.destroy():
                    destroyed += 1
            except Exception as exc:
                _log.debug("could not destroy %s: %s", label, exc)
        return destroyed

    # -- context manager ---------------------------------------------------- #
    def __enter__(self) -> "ActorRegistry":
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.destroy_all()

    # -- introspection ------------------------------------------------------ #
    def __len__(self) -> int:
        return len(self._actors)

    @property
    def count(self) -> int:
        return len(self._actors)

    @property
    def sensor_count(self) -> int:
        return sum(1 for _a, _l, is_sensor in self._actors if is_sensor)

    def labels(self) -> List[str]:
        return [label for _actor, label, _is_sensor in self._actors]

    def summary(self) -> Dict[str, int]:
        return {
            "total": self.count,
            "sensors": self.sensor_count,
            "vehicles": self.count - self.sensor_count,
        }
