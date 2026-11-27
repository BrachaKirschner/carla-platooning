"""Track spawned CARLA actors and clean them up at the end of a run."""

from __future__ import annotations

from typing import Any, Dict, List, Tuple

from platoon.simulation.carla_api import get_carla
from platoon.telemetry.console import get_logger

__all__ = ["ActorRegistry"]

_log = get_logger(__name__)

ActorEntry = Tuple[Any, str, bool]


class ActorRegistry:
    """Track actors owned by one simulation run."""

    def __init__(self, client: Any) -> None:
        self._client = client
        self._actors: List[ActorEntry] = []
        self._closed = False

    # registration
    def register(self, actor: Any, label: str = "", is_sensor: bool = False) -> Any:
        """Record an actor for later destruction and return it."""
        if actor is None:
            return None
        if self._closed:
            raise RuntimeError("cannot register an actor after cleanup has started")

        key = self._actor_key(actor)
        if any(
                self._actor_key(registered) == key
                for registered, _label, _sensor in self._actors
        ):
            return actor

        self._actors.append((actor, label or self._describe(actor), is_sensor))
        return actor

    def register_sensor(self, sensor: Any, label: str = "") -> Any:
        return self.register(sensor, label=label, is_sensor=True)

    @staticmethod
    def _actor_key(actor: Any) -> Tuple[str, int]:
        """Use the CARLA id so two proxies for one actor are registered once."""
        try:
            return "actor", int(actor.id)
        except (AttributeError, TypeError, ValueError):
            return "object", id(actor)

    @staticmethod
    def _describe(actor: Any) -> str:
        try:
            return f"{actor.type_id}#{actor.id}"
        except AttributeError:  # pragma: no cover - simple test doubles
            return repr(actor)

    # teardown
    def destroy_all(self) -> int:
        """Attempt to destroy all pending actors without advancing the world.

        Failed actors remain registered so a later call can retry them. The
        return value counts actors destroyed by this call, not actors that were
        already absent.
        """
        self._closed = True
        if not self._actors:
            return 0

        # Sensors are attached after their vehicles, so reverse spawn order
        # removes children before parents.
        ordered = list(reversed(self._actors))
        for actor, label, is_sensor in ordered:
            if not is_sensor:
                continue
            try:
                actor.stop()
            except AttributeError:
                continue
            except Exception as exc:
                _log.debug("could not stop sensor %s: %s", label, exc)

        batch_destroyed, unresolved = self._batch_destroy(ordered)
        individually_destroyed, unresolved = self._individual_destroy(unresolved)

        self._actors = list(reversed(unresolved))
        destroyed = len(batch_destroyed) + len(individually_destroyed)
        _log.info(
            "destroyed %d/%d registered actors (%d pending)",
            destroyed,
            len(ordered),
            len(unresolved),
        )
        return destroyed

    def _batch_destroy(
            self, ordered: List[ActorEntry]
    ) -> Tuple[List[ActorEntry], List[ActorEntry]]:
        """Destroy actors in one round trip and retain per-actor outcomes."""
        commands: List[Tuple[int, ActorEntry, Any]] = []
        unresolved_indices: set[int] = set()
        try:
            carla = get_carla()
            for ordered_index, entry in enumerate(ordered):
                actor = entry[0]
                try:
                    command = carla.command.DestroyActor(actor.id)
                except (AttributeError, TypeError, ValueError):
                    unresolved_indices.add(ordered_index)
                else:
                    commands.append((ordered_index, entry, command))

            if not commands:
                return [], ordered

            responses = self._client.apply_batch_sync(
                [command for _index, _entry, command in commands], False
            )
            responses = list(responses)
        except Exception as exc:
            _log.warning("batch destroy failed (%s); falling back to individual", exc)
            return [], ordered

        destroyed: List[ActorEntry] = []
        for response_index, (ordered_index, entry, _command) in enumerate(commands):
            if response_index >= len(responses):
                unresolved_indices.add(ordered_index)
                continue

            response = responses[response_index]
            error = getattr(response, "error", None)
            if error is None:
                _log.debug("batch destroy returned a malformed response")
                unresolved_indices.add(ordered_index)
            elif error:
                _log.debug("batch destroy error for %s: %s", entry[1], error)
                unresolved_indices.add(ordered_index)
            else:
                destroyed.append(entry)

        if len(responses) > len(commands):
            _log.debug(
                "batch destroy returned %d extra responses",
                len(responses) - len(commands),
            )
        unresolved = [
            entry
            for index, entry in enumerate(ordered)
            if index in unresolved_indices
        ]
        return destroyed, unresolved

    @staticmethod
    def _individual_destroy(
            ordered: List[ActorEntry],
    ) -> Tuple[List[ActorEntry], List[ActorEntry]]:
        """Retry unresolved actors individually in teardown order."""
        destroyed: List[ActorEntry] = []
        unresolved: List[ActorEntry] = []
        for entry in ordered:
            actor, label, _is_sensor = entry
            try:
                if getattr(actor, "is_alive", None) is False:
                    continue
                if actor.destroy():
                    destroyed.append(entry)
                else:
                    unresolved.append(entry)
            except Exception as exc:
                _log.debug("could not destroy %s: %s", label, exc)
                unresolved.append(entry)
        return destroyed, unresolved

    # context manager
    def __enter__(self) -> "ActorRegistry":
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.destroy_all()

    # introspection: these describe actors still pending cleanup.
    def __len__(self) -> int:
        return len(self._actors)

    @property
    def count(self) -> int:
        return len(self._actors)

    @property
    def sensor_count(self) -> int:
        return sum(1 for _actor, _label, is_sensor in self._actors if is_sensor)

    def labels(self) -> List[str]:
        return [label for _actor, label, _is_sensor in self._actors]

    def summary(self) -> Dict[str, int]:
        return {
            "total": self.count,
            "sensors": self.sensor_count,
            "vehicles": self.count - self.sensor_count,
        }
