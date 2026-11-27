"""Cooperative awareness message transmission."""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

from platoon.config.schema import V2VConfig
from platoon.core.enums import BehaviorMode, PlatoonRole
from platoon.core.types import EgoState, V2VMessage
from platoon.telemetry.console import get_logger

__all__ = ["V2VTransmitter", "build_topology"]

_log = get_logger(__name__)


def build_topology(
        vehicle_ids: Sequence[int], topology: str
) -> Dict[int, List[int]]:
    """Map each sender to the receivers that should hear it.

    Args:
        vehicle_ids: Platoon members, ordered front to back (index 0 = leader).
        topology: One of ``predecessor``, ``leader``, ``leader_predecessor``.

    Returns:
        ``{sender_id: [receiver_id, ...]}``.
    """
    receivers: Dict[int, List[int]] = {vid: [] for vid in vehicle_ids}

    if topology in ("predecessor", "leader_predecessor"):
        # Each vehicle transmits to the one directly behind it.
        for index in range(len(vehicle_ids) - 1):
            receivers[vehicle_ids[index]].append(vehicle_ids[index + 1])

    if topology in ("leader", "leader_predecessor"):
        leader = vehicle_ids[0]
        for follower in vehicle_ids[1:]:
            if follower not in receivers[leader]:
                receivers[leader].append(follower)

    if topology not in ("predecessor", "leader", "leader_predecessor"):
        raise ValueError(f"unknown topology {topology!r}")

    return receivers


class V2VTransmitter:
    """Emits messages for one vehicle at the configured rate."""

    def __init__(
            self,
            vehicle_id: int,
            platoon_id: int,
            config: V2VConfig,
            role: PlatoonRole = PlatoonRole.FOLLOWER,
    ) -> None:
        self._vehicle_id = vehicle_id
        self._platoon_id = platoon_id
        self._cfg = config
        self._role = role
        self._sequence = 0
        self._last_send_time: Optional[float] = None
        #: Transmission period. Derived once rather than compared against a
        #: rate each tick, so a rate that is not an exact divisor of the tick
        #: rate still produces a stable average cadence.
        self._period = 1.0 / config.send_rate_hz

    def should_send(self, now: float) -> bool:
        """Whether a message is due at ``now``."""
        if not self._cfg.enabled:
            return False
        if self._last_send_time is None:
            return True
        # Small tolerance so floating-point accumulation cannot make a
        # transmission slip a whole tick every few seconds.
        return (now - self._last_send_time) >= self._period - 1e-9

    def build(
            self,
            now: float,
            ego: EgoState,
            mode: BehaviorMode = BehaviorMode.PLATOON_FOLLOW,
            gnss_position: Optional[Tuple[float, float, float]] = None,
    ) -> V2VMessage:
        """Construct the message describing ``ego`` at ``now``."""
        message = V2VMessage(
            sender_id=self._vehicle_id,
            platoon_id=self._platoon_id,
            seq=self._sequence,
            t_send=now,
            position=gnss_position if gnss_position is not None else ego.position,
            position_valid=gnss_position is not None,
            velocity=ego.velocity,
            speed=ego.speed,
            # The reason V2V exists in this system: radar cannot supply the
            # predecessor's acceleration without double differentiation.
            accel=ego.accel,
            heading=ego.heading,
            role=self._role,
            mode=mode,
        )
        self._sequence += 1
        self._last_send_time = now
        return message

    @property
    def sent(self) -> int:
        return self._sequence

    @property
    def vehicle_id(self) -> int:
        return self._vehicle_id

    def reset(self) -> None:
        self._sequence = 0
        self._last_send_time = None

    def __repr__(self) -> str:  # pragma: no cover - diagnostic
        return (
            f"V2VTransmitter(vehicle={self._vehicle_id}, "
            f"rate={self._cfg.send_rate_hz} Hz, sent={self._sequence})"
        )
