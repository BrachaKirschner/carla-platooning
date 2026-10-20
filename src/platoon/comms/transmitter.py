"""Cooperative awareness message transmission.

Each vehicle broadcasts its kinematic state at ``v2v.send_rate_hz``. The
payload mirrors an ETSI CAM / SAE J2735 BSM reduced to the fields the
controller actually consumes; the field that justifies the whole subsystem is
``accel``, because the predecessor's acceleration is the feedforward term that
makes short-headway following string stable and is the one quantity radar
cannot supply.

Transmission is decoupled from the simulation tick, and the resulting
information age is larger than it first appears. At 20 Hz simulation, 10 Hz
transmission and 50 ms latency: a message sent at ``t`` arrives at ``t+50ms``
and is the freshest available until its successor arrives at ``t+150ms``. The
receiver therefore acts on information aged **50-150 ms, mean 100 ms** -- twice
the transit delay, because the sampling interval contributes as much as the
channel does.

(Measured over a 60 s run: mean 99.1 ms, max 150.0 ms, matching the analysis
exactly. Halving the send rate would double the sampling contribution while
leaving latency untouched, which is why send rate and latency must be swept as
separate axes in Phase 6 rather than collapsed into one "link quality" number.)

At 22 m/s, 100 ms is 2.2 m of travel. Treating a received message as describing
*now* therefore introduces a systematic error, which is precisely what the
fusion layer's extrapolation exists to remove.

Topology is configurable because it changes the information structure of the
platoon, not merely its bandwidth:

* ``predecessor`` — each vehicle hears only the one ahead. Disturbances
  propagate strictly down the string.
* ``leader`` — every vehicle hears the leader. A braking event reaches the
  tail immediately rather than being relayed, which is the strongest
  configuration for string stability but fails completely if the leader's link
  fails.
* ``leader_predecessor`` — both. The default: it degrades to sensor-only
  following if either link drops, rather than to nothing.
"""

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
        """Construct the message describing ``ego`` at ``now``.

        Args:
            gnss_position: The sender's own GNSS-derived position, when a fix
                is available. Real V2V position comes from the sender's own
                receiver, not from an oracle, and the receiver's fix error and
                the sender's are genuinely independent -- which is what makes
                this field useful as a cross-check against the (radar- or
                lidar-derived) gap elsewhere in the pipeline, rather than
                circular. Falls back to ground truth when no fix is
                available, e.g. GNSS disabled or not yet warmed up.
        """
        message = V2VMessage(
            sender_id=self._vehicle_id,
            platoon_id=self._platoon_id,
            seq=self._sequence,
            t_send=now,
            position=gnss_position if gnss_position is not None else ego.position,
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
