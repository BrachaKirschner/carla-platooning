"""Simulated V2V communication channel."""

from __future__ import annotations

import heapq
import itertools
import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from platoon.config.schema import V2VConfig
from platoon.core.enums import CommQuality
from platoon.core.types import CommStatus, V2VMessage
from platoon.telemetry.console import get_logger

__all__ = ["V2VChannelModel", "ChannelStatistics"]

_log = get_logger(__name__)


@dataclass
class ChannelStatistics:
    """Per-receiver delivery counters, archived with the run.

    A run whose link dropped 30% of messages produced a different information
    stream from one that dropped none, so these counts belong with the results
    rather than in a log line.
    """

    sent: int = 0
    delivered: int = 0
    dropped: int = 0
    reordered: int = 0
    latency_sum: float = 0.0
    latency_max: float = 0.0

    def observe_delivery(self, latency: float) -> None:
        self.delivered += 1
        self.latency_sum += latency
        self.latency_max = max(self.latency_max, latency)

    @property
    def mean_latency(self) -> float:
        return self.latency_sum / self.delivered if self.delivered else 0.0

    @property
    def loss_rate(self) -> float:
        """Fraction of transmissions lost, measured against ``sent``.

        Deliberately *not* ``dropped / (delivered + dropped)``: ``delivered``
        only increments when a receiver drains the queue, so that form reports
        100% loss for any caller that has not yet called ``receive`` -- and
        under-reports whenever messages are still in flight at the end of a
        run. Measuring against ``sent`` is exact at every instant.
        """
        return self.dropped / self.sent if self.sent else 0.0

    def to_dict(self) -> Dict[str, float]:
        return {
            "sent": self.sent,
            "delivered": self.delivered,
            "dropped": self.dropped,
            "reordered": self.reordered,
            "loss_rate": round(self.loss_rate, 5),
            "mean_latency_s": round(self.mean_latency, 5),
            "max_latency_s": round(self.latency_max, 5),
        }


@dataclass(order=True)
class _PendingMessage:
    """A message in flight, ordered by its scheduled delivery time."""

    deliver_at: float
    sequence: int
    receiver_id: int = field(compare=False)
    message: V2VMessage = field(compare=False)


class V2VChannelModel:
    """A shared medium delivering messages with latency, jitter and loss.

    Satisfies :class:`platoon.core.interfaces.V2VChannel`.

    One channel instance serves the whole platoon. Modelling it as a shared
    medium rather than as per-link pipes means a single configuration change
    affects every link consistently, which is what makes a degradation sweep
    interpretable.
    """

    def __init__(self, config: V2VConfig, rng: Optional[np.random.Generator] = None) -> None:
        self._cfg = config
        self._rng = rng if rng is not None else np.random.default_rng(0)

        #: Delivery queue, ordered by delivery time. A heap rather than a list
        #: so the per-tick cost is O(log n) in the number of messages in
        #: flight, which matters at 10 Hz x 5 vehicles x 300 s.
        self._in_flight: List[_PendingMessage] = []
        self._sequence = itertools.count()

        #: Burst-loss state per (sender, receiver) link. Loss is correlated in
        #: time on a *link*, not globally: one vehicle shadowed by a bridge
        #: does not imply another is.
        self._burst_remaining: Dict[Tuple[int, int], int] = {}

        self._statistics: Dict[int, ChannelStatistics] = {}
        self._last_delivered: Dict[int, V2VMessage] = {}
        self._last_sequence: Dict[Tuple[int, int], int] = {}
        self._received_counts: Dict[int, int] = {}
        #: Scripted total-outage windows, ``(start, end)`` in simulation time.
        #: Modelled by refusing transmission, so an outage exercises exactly
        #: the same delivery path as 100% packet loss rather than a special
        #: case that might behave differently.
        self._outages: List[Tuple[float, float]] = []

    # scripted outages
    def add_outage(self, start: float, end: float) -> None:
        """Schedule a total link blackout between two simulation times.

        Models shadowing by a bridge or a tunnel: every link drops, which is
        the case the DEGRADED fallback exists for. Messages already in flight
        when the outage begins are still delivered -- radio in transit is not
        recalled -- so the receiver sees the link fade rather than stop dead,
        which is what makes the timeout the thing that detects it.
        """
        if end < start:
            raise ValueError(f"outage end {end} precedes start {start}")
        self._outages.append((start, end))

    def in_outage(self, now: float) -> bool:
        return any(start <= now <= end for start, end in self._outages)

    # transmission
    def send(self, msg: V2VMessage, now: float, receivers: Sequence[int] = ()) -> None:
        """Queue ``msg`` for delivery to each receiver.

        Each receiver's link is drawn independently: a broadcast that reaches
        one follower may be lost to another, which is exactly what a shared
        radio medium does and is why the platoon can end up in mixed
        information states.
        """
        for receiver_id in receivers:
            if receiver_id == msg.sender_id:
                continue
            statistics = self._statistics.setdefault(receiver_id, ChannelStatistics())
            statistics.sent += 1

            if not self._cfg.enabled or self.in_outage(now):
                statistics.dropped += 1
                continue

            if self._draw_loss(msg.sender_id, receiver_id):
                statistics.dropped += 1
                continue

            latency = self._draw_latency()
            heapq.heappush(
                self._in_flight,
                _PendingMessage(
                    deliver_at=now + latency,
                    sequence=next(self._sequence),
                    receiver_id=receiver_id,
                    message=msg,
                ),
            )

    def _draw_latency(self) -> float:
        """Latency sample, clamped to be strictly positive."""
        latency = self._cfg.latency_mean_s
        if self._cfg.latency_jitter_s > 0:
            latency += float(self._rng.normal(0.0, self._cfg.latency_jitter_s))
        return max(latency, 1e-9)

    def _draw_loss(self, sender_id: int, receiver_id: int) -> bool:
        """Whether this message is lost, with correlated bursts."""
        link = (sender_id, receiver_id)
        remaining = self._burst_remaining.get(link, 0)
        if remaining > 0:
            self._burst_remaining[link] = remaining - 1
            return True

        if self._cfg.dropout_probability <= 0.0:
            return False

        length = max(1, self._cfg.burst_loss_length)
        p = self._cfg.dropout_probability
        start_probability = min(1.0, p / (length * (1.0 - p) + p))
        if float(self._rng.random()) < start_probability:
            self._burst_remaining[link] = length - 1
            return True
        return False

    # reception
    def receive(self, receiver_id: int, now: float) -> List[V2VMessage]:
        """Messages whose delivery time has arrived, in arrival order."""
        delivered: List[V2VMessage] = []
        deferred: List[_PendingMessage] = []

        while self._in_flight and self._in_flight[0].deliver_at <= now:
            pending = heapq.heappop(self._in_flight)
            if pending.receiver_id != receiver_id:
                deferred.append(pending)
                continue

            message = pending.message
            statistics = self._statistics.setdefault(receiver_id, ChannelStatistics())
            latency = pending.deliver_at - message.t_send
            statistics.observe_delivery(latency)

            link = (message.sender_id, receiver_id)
            previous_sequence = self._last_sequence.get(link)
            if previous_sequence is not None and message.seq < previous_sequence:
                # Jitter reordered this message behind a newer one. Count it and
                # drop it: regressing the estimate to older information produces
                # a transient in the direction the vehicle was already moving.
                statistics.reordered += 1
                continue
            self._last_sequence[link] = message.seq

            stamped = V2VMessage(
                sender_id=message.sender_id,
                platoon_id=message.platoon_id,
                seq=message.seq,
                t_send=message.t_send,
                position=message.position,
                velocity=message.velocity,
                speed=message.speed,
                accel=message.accel,
                heading=message.heading,
                role=message.role,
                mode=message.mode,
                intent=message.intent,
                t_recv=pending.deliver_at,
            )
            delivered.append(stamped)
            self._last_delivered[receiver_id] = stamped
            self._received_counts[receiver_id] = (
                self._received_counts.get(receiver_id, 0) + 1
            )

        for pending in deferred:
            heapq.heappush(self._in_flight, pending)
        return delivered

    def status(self, receiver_id: int, now: float) -> CommStatus:
        """Link health as seen by one receiver.

        The three-way classification is what the behaviour planner acts on:
        NOMINAL means the CACC feedforward is trustworthy, DEGRADED means the
        data is usable but ageing, and LOST means the platoon must widen its
        headway and fall back to sensor-only control.
        """
        last = self._last_delivered.get(receiver_id)
        statistics = self._statistics.setdefault(receiver_id, ChannelStatistics())

        if last is None:
            return CommStatus(
                t=now,
                quality=CommQuality.LOST,
                age=math.inf,
                messages_received=statistics.delivered,
                messages_dropped=statistics.dropped,
            )

        age = now - last.t_send
        if age > self._cfg.timeout_s:
            quality = CommQuality.LOST
        elif age > self._cfg.staleness_threshold_s:
            quality = CommQuality.DEGRADED
        else:
            quality = CommQuality.NOMINAL

        return CommStatus(
            t=now,
            quality=quality,
            last_message_time=last.t_send,
            age=age,
            latency=last.latency,
            messages_received=statistics.delivered,
            messages_dropped=statistics.dropped,
        )

    # introspection
    def statistics(self, receiver_id: int) -> ChannelStatistics:
        return self._statistics.setdefault(receiver_id, ChannelStatistics())

    def report(self) -> Dict[str, Dict[str, float]]:
        """Serialisable per-receiver statistics for the run metadata."""
        return {
            str(receiver_id): statistics.to_dict()
            for receiver_id, statistics in sorted(self._statistics.items())
        }

    @property
    def in_flight(self) -> int:
        return len(self._in_flight)

    def reset(self) -> None:
        self._in_flight.clear()
        self._outages.clear()
        self._burst_remaining.clear()
        self._statistics.clear()
        self._last_delivered.clear()
        self._last_sequence.clear()
        self._received_counts.clear()

    def __repr__(self) -> str:  # pragma: no cover - diagnostic
        return (
            f"V2VChannelModel(latency={self._cfg.latency_mean_s}s"
            f"+-{self._cfg.latency_jitter_s}, loss={self._cfg.dropout_probability}, "
            f"burst={self._cfg.burst_loss_length})"
        )
