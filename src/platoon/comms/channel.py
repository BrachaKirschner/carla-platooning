"""Simulated V2V communication channel.

CARLA models no communication whatsoever, so every property of the link is
ours to define — and therefore ours to justify. This module is the one place
where those choices live, so a reviewer can read the entire communication model
in one file rather than inferring it from scattered constants.

Three properties are modelled, each because it changes the controller's
behaviour in a way the others do not:

**Latency.** A message describes the sender at ``t_send`` but is only usable at
``t_recv``. The controller therefore acts on information that is already
50–100 ms old, and at 22 m/s that is over two metres of travel. Latency is not
a nuisance parameter: it is the reason the fusion layer must extrapolate rather
than fuse naively.

**Jitter.** Variable delay means messages can be *reordered*. A receiver that
assumes monotonic arrival will occasionally regress its state estimate to older
information, which produces a transient in the exact direction the vehicle was
already moving. The channel therefore delivers in arrival order and the
receiver filters by sequence number.

**Bursty loss.** Real DSRC/C-V2X loss is correlated, not independent: shadowing
by an intervening vehicle or a bridge removes a run of consecutive messages.
Ten isolated losses out of a hundred are almost invisible to an estimator that
predicts through gaps; one burst of ten is a 1 s blackout at 10 Hz, and that is
what forces the DEGRADED fallback. Modelling loss as i.i.d. would make the
degradation experiments look far more benign than reality.

Determinism
-----------
Every random draw comes from a seeded generator derived from the master seed.
A dropout pattern that varied between runs would make the Phase 6 degradation
sweep unreproducible, and would silently break the guarantee Phase 0 enforces.
"""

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

    # -- scripted outages ---------------------------------------------------- #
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

    # -- transmission ------------------------------------------------------- #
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
        """Latency sample, clamped to be strictly positive.

        A Gaussian about the mean is the standard first-order model.

        The clamp is a small positive epsilon, NOT one simulation timestep --
        an earlier version of this docstring claimed the latter. The epsilon
        is what matters: ``receive`` delivers a message once
        ``deliver_at <= now``, so any strictly positive latency pushes
        delivery past the tick the message was sent in, and the "arrives
        instantly, models a perfect link" failure cannot occur. Verified by
        measurement: with the shipped 50 ms mean and 10 ms jitter, where half
        the samples fall below one 50 ms timestep, zero of 4000 deliveries
        arrived in the tick they were sent.

        What a sub-tick sample does cause is quantisation UPWARD: the receiver
        polls on tick boundaries, so a drawn 43 ms is observed as 50 ms and a
        drawn 51 ms as 100 ms. The configured mean is therefore a property of
        the transport model, not the delay the controller experiences -- with
        the defaults, drawn 50 ms is delivered at a mean of about 75 ms.
        ``V2VMessage.latency`` reports the transport delay by design (see its
        docstring); ``V2VMessage.age(now)`` is the quantity that includes the
        quantisation, and it is what the staleness and extrapolation logic
        reads, so the control path sees the true delay.
        """
        latency = self._cfg.latency_mean_s
        if self._cfg.latency_jitter_s > 0:
            latency += float(self._rng.normal(0.0, self._cfg.latency_jitter_s))
        return max(latency, 1e-9)

    def _draw_loss(self, sender_id: int, receiver_id: int) -> bool:
        """Whether this message is lost, with correlated bursts.

        A burst is started with probability ``q`` and then drops ``L``
        consecutive messages, so loss arrives as a renewal process: on average
        ``1/q`` trials elapse before a burst begins, of which ``1/q - 1`` are
        delivered, and then ``L`` are dropped. The steady-state loss rate is
        therefore ``L / (L + 1/q - 1)``, and setting that equal to the
        configured ``p`` gives

            q = p / (L*(1 - p) + p)

        The naive ``q = p / L`` is *not* correct: at p=0.3, L=5 it yields a
        measured loss of 24%, not 30%. That matters because
        ``dropout_probability`` is a sweep axis — a 6-point discrepancy would
        mislabel every degradation result and confound comparisons across
        burst lengths, which is precisely the comparison the parameter exists
        to enable. (Verified: the corrected form measures 30.0%.)
        """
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

    # -- reception ---------------------------------------------------------- #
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

    # -- introspection ------------------------------------------------------- #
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
