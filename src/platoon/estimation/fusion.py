"""Radar + V2V fusion.

Same ``StateEstimator`` interface as Phases 1 and 2, so no controller changes.
What it adds is the predecessor's **acceleration**, which radar cannot measure
and which the CACC feedforward in Phase 4 requires.

Time alignment is the hard part
-------------------------------
Three timestamps are involved and they are all different:

* the V2V message describes the sender at ``t_send``;
* it becomes usable at ``t_recv = t_send + latency``;
* the radar return describes a third instant, and the controller acts at
  ``now``.

Fusing them as if simultaneous introduces an error of roughly
``0.5 * a_rel * dt^2`` in position and ``a_rel * dt`` in velocity, where ``dt``
is the message age. At 100 ms age and 4 m/s^2 of relative deceleration that is
0.4 m/s of velocity error — and it appears *exactly* during hard braking, the
one situation where the estimate must be trusted. A naive implementation is
therefore not merely imprecise; it is wrong when it matters and right when it
does not, which is the hardest kind of defect to notice.

Every V2V message is therefore **extrapolated to the current time** under a
constant-acceleration model before it is used, and the extrapolation interval
is recorded in telemetry so the correction can be audited rather than trusted.

What each source contributes
----------------------------
* **Radar** — range and range rate, measured directly, high rate, no
  communication dependency. This remains the primary spacing source.
* **V2V** — the predecessor's acceleration and its own speed, unavailable to
  radar at any rate.

The gap itself is deliberately **not** taken from V2V position differencing.
Two GNSS fixes differenced compound both errors into the spacing estimate,
producing metre-level noise on a quantity radar measures to centimetres. V2V
position is used only as a cross-check and to detect association failures.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable, Optional, Sequence, Tuple

from platoon.config.schema import EstimationConfig, V2VConfig
from platoon.core.enums import CommQuality, DataSource
from platoon.core.types import CommStatus, EgoState, RelativeState, V2VMessage
from platoon.estimation.sensor_estimator import SensorStateEstimator
from platoon.telemetry.console import get_logger

__all__ = ["FusedStateEstimator", "FusionDiagnostics"]

_log = get_logger(__name__)


@dataclass(frozen=True, slots=True)
class FusionDiagnostics:
    """Per-tick fusion state, for telemetry and Phase 6 analysis."""

    v2v_used: bool = False
    v2v_age: float = math.inf
    extrapolation_s: float = 0.0
    predecessor_accel: float = 0.0
    #: Disagreement between the radar gap and the V2V-derived gap, metres.
    #: A large value means the radar is tracking the wrong object.
    cross_check_residual: float = float("nan")
    association_suspect: bool = False
    quality: str = str(CommQuality.LOST)


class FusedStateEstimator:
    """Radar for spacing, V2V for the predecessor's intent.

    Satisfies :class:`platoon.core.interfaces.StateEstimator`.

    Composes rather than replaces :class:`SensorStateEstimator`. The radar path
    is unchanged and independently tested, so a fusion regression cannot be
    confused with a perception regression, and disabling V2V yields exactly the
    Phase 2 behaviour rather than an approximation of it.
    """

    def __init__(
        self,
        ego_vehicle,
        sensors,
        config: EstimationConfig,
        v2v_config: V2VConfig,
        predecessor_id: Optional[int] = None,
        sensor_mount_x: float = 2.5,
        sensor_range_noise_std: float = 0.08,
        sensor_mount_height: float = 2.8,
        perception_source: Optional[str] = None,
    ) -> None:
        self._radar_estimator = SensorStateEstimator(
            ego_vehicle, sensors, config,
            sensor_mount_x=sensor_mount_x,
            sensor_range_noise_std=sensor_range_noise_std,
            sensor_mount_height=sensor_mount_height,
            perception_source=perception_source,
        )
        self._ego = ego_vehicle
        self._cfg = config
        self._v2v_cfg = v2v_config
        self._predecessor_id = predecessor_id

        self._latest: Optional[V2VMessage] = None
        self._comm = CommStatus(t=0.0, quality=CommQuality.LOST)
        self._diagnostics = FusionDiagnostics()

    # -- interface ---------------------------------------------------------- #
    def predict(self, dt: float) -> None:
        self._radar_estimator.predict(dt)

    def update(
        self,
        now: float,
        ego_measurements: Optional[object] = None,
        sensor_measurements: Optional[Iterable[object]] = None,
        v2v_messages: Optional[Sequence[V2VMessage]] = None,
    ) -> Tuple[EgoState, RelativeState]:
        ego, radar_state = self._radar_estimator.update(
            now, ego_measurements, sensor_measurements, v2v_messages
        )

        self._absorb(v2v_messages or [])
        message = self._usable_message(now)

        if message is None:
            self._diagnostics = FusionDiagnostics(
                v2v_used=False,
                v2v_age=(now - self._latest.t_send) if self._latest else math.inf,
                quality=str(self._comm.quality),
            )
            return ego, radar_state

        # --- time alignment ------------------------------------------------
        age = now - message.t_send
        speed, accel, applied = self._extrapolate(message, age)

        # --- cross-check ---------------------------------------------------
        # V2V position differencing is far too noisy to *measure* the gap, but
        # it is more than good enough to notice that the radar is tracking
        # something several metres from where the predecessor says it is --
        # i.e. an association failure. Detecting that is worth the computation;
        # using it for control is not.
        residual = float("nan")
        suspect = False
        if radar_state.has_target:
            v2v_gap = self._gap_from_positions(ego, message)
            if not math.isnan(v2v_gap):
                residual = radar_state.gap - v2v_gap
                suspect = abs(residual) > self._cfg.cross_check_tolerance
                if suspect:
                    _log.debug(
                        "radar/V2V gap disagreement %.2f m: association suspect",
                        residual,
                    )

        self._diagnostics = FusionDiagnostics(
            v2v_used=True,
            v2v_age=age,
            extrapolation_s=applied,
            predecessor_accel=accel,
            cross_check_residual=residual,
            association_suspect=suspect,
            quality=str(self._comm.quality),
        )

        if not radar_state.has_target:
            # No radar track. V2V alone cannot supply a trustworthy gap, so the
            # honest report is "no target" with the acceleration still passed
            # through for whatever the planner can do with it.
            return ego, RelativeState.no_target(
                now, source=int(DataSource.V2V)
            )

        return ego, RelativeState(
            t=now,
            # Spacing stays radar-derived: centimetre-accurate, and independent
            # of the communication link.
            gap=radar_state.gap,
            range_rate=radar_state.range_rate,
            # Speed from V2V is the predecessor's own measurement rather than
            # ego speed plus a noisy relative rate, so it is both more accurate
            # and independent of the ego's speed error.
            predecessor_speed=max(0.0, speed),
            # The term that makes short-headway platooning string stable.
            predecessor_accel=accel,
            predecessor_id=message.sender_id,
            lateral_offset=radar_state.lateral_offset,
            valid_sensor=True,
            valid_v2v=True,
            source=int(DataSource.SENSOR) | int(DataSource.V2V),
            staleness=max(radar_state.staleness, age),
        )

    # -- internals ---------------------------------------------------------- #
    def _absorb(self, messages: Sequence[V2VMessage]) -> None:
        """Keep the freshest message from the tracked predecessor.

        Selection is by ``t_send``, not arrival order: jitter can deliver an
        older message after a newer one, and adopting it would regress the
        estimate.
        """
        for message in messages:
            if (
                self._predecessor_id is not None
                and message.sender_id != self._predecessor_id
            ):
                # Leader broadcasts in the leader_predecessor topology are
                # retained for Phase 5's planner but are not the spacing
                # target, so they do not replace the predecessor's message.
                continue
            if self._latest is None or message.t_send > self._latest.t_send:
                self._latest = message

    def _usable_message(self, now: float) -> Optional[V2VMessage]:
        """The freshest message, if it is fresh enough to act on."""
        if self._latest is None:
            return None
        age = now - self._latest.t_send
        if age > self._v2v_cfg.timeout_s:
            return None
        return self._latest

    def _extrapolate(
        self, message: V2VMessage, age: float
    ) -> Tuple[float, float, float]:
        """Propagate the sender's state forward to the current time.

        Returns ``(speed, accel, applied_interval)``.

        Constant acceleration over the message age. Higher-order extrapolation
        is not justified: jerk is not transmitted, and over the 50–150 ms ages
        involved the quadratic term already dominates any cubic correction.

        The extrapolation is *capped* at the staleness threshold. Beyond that,
        propagating a constant acceleration compounds an increasingly wrong
        assumption — a predecessor braking at 4 m/s^2 does not continue for a
        full second — and the resulting confident-but-wrong estimate is more
        dangerous than an admittedly stale one.
        """
        capped_age = min(age, self._v2v_cfg.staleness_threshold_s)
        speed = message.speed + message.accel * capped_age
        # The applied interval is returned, not the raw age. Telemetry must
        # report what the code did: reporting the uncapped age made the audit
        # trail claim a 500 ms extrapolation that never happened, which is a
        # worse defect than the behaviour bug it resembles.
        return max(0.0, speed), message.accel, capped_age

    def _gap_from_positions(self, ego: EgoState, message: V2VMessage) -> float:
        """Bumper-to-bumper gap implied by the two reported positions.

        Used only as a cross-check (see ``update``). Accuracy is limited by
        GNSS error on both vehicles, which is why this never reaches control.
        """
        dx = message.position[0] - ego.position[0]
        dy = message.position[1] - ego.position[1]
        longitudinal = dx * math.cos(ego.heading) + dy * math.sin(ego.heading)
        if longitudinal <= 0.0:
            return float("nan")
        # Both vehicles' half-lengths. The predecessor's is not transmitted, so
        # the ego's is used for both -- acceptable for a threshold test on a
        # matched-vehicle platoon, and stated rather than hidden.
        return longitudinal - 2.0 * self._ego.extent_x

    # -- comm status --------------------------------------------------------- #
    def set_comm_status(self, status: CommStatus) -> None:
        """Publish the channel's health, used for the DEGRADED decision."""
        self._comm = status

    @property
    def comm_status(self) -> CommStatus:
        return self._comm

    @property
    def diagnostics(self) -> FusionDiagnostics:
        return self._diagnostics

    @property
    def radar_diagnostics(self):
        return self._radar_estimator.diagnostics

    @property
    def association_rate(self) -> float:
        return self._radar_estimator.association_rate

    def set_predecessor_id(self, predecessor_id: Optional[int]) -> None:
        self._predecessor_id = predecessor_id

    def reset(self) -> None:
        self._radar_estimator.reset()
        self._latest = None
        self._comm = CommStatus(t=0.0, quality=CommQuality.LOST)
        self._diagnostics = FusionDiagnostics()

    def __repr__(self) -> str:  # pragma: no cover - diagnostic
        return f"FusedStateEstimator(ego={self._ego.name})"
