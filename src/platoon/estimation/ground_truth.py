"""Ground-truth state estimation.

Phase 1 has no sensors, so the pipeline is fed with exact simulator state. The
important discipline is that it is fed **through the estimator interface**
rather than by having the controller read the vehicle directly. Two
consequences:

* Phase 2 and 3 swap in the real estimator with no change to any controller,
  planner or agent.
* Ground truth remains available afterwards as the *reference* against which
  estimator error is measured, which is what the Phase 2 evaluation reports.

The estimator satisfies :class:`platoon.core.interfaces.StateEstimator`, so
``predict``/``update`` already have the shape a Kalman filter needs; here
``predict`` is simply a no-op because the measurement is exact and
instantaneous.

Once sensing exists, ground truth must never reach a controller again: results
from a controller reading exact state describe a system that cannot be built.
"""

from __future__ import annotations

from typing import Iterable, Optional, Sequence, Tuple

from platoon.core.enums import DataSource
from platoon.core.types import EgoState, RelativeState, V2VMessage
from platoon.utils.geometry import longitudinal_projection, signed_lateral_offset

__all__ = ["GroundTruthEstimator"]


class GroundTruthEstimator:
    """Exact ego and relative state, read directly from the simulator."""

    def __init__(self, ego_vehicle, predecessor=None) -> None:
        """
        Args:
            ego_vehicle: The :class:`~platoon.vehicles.vehicle.Vehicle` this
                estimator belongs to.
            predecessor: The vehicle ahead, or ``None`` for the leader.
        """
        self._ego = ego_vehicle
        self._predecessor = predecessor
        self._last: Optional[Tuple[EgoState, RelativeState]] = None

    # -- interface ---------------------------------------------------------- #
    def predict(self, dt: float) -> None:
        """No-op: the measurement is exact and available every tick."""

    def update(
        self,
        now: float,
        ego_measurements: Optional[object] = None,
        sensor_measurements: Optional[Iterable[object]] = None,
        v2v_messages: Optional[Sequence[V2VMessage]] = None,
    ) -> Tuple[EgoState, RelativeState]:
        ego = self._ego.get_ground_truth(now)

        if self._predecessor is None:
            # The leader has no predecessor. The infinite-gap sentinel keeps
            # the type total, so downstream code never branches on None.
            relative = RelativeState.no_target(
                now, source=int(DataSource.GROUND_TRUTH)
            )
            self._last = (ego, relative)
            return ego, relative

        predecessor = self._predecessor.get_ground_truth(now)
        gap = self._ego.gap_to(self._predecessor)

        # Range rate as the longitudinal component of the relative velocity,
        # projected onto the ego's heading. Computing it analytically rather
        # than by differencing successive gaps avoids injecting a one-tick
        # delay and quantisation noise into the controller's damping term --
        # which is exactly the term that would then need de-tuning to hide it.
        relative_velocity = (
            predecessor.velocity[0] - ego.velocity[0],
            predecessor.velocity[1] - ego.velocity[1],
        )
        range_rate = longitudinal_projection(relative_velocity, ego.heading)

        relative = RelativeState(
            t=now,
            gap=gap,
            range_rate=range_rate,
            predecessor_speed=predecessor.speed,
            predecessor_accel=predecessor.accel,
            predecessor_id=self._predecessor.id,
            lateral_offset=signed_lateral_offset(
                ego.xy, ego.heading, predecessor.xy
            ),
            valid_sensor=True,
            valid_v2v=False,
            source=int(DataSource.GROUND_TRUTH),
            staleness=0.0,
        )
        self._last = (ego, relative)
        return ego, relative

    # -- accessors ---------------------------------------------------------- #
    @property
    def last(self) -> Optional[Tuple[EgoState, RelativeState]]:
        return self._last

    @property
    def predecessor(self):
        return self._predecessor

    def set_predecessor(self, predecessor) -> None:
        """Re-target the estimator, for cut-in re-association in Phase 5."""
        self._predecessor = predecessor

    def reset(self) -> None:
        self._last = None

    def __repr__(self) -> str:  # pragma: no cover - diagnostic
        target = self._predecessor.name if self._predecessor else "none"
        return f"GroundTruthEstimator(ego={self._ego.name}, predecessor={target})"
