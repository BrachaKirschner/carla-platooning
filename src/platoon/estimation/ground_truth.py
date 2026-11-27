"""Ground-truth state estimation."""

from __future__ import annotations

from typing import Iterable, Optional, Sequence, Tuple

from platoon.core.enums import DataSource
from platoon.core.types import EgoState, RelativeState, V2VMessage
from platoon.utils.geometry import signed_lateral_offset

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

    # interface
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

        # Longitudinal range rate along the lane is the difference in scalar
        # forward speeds. Projecting the predecessor's world velocity onto the
        # follower's heading is only valid on a straight: on Town04's tight
        # highway bend two equally fast trucks separated by one headway differ
        # in heading by ~45 degrees. The projection then reports several m/s of
        # false closing, commands needless braking, and opens a 40-60 m gap.
        #
        # This is the exact derivative of along-path separation for vehicles
        # following the same lane. It is analytic (so it retains the no-delay,
        # no-quantisation property) and remains zero for equal-speed vehicles
        # through a curve.
        range_rate = predecessor.speed - ego.speed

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

    # accessors
    @property
    def last(self) -> Optional[Tuple[EgoState, RelativeState]]:
        return self._last

    @property
    def predecessor(self):
        return self._predecessor

    def set_predecessor(self, predecessor) -> None:
        """Re-target the estimator, for cut-in re-association in Safety scenarios."""
        self._predecessor = predecessor

    def reset(self) -> None:
        self._last = None

    def __repr__(self) -> str:  # pragma: no cover - diagnostic
        target = self._predecessor.name if self._predecessor else "none"
        return f"GroundTruthEstimator(ego={self._ego.name}, predecessor={target})"
