"""Structural interfaces for every swappable pipeline stage.

``typing.Protocol`` is used rather than abstract base classes on purpose:
implementations do not need to inherit from anything, so a controller can be
written as a plain class (or even a closure-backed object) and still satisfy
the interface. This keeps the ablation harness in Phase 6 trivial -- swapping
``PIDLongitudinalController`` for ``CACCLongitudinalController`` is a config
string change, with no inheritance graph to negotiate.

Every protocol is ``@runtime_checkable`` so the composition root can assert
wiring correctness at start-up rather than failing mid-run.
"""

from __future__ import annotations

from typing import Iterable, Optional, Protocol, Sequence, runtime_checkable

from platoon.core.types import (
    CommStatus,
    ControlCommand,
    Decision,
    EgoState,
    RelativeState,
    SimSnapshot,
    V2VMessage,
)

__all__ = [
    "Tickable",
    "Resettable",
    "Sensor",
    "StateEstimator",
    "BehaviorPlanner",
    "LongitudinalController",
    "LateralController",
    "ControlMapper",
    "SafetyMonitor",
    "SpacingPolicy",
    "V2VChannel",
    "PathProvider",
    "TelemetrySink",
]


@runtime_checkable
class Tickable(Protocol):
    """Anything advanced once per fixed-rate simulation step."""

    def tick(self, snapshot: SimSnapshot) -> None: ...


@runtime_checkable
class Resettable(Protocol):
    """Anything with internal state that must be cleared between runs.

    Repetitions across seeds (Phase 6) reuse objects; without an explicit
    reset contract, integrator windup or filter covariance leaks from one
    repetition into the next and quietly biases the statistics.
    """

    def reset(self) -> None: ...


# --------------------------------------------------------------------------- #
# Sensing (Phase 2)
# --------------------------------------------------------------------------- #
@runtime_checkable
class Sensor(Protocol):
    """A CARLA sensor wrapper exposing its latest timestamped measurement."""

    @property
    def name(self) -> str: ...

    def latest(self) -> Optional[object]:
        """Most recent measurement, or ``None`` if none has arrived yet."""
        ...

    def destroy(self) -> None: ...


# --------------------------------------------------------------------------- #
# Communication (Phase 3)
# --------------------------------------------------------------------------- #
@runtime_checkable
class V2VChannel(Protocol):
    """Simulated V2V medium: latency, jitter and loss.

    CARLA models no communication, so the channel is ours to define. It must
    be *seeded and deterministic*: a dropout pattern that changes between runs
    makes the degradation sweep unreproducible.
    """

    def send(self, msg: V2VMessage, now: float) -> None: ...

    def receive(self, receiver_id: int, now: float) -> Sequence[V2VMessage]:
        """Messages whose delivery time has arrived by ``now``."""
        ...

    def status(self, receiver_id: int, now: float) -> CommStatus: ...


# --------------------------------------------------------------------------- #
# Estimation (Phase 3)
# --------------------------------------------------------------------------- #
@runtime_checkable
class StateEstimator(Protocol):
    """Fuses asynchronous sensor and V2V data into one time-aligned state."""

    def predict(self, dt: float) -> None:
        """Propagate the internal state forward by ``dt``."""
        ...

    def update(
        self,
        now: float,
        ego_measurements: Optional[object] = None,
        sensor_measurements: Optional[Iterable[object]] = None,
        v2v_messages: Optional[Sequence[V2VMessage]] = None,
    ) -> tuple[EgoState, RelativeState]:
        """Correct with all measurements valid at ``now`` and return the state."""
        ...


# --------------------------------------------------------------------------- #
# Decision (Phase 5)
# --------------------------------------------------------------------------- #
@runtime_checkable
class SpacingPolicy(Protocol):
    """Maps ego speed to the desired bumper-to-bumper gap.

    Isolated from the controller because the *policy* determines string
    stability while the *controller* determines tracking performance. Phase 6
    ablates them independently.
    """

    def desired_gap(self, ego_speed: float) -> float: ...

    @property
    def headway(self) -> float:
        """Time headway in seconds; 0.0 for a constant-distance policy."""
        ...


@runtime_checkable
class BehaviorPlanner(Protocol):
    """Tactical FSM selecting mode and setpoints."""

    def decide(
        self,
        ego: EgoState,
        rel: RelativeState,
        comm: CommStatus,
    ) -> Decision: ...


@runtime_checkable
class SafetyMonitor(Protocol):
    """Independent governor with authority to override any command.

    Deliberately *not* part of the controller: keeping the safety layer
    independent of the component under test means a controller bug shows up
    as degraded tracking, never as a collision, and the safety envelope stays
    constant across every experimental condition.
    """

    def govern(
        self,
        command: ControlCommand,
        ego: EgoState,
        rel: RelativeState,
    ) -> tuple[ControlCommand, bool]:
        """Return the (possibly overridden) command and whether it intervened."""
        ...


# --------------------------------------------------------------------------- #
# Control (Phase 4)
# --------------------------------------------------------------------------- #
@runtime_checkable
class LongitudinalController(Protocol):
    """Gap regulation. Returns a *desired acceleration*, not a throttle value.

    The separation matters: the control law is expressed in physical units and
    is therefore comparable across vehicles and analysable for string
    stability, while the nonlinear inversion to pedal positions lives in
    ``ControlMapper``.
    """

    def compute(
        self,
        ego: EgoState,
        rel: RelativeState,
        decision: Decision,
        dt: float,
    ) -> float: ...


@runtime_checkable
class PathProvider(Protocol):
    """Supplies the path the lateral controller tracks (Phase 4)."""

    def lookahead_point(
        self, ego: EgoState, lookahead_distance: float
    ) -> Optional[tuple[float, float]]: ...


@runtime_checkable
class LateralController(Protocol):
    """Path tracking. Returns a normalised steering command in [-1, 1]."""

    def compute(self, ego: EgoState, path: PathProvider, dt: float) -> float: ...


@runtime_checkable
class ControlMapper(Protocol):
    """Inverts desired acceleration into throttle/brake.

    CARLA's throttle-to-acceleration relation is nonlinear and speed- and
    gear-dependent, so this is a calibrated feedforward map plus a correcting
    inner loop -- not a proportional scaling.
    """

    def to_command(
        self,
        desired_accel: float,
        steer: float,
        ego: EgoState,
        dt: float,
    ) -> ControlCommand: ...


# --------------------------------------------------------------------------- #
# Telemetry
# --------------------------------------------------------------------------- #
@runtime_checkable
class TelemetrySink(Protocol):
    """Destination for per-tick records."""

    def write(self, record: object) -> None: ...

    def flush(self) -> None: ...

    def close(self) -> None: ...
