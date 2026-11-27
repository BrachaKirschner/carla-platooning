"""Leader and follower agents for the platoon control pipeline."""

from __future__ import annotations

import math
from typing import Any, Optional, Tuple

from platoon.config.schema import RootConfig
from platoon.core.enums import BehaviorMode, CommQuality, DataSource, PlatoonRole
from platoon.comms.transmitter import V2VTransmitter

from platoon.core.types import (
    CommStatus,
    ControlCommand,
    SimSnapshot,
)
from platoon.control.lateral import PurePursuitController
from platoon.control.cacc import (
    CACCLongitudinalController,
    build_longitudinal_controller,
)
from platoon.control.longitudinal import PIDLongitudinalController
from platoon.control.mapper import ControlMapper
from platoon.control.path import CooperativePath, LaneCentrePath
from platoon.control.fsm import BehaviorStateMachine, FSMContext
from platoon.control.planner import CommAwarePlanner, FixedModePlanner
from platoon.control.safety import build_safety_monitor
from platoon.control.spacing import build_spacing_policy
from platoon.estimation.ground_truth import GroundTruthEstimator
from platoon.estimation.fusion import FusedStateEstimator
from platoon.estimation.sensor_estimator import SensorStateEstimator
from platoon.scenarios.leader_profile import LeaderProfile
from platoon.sensors.gnss import geodetic_to_local
from platoon.telemetry.console import get_logger
from platoon.telemetry.telemetry import TelemetryRecord
from platoon.vehicles.vehicle import Vehicle

__all__ = ["FollowerAgent", "LeaderAgent"]

_log = get_logger(__name__)

#: Geodetic reference for GNSS-to-local conversion: world origin (0, 0, 0) maps to (lat,
#: lon, alt) = (0, 0, 0). This matches both the offline GNSS fake
#: (tests/fakes/fake_carla.py) and CARLA's own default OpenDRIVE geo-reference, which is
#: (0, 0) unless a map's header overrides it.
_GNSS_REFERENCE = (0.0, 0.0, 0.0)


def _gnss_position(sensors) -> Optional[Tuple[float, float, float]]:
    """The sender's own GNSS-derived position, or ``None`` without a fix."""
    if sensors is None:
        return None
    sample = sensors.gnss_sample()
    if sample is None:
        return None
    return geodetic_to_local(
        sample.latitude, sample.longitude, sample.altitude, _GNSS_REFERENCE
    )


class _BaseAgent:
    """Shared plumbing: jerk estimation and telemetry assembly."""

    #: Corner frequency of the comfort-band acceleration filter, Hz. The platoon's
    #: closed-loop content is below roughly 0.5 Hz; CARLA's engine, gearbox and finite-
    #: difference acceleration ripple is concentrated above it.
    _JERK_COMFORT_HZ = 0.5
    # CARLA can publish a one-frame impulse when set_target_velocity() is used
    # during initialization. It is not a road-vehicle acceleration and must not
    # seed either jerk estimate. Real controller/safety accelerations in this
    # project are bounded well below this value; collision state is reported
    # independently by the collision sensor.
    _ACCELERATION_SANITY_LIMIT = 15.0

    def __init__(self, vehicle: Vehicle, config: RootConfig) -> None:
        self._vehicle = vehicle
        self._config = config
        self._previous_accel: Optional[float] = None
        self._filtered_accel = 0.0
        self._jerk = 0.0
        self._jerk_comfort = 0.0
        self._last_command = ControlCommand.neutral()

    def _update_jerk(self, accel: float, dt: float) -> float:
        """Update both jerk measures. Returns the raw one."""
        if (
                dt <= 0.0
                or not math.isfinite(accel)
                or abs(accel) > self._ACCELERATION_SANITY_LIMIT
        ):
            self._previous_accel = None
            self._filtered_accel = 0.0
            self._jerk = 0.0
            self._jerk_comfort = 0.0
            return self._jerk

        if self._previous_accel is None:
            self._jerk = 0.0
            self._filtered_accel = accel
            self._jerk_comfort = 0.0
        else:
            self._jerk = (accel - self._previous_accel) / dt
            tau = 1.0 / (2.0 * math.pi * self._JERK_COMFORT_HZ)
            alpha = dt / (tau + dt)
            previous_filtered = self._filtered_accel
            self._filtered_accel += alpha * (accel - self._filtered_accel)
            self._jerk_comfort = (self._filtered_accel - previous_filtered) / dt
        self._previous_accel = accel
        return self._jerk

    @property
    def vehicle(self) -> Vehicle:
        return self._vehicle

    def reset(self) -> None:
        self._previous_accel = None
        self._filtered_accel = 0.0
        self._jerk = 0.0
        self._jerk_comfort = 0.0
        self._last_command = ControlCommand.neutral()


class LeaderAgent(_BaseAgent):
    """Drive the leader along a scripted speed profile and lane-center path."""

    def __init__(
            self,
            vehicle: Vehicle,
            config: RootConfig,
            carla_map: Any,
            profile_start_time: float = 0.0,
            channel=None,
            sensors=None,
    ) -> None:
        super().__init__(vehicle, config)
        self._channel = channel
        self._transmitter = (
            V2VTransmitter(vehicle.id, config.platoon.platoon_id, config.v2v,
                           role=PlatoonRole.LEADER)
            if channel is not None else None
        )
        self._profile = LeaderProfile(config.leader, start_time=profile_start_time)
        if config.leader.use_autopilot:
            _log.warning(
                "leader.use_autopilot is no longer supported; using the project's "
                "leader controller for the %s profile.", config.leader.profile,
            )
        self._sensors = sensors
        self._estimator = GroundTruthEstimator(vehicle, predecessor=None)
        self._mapper = ControlMapper(config.control.mapper)
        self._lateral = PurePursuitController(config.control.lateral)
        self._path = LaneCentrePath(carla_map, config.control.lateral)
        self._speed_kp = config.control.longitudinal.speed_kp
        self._target_speed = 0.0
        self._last_accel_cmd = 0.0

    def tick(self, snapshot: SimSnapshot) -> TelemetryRecord:
        dt = snapshot.dt
        ego, _ = self._estimator.update(snapshot.sim_time)

        self._target_speed = self._profile.target_speed(snapshot.sim_time)

        # Proportional speed tracking, saturated to the same comfort limits the
        # followers respect, so the leader cannot demand a maneuver the
        # platoon is structurally unable to follow.
        cfg = self._config.control.longitudinal
        commanded = self._profile.target_accel(snapshot.sim_time)
        if commanded is not None:
            # The brake profile commands deceleration directly; see
            # LeaderProfile.target_accel for why the speed loop cannot realize
            # it. The emergency limit applies, not the comfort one -- this
            # input is meant to be hard.
            if self._profile.name == "sine":
                commanded += self._speed_kp * (self._target_speed - ego.speed)
            desired_accel = max(-cfg.emergency_decel, min(cfg.max_accel, commanded))
        else:
            desired_accel = self._speed_kp * (self._target_speed - ego.speed)
            desired_accel = max(-cfg.max_decel, min(cfg.max_accel, desired_accel))

        # Rate-limit the leader's own acceleration. A step in the *speed*
        # setpoint must not become a step in acceleration: real drivetrains
        # cannot, and a platoon asked to follow one is being measured against
        # an input it could never track. The "brake" profile is exempt by
        # design -- it is meant to be a hard input.
        if self._profile.name != "brake":
            max_delta = self._config.leader.max_jerk * dt
            delta = desired_accel - self._last_accel_cmd
            if abs(delta) > max_delta:
                desired_accel = self._last_accel_cmd + math.copysign(max_delta, delta)
        self._last_accel_cmd = desired_accel

        steer = self._lateral.compute(ego, self._path, dt)
        command = self._mapper.to_command(desired_accel, steer, ego, dt)
        self._vehicle.apply_control(command)
        applied = self._vehicle.last_command
        self._last_command = command

        jerk = self._update_jerk(ego.accel, dt)
        return TelemetryRecord(
            tick=snapshot.tick,
            sim_time=snapshot.sim_time,
            frame=snapshot.frame,
            dt=dt,
            vehicle_id=self._vehicle.id,
            platoon_index=0,
            role=str(PlatoonRole.LEADER),
            x=ego.position[0], y=ego.position[1], z=ego.position[2],
            heading=ego.heading,
            speed=ego.speed,
            accel=ego.accel,
            jerk=jerk,
            jerk_comfort=self._jerk_comfort,
            yaw_rate=ego.yaw_rate,
            target_gap=None,
            gap=None,
            desired_accel=desired_accel,
            # Log the applied pedals after throttle/brake arbitration.
            throttle=applied.throttle,
            brake=applied.brake,
            steer=applied.steer,
            safety_override=False,
            mode=str(BehaviorMode.PLATOON_FOLLOW),
            emergency=False,
            decision_reason=f"profile:{self._profile.name}",
            cross_track_error=self._lateral.diagnostics.cross_track_error,
            path_available=self._lateral.diagnostics.path_available,
            lookahead_distance=self._lateral.diagnostics.lookahead_distance,
            speed_truth=ego.speed,
            source_mask=int(DataSource.GROUND_TRUTH),
            collision=(self._sensors.collided() if self._sensors else None),
            compute_ms=snapshot.compute_time * 1000.0,
        )

    def transmit(self, now: float, receivers) -> None:
        """Broadcast the leader's state if a transmission is due."""
        if self._transmitter is None or self._channel is None:
            return
        if not self._transmitter.should_send(now):
            return
        ego = self._estimator.update(now)[0]
        self._channel.send(
            self._transmitter.build(
                now, ego, gnss_position=_gnss_position(self._sensors)
            ),
            now,
            receivers,
        )

    @property
    def transmitter(self):
        return self._transmitter

    @property
    def profile(self) -> LeaderProfile:
        return self._profile

    def set_profile(self, leader_config, start_time: float) -> None:
        """Give the leader a new speed programme from ``start_time`` onwards."""
        self._profile = LeaderProfile(leader_config, start_time=start_time)

    @property
    def target_speed(self) -> float:
        return self._target_speed

    def reset(self) -> None:
        super().reset()
        self._last_accel_cmd = 0.0
        self._target_speed = 0.0
        if self._transmitter is not None:
            self._transmitter.reset()
        self._mapper.reset()
        self._lateral.reset()
        self._path.reset()
        self._estimator.reset()


class FollowerAgent(_BaseAgent):
    """Regulates the gap to its predecessor and tracks its trail."""

    def __init__(
            self,
            vehicle: Vehicle,
            predecessor: Vehicle,
            config: RootConfig,
            carla_map: Any,
            sensors=None,
            channel=None,
    ) -> None:
        super().__init__(vehicle, config)
        self._predecessor = predecessor
        self._sensors = sensors
        self._channel = channel

        self._spacing = build_spacing_policy(config.spacing)
        # The selected estimator supplies longitudinal state. Simulator truth
        # for the assigned predecessor is retained only as a diagnostic reference.
        self._truth = GroundTruthEstimator(vehicle, predecessor)
        estimator_kind = config.estimation.estimator
        perception_source = config.estimation.perception_source
        if estimator_kind in ("sensor", "fused"):
            if sensors is None:
                raise ValueError(
                    f"{vehicle.name}: estimation.estimator={estimator_kind!r} but no "
                    f"sensor suite was attached; check sensors.{perception_source}.enabled "
                    "and the SensorFactory wiring"
                )
        # Use the mount and noise model of the selected range sensor.
        if perception_source == "lidar":
            sensor_mount_x = config.sensors.lidar.location[0]
            sensor_mount_height = config.sensors.lidar.location[2]
            sensor_range_noise_std = config.sensors.lidar.noise_stddev
        else:
            sensor_mount_x = config.sensors.radar.location[0]
            sensor_mount_height = config.sensors.radar.location[2]
            sensor_range_noise_std = config.sensors.radar.range_noise_std
        if estimator_kind == "fused":
            if channel is None:
                raise ValueError(
                    f"{vehicle.name}: estimation.estimator='fused' but no V2V "
                    "channel was supplied; check v2v.enabled and the pipeline wiring"
                )
            self._estimator = FusedStateEstimator(
                vehicle, sensors, config.estimation, config.v2v,
                predecessor_id=predecessor.id,
                sensor_mount_x=sensor_mount_x,
                sensor_range_noise_std=sensor_range_noise_std,
                sensor_mount_height=sensor_mount_height,
                perception_source=perception_source,
            )
        elif estimator_kind == "sensor":
            self._estimator = SensorStateEstimator(
                vehicle, sensors, config.estimation,
                sensor_mount_x=sensor_mount_x,
                sensor_range_noise_std=sensor_range_noise_std,
                sensor_mount_height=sensor_mount_height,
                perception_source=perception_source,
            )
        else:
            self._estimator = self._truth

        # The transmitter exists whenever a channel does: every follower is
        # also a sender in the predecessor topology.
        self._transmitter = (
            V2VTransmitter(vehicle.id, config.platoon.platoon_id, config.v2v,
                           role=PlatoonRole.FOLLOWER)
            if channel is not None else None
        )
        # The speed margin gives the follower authority to close a gap.
        planner_kind = config.control.planner
        set_speed = config.platoon.follower_speed_limit_ms
        if planner_kind == "fsm":
            self._planner = BehaviorStateMachine(
                config.spacing,
                config.platoon,
                config.v2v,
                target_speed=set_speed,
                initial_mode=(
                    BehaviorMode.JOIN
                    if config.lifecycle.enabled and config.lifecycle.start_unjoined
                    else BehaviorMode.PLATOON_FOLLOW
                ),
            )
        elif planner_kind == "comm_aware" and channel is not None:
            self._planner = CommAwarePlanner(
                config.spacing,
                target_speed=set_speed,
                degrade_after_s=config.v2v.degrade_after_s,
                recover_after_s=config.v2v.recover_after_s,
                gap_transition_rate=config.v2v.gap_transition_rate_ms,
            )
        else:
            # No link, or the "no tactical logic" control condition.
            self._planner = FixedModePlanner(self._spacing, target_speed=set_speed)

        #: Predecessor id last seen, so a change of target can be detected --
        #: the primary cut-in signature (see control/fsm.py).
        self._last_predecessor_id: Optional[int] = None
        self._fsm_context = FSMContext()
        self._joined = False
        self._abort_requested = False
        # Select PID or CACC from the scenario configuration.
        self._longitudinal = build_longitudinal_controller(
            config.control.longitudinal, headway=self._spacing.headway
        )
        self._mapper = ControlMapper(config.control.mapper)
        self._lateral = PurePursuitController(config.control.lateral)
        self._path = CooperativePath(
            carla_map,
            config.control.lateral,
            predecessor.id,
            config.v2v.timeout_s,
        )
        self._safety = build_safety_monitor(
            config.control.safety_monitor, config.control.safety,
            config.simulation.fixed_delta_seconds,
        )

    def tick(self, snapshot: SimSnapshot) -> TelemetryRecord:
        dt = snapshot.dt

        now = snapshot.sim_time

        # JOIN and ABORT use sensor-only ACC. A transition out of JOIN enables
        # fusion on the next tick; entry into ABORT disables CACC immediately.
        cooperation_enabled = not (
                isinstance(self._planner, BehaviorStateMachine)
                and self._planner.mode in (BehaviorMode.JOIN, BehaviorMode.ABORT)
        )
        if hasattr(self._estimator, "set_cooperation_enabled"):
            self._estimator.set_cooperation_enabled(cooperation_enabled)

        # The channel clamps latency above zero, so packets sent earlier in
        # this pipeline tick cannot be received until a later simulation tick.
        messages = []
        comm = CommStatus(t=now, quality=CommQuality.LOST)
        if self._channel is not None:
            messages = self._channel.receive(self._vehicle.id, now)
            comm = self._channel.status(self._vehicle.id, now)
            if hasattr(self._estimator, "set_comm_status"):
                self._estimator.set_comm_status(comm)
        self._path.update(messages)

        # 1. estimate
        self._estimator.predict(dt)
        ego, rel = self._estimator.update(now, v2v_messages=messages)

        # This reference describes the assigned predecessor. During a cut-in,
        # the errors below are accuracy measures only while that vehicle remains tracked.
        truth_ego, truth_rel = (
            (ego, rel) if self._estimator is self._truth
            else self._truth.update(now)
        )

        # 2. plan. The headway may change here, so update the controller too.
        if isinstance(self._planner, BehaviorStateMachine):
            fusion = (
                self._estimator.diagnostics
                if isinstance(self._estimator, FusedStateEstimator) else None
            )
            # A change of tracked predecessor is the primary cut-in signature;
            # the cross-check residual is the secondary, positive one.
            target_changed = (
                    rel.has_target
                    and rel.predecessor_id is not None
                    and self._last_predecessor_id is not None
                    and rel.predecessor_id != self._last_predecessor_id
            )
            if rel.predecessor_id is not None:
                self._last_predecessor_id = rel.predecessor_id
            self._fsm_context = FSMContext(
                target_changed=target_changed,
                cross_check_residual=(
                    fusion.cross_check_residual
                    if fusion and not math.isnan(fusion.cross_check_residual)
                    else 0.0
                ),
                joined=self._joined,
                abort_requested=self._abort_requested,
                safety_override_active=self._safety.active,
                vehicle_length=self._vehicle.length,
                now=now,
            )
            decision = self._planner.decide(ego, rel, comm, self._fsm_context)
            self._longitudinal.set_headway(self._planner.headway)
            if isinstance(self._longitudinal, CACCLongitudinalController):
                self._longitudinal.set_cooperation_enabled(
                    decision.mode not in (BehaviorMode.JOIN, BehaviorMode.ABORT)
                )
            # The FSM leaves JOIN only after both the wider formation gap and
            # relative speed have settled.  Latch membership on that guarded
            # transition rather than on the moving/ramped target gap.
            if (
                    not self._joined
                    and self._planner.mode is BehaviorMode.PLATOON_FOLLOW
            ):
                self._joined = True
        else:
            decision = self._planner.decide(ego, rel, comm)
            if isinstance(self._planner, CommAwarePlanner):
                self._longitudinal.set_headway(self._planner.headway)

        # 3. control
        desired_accel = self._longitudinal.compute(ego, rel, decision, dt)
        steer = self._lateral.compute(ego, self._path, dt)

        # 4. map to pedals
        command = self._mapper.to_command(desired_accel, steer, ego, dt)

        # 5. govern
        command, overridden = self._safety.govern(command, ego, rel)
        # The governor's pedals, not the mapper's, are what the vehicle gets
        # on an overridden tick -- so the deceleration measured next tick is
        # the governor's doing. Telling the mapper stops it diagnosing its own
        # model from someone else's braking.
        self._mapper.note_external_override(overridden)
        if getattr(self._safety, "abort_recommended", False):
            # Past the gap where spacing control can recover, the platoon must
            # dissolve rather than keep regulating. The governor detects it;
            # the planner acts on it without weakening the independent governor.
            self._abort_requested = True

        # 6. actuate
        self._vehicle.apply_control(command)
        applied = self._vehicle.last_command
        self._last_command = command

        # 7. record
        jerk = self._update_jerk(ego.accel, dt)
        diag = self._longitudinal.diagnostics
        estimator_diag = getattr(self._estimator, "radar_diagnostics", None)
        if estimator_diag is None:
            estimator_diag = getattr(self._estimator, "diagnostics", None)
        fusion_diag = (
            self._estimator.diagnostics
            if isinstance(self._estimator, FusedStateEstimator) else None
        )
        return TelemetryRecord(
            tick=snapshot.tick,
            sim_time=snapshot.sim_time,
            frame=snapshot.frame,
            dt=dt,
            vehicle_id=self._vehicle.id,
            platoon_index=self._vehicle.platoon_index,
            role=str(PlatoonRole.FOLLOWER),
            x=ego.position[0], y=ego.position[1], z=ego.position[2],
            heading=ego.heading,
            speed=ego.speed,
            accel=ego.accel,
            jerk=jerk,
            jerk_comfort=self._jerk_comfort,
            yaw_rate=ego.yaw_rate,
            predecessor_id=rel.predecessor_id,
            gap=rel.gap,
            target_gap=decision.target_gap,
            gap_error=diag.gap_error,
            urgent=diag.urgent,
            feedforward_accel=diag.ff_term,
            feedforward_gain=(
                self._longitudinal.feedforward_gain
                if isinstance(self._longitudinal, CACCLongitudinalController)
                else 0.0
            ),
            range_rate=rel.range_rate,
            predecessor_speed=rel.predecessor_speed,
            predecessor_accel=rel.predecessor_accel,
            time_headway=rel.time_headway(ego.speed),
            ttc=rel.time_to_collision(),
            lateral_offset=rel.lateral_offset,
            cross_track_error=self._lateral.diagnostics.cross_track_error,
            path_available=self._lateral.diagnostics.path_available,
            lookahead_distance=self._lateral.diagnostics.lookahead_distance,
            gap_truth=truth_rel.gap if truth_rel.has_target else None,
            speed_truth=truth_ego.speed,
            gap_estimate_error=(
                rel.gap - truth_rel.gap
                if rel.has_target and truth_rel.has_target else None
            ),
            range_rate_truth=truth_rel.range_rate if truth_rel.has_target else None,
            range_rate_estimate_error=(
                rel.range_rate - truth_rel.range_rate
                if rel.has_target and truth_rel.has_target else None
            ),
            radar_detections=estimator_diag.detections if estimator_diag else None,
            radar_after_clutter=estimator_diag.after_clutter if estimator_diag else None,
            radar_after_gating=estimator_diag.after_gating if estimator_diag else None,
            radar_clusters=estimator_diag.clusters if estimator_diag else None,
            target_associated=estimator_diag.associated if estimator_diag else None,
            association_misses=(
                estimator_diag.consecutive_misses if estimator_diag else None
            ),
            raw_gap=(
                estimator_diag.raw_gap
                if estimator_diag and not math.isnan(estimator_diag.raw_gap) else None
            ),
            gap_std=estimator_diag.gap_std if estimator_diag else None,
            desired_accel=desired_accel,
            # Log the applied pedals after throttle/brake arbitration.
            throttle=applied.throttle,
            brake=applied.brake,
            steer=applied.steer,
            safety_override=overridden,
            mode=str(decision.mode),
            mode_transitions=(
                self._planner.transitions
                if hasattr(self._planner, "transitions") else None
            ),
            rapid_transitions=(
                self._planner.rapid_transitions
                if hasattr(self._planner, "rapid_transitions") else None
            ),
            emergency=decision.emergency,
            decision_reason=decision.reason,
            source_mask=rel.source,
            staleness=rel.staleness,
            v2v_quality=str(comm.quality),
            v2v_age=None if math.isinf(comm.age) else comm.age,
            v2v_latency=comm.latency,
            v2v_received=comm.messages_received,
            v2v_dropped=comm.messages_dropped,
            v2v_used=fusion_diag.v2v_used if fusion_diag else None,
            v2v_extrapolation_s=fusion_diag.extrapolation_s if fusion_diag else None,
            cross_check_residual=(
                fusion_diag.cross_check_residual
                if fusion_diag and not math.isnan(fusion_diag.cross_check_residual)
                else None
            ),
            commanded_headway=(
                self._planner.headway
                if hasattr(self._planner, "headway") else None
            ),
            degraded=(
                self._planner.degraded
                if hasattr(self._planner, "degraded") else None
            ),
            collision=(self._sensors.collided() if self._sensors else None),
            compute_ms=snapshot.compute_time * 1000.0,
        )

    # accessors
    @property
    def longitudinal(self) -> PIDLongitudinalController:
        return self._longitudinal

    @property
    def lateral(self) -> PurePursuitController:
        return self._lateral

    @property
    def mapper(self) -> ControlMapper:
        return self._mapper

    @property
    def safety(self) -> Any:
        return self._safety

    @property
    def path(self) -> CooperativePath:
        return self._path

    @property
    def spacing(self) -> Any:
        return self._spacing

    @property
    def estimator(self):
        return self._estimator

    @property
    def planner(self):
        return self._planner

    def request_abort(self) -> None:
        """Request ABORT for the next planner decision."""
        self._abort_requested = True

    def request_rejoin(self) -> None:
        """Clear an abort request so the planner can form up again."""
        self._abort_requested = False
        self._joined = False

    @property
    def transmitter(self):
        return self._transmitter

    def transmit(self, now: float, receivers) -> None:
        """Broadcast this vehicle's simulated ego state when a message is due."""
        if self._transmitter is None or self._channel is None:
            return
        if not self._transmitter.should_send(now):
            return
        ego = self._truth.update(now)[0]
        gnss_position = _gnss_position(self._sensors)
        self._channel.send(
            self._transmitter.build(now, ego, gnss_position=gnss_position), now, receivers
        )

    def reset(self) -> None:
        super().reset()
        self._longitudinal.reset()
        self._mapper.reset()
        self._lateral.reset()
        self._path.reset()
        self._estimator.reset()
        if self._estimator is not self._truth:
            self._truth.reset()
        self._planner.reset()
        self._joined = False
        self._abort_requested = False
        self._last_predecessor_id = None
        self._fsm_context = FSMContext()
        self._safety.reset()
        if self._transmitter is not None:
            self._transmitter.reset()
