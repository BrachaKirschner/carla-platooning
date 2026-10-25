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
    Decision,
    EgoState,
    RelativeState,
    SimSnapshot,
)
from platoon.control.lateral import PurePursuitController
from platoon.control.cacc import (
    CACCLongitudinalController,
    build_longitudinal_controller,
)
from platoon.control.longitudinal import PIDLongitudinalController
from platoon.control.mapper import ControlMapper
from platoon.control.path import LaneCentrePath, PredecessorTrailPath
from platoon.control.fsm import BehaviorStateMachine, FSMContext
from platoon.control.planner import CommAwarePlanner, FixedModePlanner
from platoon.control.safety import build_safety_monitor
from platoon.control.spacing import build_spacing_policy
from platoon.estimation.ground_truth import GroundTruthEstimator
from platoon.estimation.fusion import FusedStateEstimator
from platoon.estimation.sensor_estimator import SensorStateEstimator
from platoon.scenarios.leader_profile import LeaderProfile
from platoon.sensors.gnss import geodetic_to_local
from platoon.simulation.world_manager import (
    MAX_SPEED_MARGIN_PERCENT,
    tm_achievable_speed_kmh,
)
from platoon.telemetry.console import get_logger
from platoon.telemetry.telemetry import TelemetryRecord
from platoon.vehicles.vehicle import Vehicle

__all__ = ["FollowerAgent", "LeaderAgent"]

_log = get_logger(__name__)


def diag_gap_error(rel, decision) -> float:
    """Spacing error implied by a decision, for the JOIN completion test."""
    return rel.gap - decision.target_gap


#: Geodetic reference for GNSS-to-local conversion: world origin (0, 0, 0) maps to (lat,
#: lon, alt) = (0, 0, 0). This matches both the offline GNSS fake
#: (tests/fakes/fake_carla.py) and CARLA's own default OpenDRIVE geo-reference, which is
#: (0, 0) unless a map's header overrides it.
_GNSS_REFERENCE = (0.0, 0.0, 0.0)

#: The Traffic Manager's margin clamp, shared with the vehicle factory so the
#: spawn-point preference and this warning can never disagree about what speed
#: a given road can actually carry. See world_manager for the rationale.
_MAX_SPEED_MARGIN_PERCENT = MAX_SPEED_MARGIN_PERCENT

#: OpenDRIVE signal type for a posted speed limit (German StVO 274).
_SPEED_LIMIT_SIGN_TYPE = "274"

#: How far ahead the map is consulted when deciding whether CARLA's reported
#: speed limit is a real reading or its pre-sign placeholder, metres. Short:
#: the question is what THIS stretch is posted at, not what the route becomes.
_POSTED_LIMIT_LOOKAHEAD_M = 200.0

#: Ticks between re-examinations of the reported speed limit while it is still
#: unresolved. The check costs a waypoint lookup and a landmark query, so it
#: does not run every tick; a placeholder resolves as soon as the vehicle
#: passes a sign, which at cruise is a few seconds at most.
_LIMIT_RECHECK_TICKS = 20


def _gnss_position(sensors) -> Optional[Tuple[float, float, float]]:
    """The sender's own GNSS-derived position, or ``None`` without a fix."""
    if sensors is None:
        return None
    sample = sensors.gnss_sample()
    if sample is None:
        return None
    return geodetic_to_local(sample.latitude, sample.longitude, sample.altitude, _GNSS_REFERENCE)


class _BaseAgent:
    """Shared plumbing: jerk estimation and telemetry assembly."""

    #: Corner frequency of the comfort-band acceleration filter, Hz. The platoon's
    #: closed-loop content is below roughly 0.5 Hz; CARLA's engine, gearbox and finite-
    #: difference acceleration ripple is concentrated above it.
    _JERK_COMFORT_HZ = 0.5
    # CARLA can publish a one-frame impulse when set_target_velocity() is used
    # during initialisation. It is not a road-vehicle acceleration and must not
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
            not math.isfinite(accel)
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
    """Drive the leader along a scripted speed profile and lane-centre path."""

    def __init__(
        self,
        vehicle: Vehicle,
        config: RootConfig,
        carla_map: Any,
        profile_start_time: float = 0.0,
        channel=None,
    ) -> None:
        super().__init__(vehicle, config)
        self._channel = channel
        self._transmitter = (
            V2VTransmitter(vehicle.id, config.platoon.platoon_id, config.v2v,
                           role=PlatoonRole.LEADER)
            if channel is not None else None
        )
        self._profile = LeaderProfile(config.leader, start_time=profile_start_time)
        # CARLA autopilot controls the pedals as well as steering, so it cannot
        # execute the project's speed profiles accurately.
        requested = bool(config.leader.use_autopilot)
        self._autopilot = False
        if requested:
            _log.warning(
                "leader.use_autopilot is set, but the Traffic Manager cannot "
                "steer without also taking the pedals, so the leader would not "
                "execute its '%s' speed profile. Driving it with the project's "
                "own lateral controller instead. Set leader.use_autopilot: "
                "false to silence this.", config.leader.profile,
            )
        self._autopilot_engaged = False
        self._last_desired_kmh: Optional[float] = None
        self._traffic_manager: Optional[Any] = None
        self._speed_warned = False
        self._margin_clamp_warned = False
        self._last_road_limit_kmh: Optional[float] = None
        self._slowest_limit_kmh: Optional[float] = None
        #: Reported limit the margin has already been sized from. A reading
        #: rejected as CARLA's pre-sign placeholder never lands here, which is
        #: what allows it to be re-examined rather than latched.
        self._acted_limit_kmh: Optional[float] = None
        self._carla_map = carla_map
        self._estimator = GroundTruthEstimator(vehicle, predecessor=None)
        self._mapper = ControlMapper(config.control.mapper)
        self._lateral = PurePursuitController(config.control.lateral)
        self._path = LaneCentrePath(carla_map, config.control.lateral)
        self._speed_kp = config.control.longitudinal.speed_kp
        self._target_speed = 0.0
        self._last_accel_cmd = 0.0

    def tick(self, snapshot: SimSnapshot) -> TelemetryRecord:
        dt = snapshot.dt
        ego, rel = self._estimator.update(snapshot.sim_time)

        self._target_speed = self._profile.target_speed(snapshot.sim_time)

        # Proportional speed tracking, saturated to the same comfort limits the
        # followers respect, so the leader cannot demand a manoeuvre the
        # platoon is structurally unable to follow.
        if self._autopilot:
            return self._tick_autopilot(snapshot)

        cfg = self._config.control.longitudinal
        commanded = self._profile.target_accel(snapshot.sim_time)
        if commanded is not None:
            # The brake profile commands deceleration directly; see
            # LeaderProfile.target_accel for why the speed loop cannot realise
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
            # The APPLIED pedals, read back after arbitration.
            #
            # Vehicle.apply_control resolves a simultaneous throttle and brake
            # by zeroing the throttle -- brake wins. Logging the pre-arbitration
            # command therefore reported `throttle=1.0` on ticks where the
            # vehicle actually received full BRAKE, which reads as "commanded
            # to accelerate but decelerating" and points diagnosis at the
            # actuator model instead of at the governor. An independent review
            # was misled by exactly this.
            throttle=applied.throttle,
            brake=applied.brake,
            steer=command.steer,
            safety_override=False,
            mode=str(BehaviorMode.PLATOON_FOLLOW),
            emergency=False,
            decision_reason=f"profile:{self._profile.name}",
            cross_track_error=self._lateral.diagnostics.cross_track_error,
            path_available=self._lateral.diagnostics.path_available,
            lookahead_distance=self._lateral.diagnostics.lookahead_distance,
            speed_truth=ego.speed,
            source_mask=int(DataSource.GROUND_TRUTH),
            compute_ms=snapshot.compute_time * 1000.0,
        )

    def _tick_autopilot(self, snapshot) -> "TelemetryRecord":
        """Leader tick: Traffic-Manager STEERING, our own SPEED."""
        now = snapshot.sim_time
        ego, rel = self._estimator.update(now)

        if not self._autopilot_engaged:
            self._engage_autopilot()
        elif snapshot.tick % _LIMIT_RECHECK_TICKS == 0:
            # Sizing the margin ONCE at spawn was wrong: at that moment CARLA
            # may still be reporting its pre-sign placeholder rather than the
            # road, and the running minimum then latched the placeholder for
            # the whole run. Re-examining costs nothing once the reading has
            # settled -- _update_speed_margin short-circuits on an unchanged
            # value -- and lets a placeholder resolve as the platoon moves.
            self._update_speed_margin()

        # Read the Traffic Manager's steering, then override the pedals.
        steer = 0.0
        try:
            steer = float(self._vehicle.actor.get_control().steer)
        except Exception:                      # pragma: no cover - build specific
            steer = 0.0

        cfg = self._config.control.longitudinal
        target_ms = self._profile.target_speed(now)
        commanded = self._profile.target_accel(now)
        if commanded is not None:
            if self._profile.name == "sine":
                commanded += self._speed_kp * (target_ms - ego.speed)
            desired_accel = max(-cfg.emergency_decel,
                                min(cfg.max_accel, commanded))
        elif target_ms is not None:
            desired_accel = self._speed_kp * (target_ms - ego.speed)
            desired_accel = max(-cfg.max_decel, min(cfg.max_accel, desired_accel))
        else:
            desired_accel = 0.0

        command = self._mapper.to_command(desired_accel, steer, ego, snapshot.dt)
        self._vehicle.apply_control(command)
        applied = self._vehicle.last_command

        dt = snapshot.dt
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
            throttle=applied.throttle,
            brake=applied.brake,
            steer=applied.steer,
            desired_accel=desired_accel,
            safety_override=False,
            mode=str(BehaviorMode.PLATOON_FOLLOW),
            emergency=False,
            # The Traffic Manager owns the lane, so cross-track error against
            # our own path query would be meaningless here.
            decision_reason=f"autopilot:{self._profile.name}",
            path_available=True,
        )

    def _engage_autopilot(self) -> None:
        """Enable Traffic Manager control, tolerating API differences."""
        try:
            self._vehicle.actor.set_autopilot(True, self._config.carla.traffic_manager_port)
        except TypeError:                     # older signature without a port
            self._vehicle.actor.set_autopilot(True)
        except Exception as exc:              # pragma: no cover - build specific
            _log.error(
                "could not enable autopilot for the leader (%s). Falling back "
                "to the project's own lane-follower; expect map-dependent "
                "behaviour. Set leader.use_autopilot=false to silence this.",
                exc,
            )
            self._autopilot = False
            return
        # Configure the Traffic Manager for a HIGHWAY PLATOON, not for urban
        # traffic. Its defaults are correct for ordinary driving and wrong here.
        manager = getattr(self, "_traffic_manager", None)
        actor = self._vehicle.actor
        if manager is not None:
            for description, call in (
                # Traffic lights: the leader stopped at a red light 44 s into a
                # highway cruise run, the platoon closed up behind it, and the
                # watchdog aborted. A platooning experiment measures spacing
                # control, not intersection behaviour.
                ("ignore lights",
                 lambda: manager.ignore_lights_percentage(actor, 100.0)),
                ("ignore signs",
                 lambda: manager.ignore_signs_percentage(actor, 100.0)),
                # Lane changes would break the platoon: the followers track the
                # leader's breadcrumb trail, so a lane change becomes a lateral
                # step propagating down the line.
                ("disable auto lane change",
                 lambda: manager.auto_lane_change(actor, False)),
                # Do not let the TM slow for vehicles ahead: the leader is the
                # head of the platoon and has nothing legitimate in front.
                ("keep distance",
                 lambda: manager.distance_to_leading_vehicle(actor, 2.0)),
                # Without a route the Traffic Manager chooses randomly at every
                # junction. On Town04 that means the leader may take a slip road
                # mid-experiment, and the followers -- which track its breadcrumb
                # trail -- follow it off the highway. A repeating "go straight"
                # route keeps the platoon on the carriageway and, just as
                # importantly, makes the leader's path REPRODUCIBLE, which a
                # random walk is not.
                ("set a straight-ahead route",
                 lambda: manager.set_route(actor, ["Straight"] * 64)),
                # Ignore only the FOLLOWERS, so the leader is not slowed by its
                # own platoon. Ignoring all traffic entirely was reckless: it
                # tells the leader to drive through anything, and combined with
                # an over-generous speed margin it drove off the road within
                # seconds. Other road users must still be respected -- a
                # platoon that ignores them is not a platoon experiment.
                ("do not brake for the platoon's own followers",
                 lambda: manager.ignore_vehicles_percentage(actor, 50.0)),
            ):
                try:
                    call()
                except Exception as exc:      # pragma: no cover - build specific
                    _log.debug("could not %s: %s", description, exc)

        # The global margin is sized on the fly by _update_speed_margin, from
        # the slowest road limit seen so far. Doing it once at spawn is wrong:
        # see that method.
        self._update_speed_margin()

        self._autopilot_engaged = True
        _log.info(
            "leader steering delegated to the Traffic Manager (lights and signs "
            "ignored, lane changes disabled); speed follows the '%s' profile",
            self._config.leader.profile,
        )

    def _update_speed_margin(self) -> None:
        """Size the Traffic Manager's global speed margin from measurement."""
        manager = getattr(self, "_traffic_manager", None)
        if manager is None:
            return
        try:
            limit = float(self._vehicle.actor.get_speed_limit())
        except Exception:                     # pragma: no cover - build specific
            return
        if limit <= 1.0:
            return
        # Already acted on this reading; nothing has changed. A reading
        # rejected as a placeholder is deliberately NOT recorded here, so it
        # is re-examined until the vehicle passes a sign and it resolves.
        if limit == self._acted_limit_kmh:
            return
        if not self._speed_limit_is_trustworthy(limit):
            return
        self._acted_limit_kmh = limit

        if self._slowest_limit_kmh is not None and limit >= self._slowest_limit_kmh:
            return
        self._slowest_limit_kmh = limit

        target = self._config.platoon.target_cruise_kmh
        # Negative permits exceeding the limit; clamped at zero so this can
        # never slow the platoon, and bounded below so a very low limit cannot
        # authorise a large multiple of the road speed.
        required = 100.0 * (1.0 - target / limit)
        percent = max(_MAX_SPEED_MARGIN_PERCENT, min(0.0, required))
        try:
            manager.global_percentage_speed_difference(percent)
            _log.info(
                "slowest road limit seen %.0f km/h, target %.0f km/h -> "
                "traffic manager margin %.1f%%", limit, target, percent,
            )
        except Exception as exc:              # pragma: no cover - build specific
            _log.warning("could not set the speed margin: %s", exc)
            return

        # The clamp binding means the Traffic Manager's own speed target for this road
        # is below what the experiment commands. Deliberately NOT phrased as "the leader
        # will cruise below the commanded speed".
        if required < percent - 1.0 and not self._margin_clamp_warned:
            self._margin_clamp_warned = True
            _log.warning(
                "the road here is posted at %.0f km/h, so the Traffic "
                "Manager's own speed target is capped near %.0f km/h against "
                "the %.0f km/h this experiment commands (a %.0f%% margin would "
                "be needed; the clamp allows %.0f%%). The leader's pedals are "
                "driven by its own profile rather than by the Traffic Manager, "
                "so this need not change its speed -- but a platooning "
                "experiment belongs on road rated for its cruise speed. Pin "
                "platoon.spawn_point_index to a faster stretch (run "
                "'python scripts/diagnose_spawn.py --scan') if the leader's "
                "measured speed is also short.",
                limit, tm_achievable_speed_kmh(limit), target, required, percent,
            )

    def _speed_limit_is_trustworthy(self, reported_kmh: float) -> bool:
        """Whether ``get_speed_limit()`` reflects the road or CARLA's default."""
        posted = self._posted_limit_kmh()
        if posted is None:
            return True
        # A tolerance, not equality: the reported limit legitimately lags the
        # posted one by a sign's spacing as the platoon crosses a boundary.
        return reported_kmh >= posted * 0.95

    def _posted_limit_kmh(self) -> Optional[float]:
        """What the MAP posts for the lane the leader is on, km/h."""
        carla_map = getattr(self, "_carla_map", None)
        if carla_map is None:
            return None
        try:
            waypoint = carla_map.get_waypoint(self._vehicle.actor.get_location())
            landmarks = waypoint.get_landmarks_of_type(
                _POSTED_LIMIT_LOOKAHEAD_M, _SPEED_LIMIT_SIGN_TYPE
            )
        except Exception:                     # pragma: no cover - build specific
            return None
        limits = []
        for landmark in landmarks or ():
            try:
                value = float(landmark.value)
            except (AttributeError, TypeError, ValueError):
                continue
            if value > 1.0:
                limits.append(value)
        return max(limits) if limits else None

    def _set_desired_speed(self, kmh: float) -> None:
        """Impose the profile's speed on the Traffic Manager.

        Applied only when the target changes, because these are RPCs and the
        profile is usually constant for long stretches.
        """
        # Re-apply when the ROAD LIMIT changes, not only when the target does. The
        # percentage form is relative to the current road limit, so a value computed
        # once at spawn becomes wrong the moment the platoon reaches a section with a
        # different limit.
        try:
            limit_now = round(float(self._vehicle.actor.get_speed_limit()), 1)
        except Exception:                     # pragma: no cover - build specific
            limit_now = None
        unchanged = (
            self._last_desired_kmh is not None
            and abs(kmh - self._last_desired_kmh) < 0.25
            and limit_now == self._last_road_limit_kmh
        )
        self._last_road_limit_kmh = limit_now
        if unchanged:
            return
        manager = getattr(self, "_traffic_manager", None)
        if manager is None:
            if not self._speed_warned:
                self._speed_warned = True
                _log.warning(
                    "no Traffic Manager available, so the leader's speed cannot "
                    "be commanded. It will drive at the ROAD limit, which on a "
                    "highway may exceed the followers' cap of %.1f km/h -- in "
                    "which case they cannot keep up and the gap grows without "
                    "bound.",
                    self._config.platoon.follower_speed_limit_ms * 3.6,
                )
            self._last_desired_kmh = kmh
            return
        # Set BOTH the absolute desired speed and the percentage relative to the road
        # limit. `set_desired_speed` alone is not sufficient: measured on CARLA 0.9.16,
        # the leader was capped at exactly 66.0 km/h for an entire run against a
        # commanded 80.
        try:
            limit = float(self._vehicle.actor.get_speed_limit())
            if limit > 1.0:
                # Negative = above the limit. Clamped so a very low limit
                # (a 30 km/h section) cannot authorise a reckless multiple.
                percentage = max(-80.0, 100.0 * (1.0 - kmh / limit))
                manager.vehicle_percentage_speed_difference(
                    self._vehicle.actor, percentage
                )
        except Exception as exc:              # pragma: no cover - build specific
            _log.debug("could not set the leader's speed percentage: %s", exc)

        try:
            manager.set_desired_speed(self._vehicle.actor, float(kmh))
        except Exception as primary:          # pragma: no cover - build specific
            # Older builds express speed as a percentage difference from the
            # road limit rather than an absolute value.
            try:
                limit = max(1.0, self._vehicle.actor.get_speed_limit())
                manager.vehicle_percentage_speed_difference(
                    self._vehicle.actor, 100.0 * (1.0 - kmh / limit)
                )
            except Exception as fallback:
                # Loud, not debug. A silent failure here makes the leader drive
                # at the road limit while the followers are capped, which
                # produces exactly the symptom of a platoon that never closes
                # its gap -- and looks like a broken controller.
                if not self._speed_warned:
                    self._speed_warned = True
                    _log.warning(
                        "could not command the leader's speed (%s; fallback %s). "
                        "It will drive at the road limit. If the followers' cap "
                        "of %.1f km/h is below that, the platoon cannot form.",
                        primary, fallback,
                        self._config.platoon.follower_speed_limit_ms * 3.6,
                    )
        self._last_desired_kmh = kmh

    def attach_traffic_manager(self, manager) -> None:
        """Supply the Traffic Manager used to impose the leader's speed."""
        self._traffic_manager = manager

    def transmit(self, now: float, receivers) -> None:
        """Broadcast the leader's state if a transmission is due."""
        if self._transmitter is None or self._channel is None:
            return
        if not self._transmitter.should_send(now):
            return
        ego = self._estimator.update(now)[0]
        self._channel.send(self._transmitter.build(now, ego), now, receivers)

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
        sensors=None,
        channel=None,
    ) -> None:
        super().__init__(vehicle, config)
        self._predecessor = predecessor
        self._sensors = sensors
        self._channel = channel

        self._spacing = build_spacing_policy(config.spacing)
        # Ground truth is ALWAYS constructed, even when the sensor estimator
        # drives control: it is the reference against which estimator error is
        # scored, and that scoring is the point of Phase 2.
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
        # radar and lidar are mounted at different points with different
        # measured noise; which one matters is exactly the axis
        # estimation.perception_source selects, so it also selects which
        # sensor's config supplies these.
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
        # The governor's set speed is the road limit, deliberately above the
        # platoon cruise speed so the follower retains authority to close a gap.
        #
        # With a link present the planner must react to its loss: the
        # cooperative headway is only safe while the feedforward exists.
        planner_kind = config.control.planner
        set_speed = config.platoon.follower_speed_limit_ms
        if planner_kind == "fsm":
            self._planner = BehaviorStateMachine(
                config.spacing, config.platoon, config.v2v, target_speed=set_speed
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
        # The controller is now selected by configuration. Until Phase 4 this key was
        # validated but never read, so `controller: cacc` silently ran PID -- a run
        # whose parameters did not match its label.
        self._longitudinal = build_longitudinal_controller(
            config.control.longitudinal, headway=self._spacing.headway
        )
        self._mapper = ControlMapper(config.control.mapper)
        self._lateral = PurePursuitController(config.control.lateral)
        self._path = PredecessorTrailPath(config.control.lateral)
        self._safety = build_safety_monitor(
            config.control.safety_monitor, config.control.safety,
            config.simulation.fixed_delta_seconds,
        )

    def tick(self, snapshot: SimSnapshot) -> TelemetryRecord:
        dt = snapshot.dt

        # The trail is extended from the predecessor's *current* pose before
        # the lookahead query, so the follower always has the freshest line.
        self._path.record(self._predecessor.get_ground_truth(snapshot.sim_time).position)

        now = snapshot.sim_time

        # 0. communicate. Transmission precedes reception so a message sent
        # this tick can only be delivered on a later one -- the channel's
        # latency is never bypassed by ordering.
        messages = []
        comm = CommStatus(t=now, quality=CommQuality.LOST)
        if self._channel is not None:
            messages = self._channel.receive(self._vehicle.id, now)
            comm = self._channel.status(self._vehicle.id, now)
            if hasattr(self._estimator, "set_comm_status"):
                self._estimator.set_comm_status(comm)

        # 1. estimate
        self._estimator.predict(dt)
        ego, rel = self._estimator.update(now, v2v_messages=messages)

        # Ground truth is read every tick regardless, purely to score the
        # estimate. It never reaches the controller when sensing is active.
        truth_ego, truth_rel = (
            (ego, rel) if self._estimator is self._truth
            else self._truth.update(now)
        )

        # 2. plan. The headway may change here, so the controller is told
        # about it rather than caching the Phase 1 value.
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
                vehicle_length=2.0 * self._vehicle.extent_x,
                now=now,
            )
            decision = self._planner.decide(ego, rel, comm, self._fsm_context)
            self._longitudinal.set_headway(self._planner.headway)
            # A vehicle counts as joined once it has held platoon spacing; the
            # JOIN guard must not re-fire every time the gap transiently opens.
            if (
                not self._joined
                and rel.has_target
                and abs(diag_gap_error(rel, decision)) < 2.0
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
            # the planner acts on it. Keeping those separate preserves the
            # governor's independence established in Phase 0.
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
            range_rate_truth=truth_rel.range_rate,
            range_rate_estimate_error=(
                rel.range_rate - truth_rel.range_rate if rel.has_target else None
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
            # The APPLIED pedals, read back after arbitration.
            #
            # Vehicle.apply_control resolves a simultaneous throttle and brake
            # by zeroing the throttle -- brake wins. Logging the pre-arbitration
            # command therefore reported `throttle=1.0` on ticks where the
            # vehicle actually received full BRAKE, which reads as "commanded
            # to accelerate but decelerating" and points diagnosis at the
            # actuator model instead of at the governor. An independent review
            # was misled by exactly this.
            throttle=applied.throttle,
            brake=applied.brake,
            steer=command.steer,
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
                if isinstance(self._planner, CommAwarePlanner) else None
            ),
            degraded=(
                self._planner.degraded
                if isinstance(self._planner, CommAwarePlanner) else None
            ),
            # Whether this vehicle has actually STRUCK something. The column existed and
            # was never populated, so every run wrote it empty and no KPI could see it.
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
    def path(self) -> PredecessorTrailPath:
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
        """Command platoon dissolution, e.g. from the safety governor."""
        self._abort_requested = True

    @property
    def transmitter(self):
        return self._transmitter

    def transmit(self, now: float, receivers) -> None:
        """Broadcast this vehicle's state if a transmission is due."""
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
        self._truth.reset()
        self._planner.reset()
        self._safety.reset()
        if self._transmitter is not None:
            self._transmitter.reset()
