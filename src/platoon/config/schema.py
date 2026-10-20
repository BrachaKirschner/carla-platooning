"""Typed configuration schema.

Every tunable in the project lives here as a frozen dataclass with an explicit
default and a validation rule. Three consequences that matter for a research
project:

1. **Typos fail loudly.** ``ConfigManager`` rejects unknown keys, so
   ``time_headway_sec:`` in a YAML file raises at load instead of silently
   leaving the default in place and producing a run whose results do not mean
   what the filename claims.
2. **Physical constraints are enforced at load.** The CARLA substepping
   constraint and the string-stability precondition are checked before the
   server is even contacted.
3. **The whole schema hashes.** The config hash goes into the run directory
   name, so two runs with identical hashes are guaranteed to have identical
   parameters.

Sections for Phases 2-6 are defined now with sensible defaults. They are inert
until the corresponding phase consumes them, but their presence keeps the
config file -- and therefore the archived run metadata -- stable over time.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

from platoon.core.enums import SpacingPolicyType
from platoon.core.exceptions import ConfigValidationError

__all__ = [
    "CarlaConfig",
    "SimulationConfig",
    "PlatoonConfig",
    "SpacingConfig",
    "SensorsConfig",
    "EstimationConfig",
    "RadarConfig",
    "LidarConfig",
    "GnssConfig",
    "ImuConfig",
    "V2VConfig",
    "ControlConfig",
    "LongitudinalConfig",
    "LateralConfig",
    "SafetyConfig",
    "MapperConfig",
    "LeaderConfig",
    "CutInConfig",
    "LoggingConfig",
    "SeedConfig",
    "ExperimentConfig",
    "RootConfig",
]


def _require(condition: bool, message: str, path: str) -> None:
    if not condition:
        raise ConfigValidationError(message, path)


# --------------------------------------------------------------------------- #
# CARLA connection
# --------------------------------------------------------------------------- #
@dataclass(frozen=True, slots=True)
class CarlaConfig:
    """Connection parameters for the CARLA server."""

    host: str = "127.0.0.1"
    port: int = 2000
    #: Client RPC timeout. Map loading on a cold server can exceed 10 s, and a
    #: too-short timeout is the single most common false "server down" report.
    timeout_s: float = 30.0
    connect_retries: int = 5
    retry_backoff_s: float = 2.0
    traffic_manager_port: int = 8000
    map_name: str = "Town04"
    #: Reload the map at start-up. Guarantees a clean world (no leaked actors
    #: from a crashed previous run) at the cost of ~10 s per run.
    reload_map: bool = True
    #: Abort if client and server major.minor versions differ.
    enforce_version_match: bool = True

    def validate(self, path: str = "carla") -> None:
        _require(1 <= self.port <= 65535, f"port out of range: {self.port}", f"{path}.port")
        _require(
            1 <= self.traffic_manager_port <= 65535,
            f"traffic_manager_port out of range: {self.traffic_manager_port}",
            f"{path}.traffic_manager_port",
        )
        _require(
            self.traffic_manager_port != self.port,
            "traffic_manager_port must differ from the server port",
            f"{path}.traffic_manager_port",
        )
        _require(self.timeout_s > 0, "timeout_s must be positive", f"{path}.timeout_s")
        _require(
            self.connect_retries >= 1,
            "connect_retries must be at least 1",
            f"{path}.connect_retries",
        )
        _require(
            self.retry_backoff_s >= 0,
            "retry_backoff_s must be non-negative",
            f"{path}.retry_backoff_s",
        )
        _require(bool(self.map_name), "map_name must not be empty", f"{path}.map_name")


# --------------------------------------------------------------------------- #
# Simulation
# --------------------------------------------------------------------------- #
@dataclass(frozen=True, slots=True)
class SimulationConfig:
    """Synchronous-mode world settings.

    The defaults implement the architecture's first hard commitment: fixed
    timestep, synchronous mode, deterministic physics substepping.
    """

    #: 20 Hz. Sets the resolution floor for the reaction-time KPI (50 ms), so
    #: any tightening of that KPI must be accompanied by a smaller value here.
    fixed_delta_seconds: float = 0.05
    #: Physics substepping keeps the integrator stable for heavy vehicles.
    substepping: bool = True
    max_substep_delta_time: float = 0.0125
    max_substeps: int = 10
    no_rendering_mode: bool = False
    deterministic_ragdolls: bool = True
    weather_preset: str = "ClearNoon"
    #: Ticks discarded before logging starts, to let physics and sensors settle.
    warmup_ticks: int = 20
    max_ticks: int = 6000
    #: Hard-fail if the server-reported dt diverges from the configured value.
    strict_timestep_check: bool = True
    #: Hard-fail on a skipped frame. Separate from the timestep check so a
    #: benign frame-numbering quirk on a given CARLA build can be relaxed
    #: without also giving up timestep verification.
    strict_frame_check: bool = True
    timestep_tolerance: float = 1e-6
    spectator_follow: bool = True
    #: Index of the platoon vehicle the spectator camera tracks.
    spectator_target_index: int = 0

    def validate(self, path: str = "simulation") -> None:
        dt = self.fixed_delta_seconds
        _require(dt > 0, "fixed_delta_seconds must be positive", f"{path}.fixed_delta_seconds")
        # CARLA's own guidance: timesteps above 0.1 s make the physics solver
        # unreliable; with a 20 m/s truck that is also a 2 m position quantum.
        _require(
            dt <= 0.1,
            f"fixed_delta_seconds={dt} exceeds 0.1 s; CARLA physics becomes unreliable",
            f"{path}.fixed_delta_seconds",
        )
        if self.substepping:
            _require(
                self.max_substep_delta_time > 0,
                "max_substep_delta_time must be positive",
                f"{path}.max_substep_delta_time",
            )
            _require(
                self.max_substeps >= 1,
                "max_substeps must be at least 1",
                f"{path}.max_substeps",
            )
            # CARLA requirement: the substep budget must cover the full step,
            # otherwise the server silently falls back to variable substeps and
            # determinism is lost without any error being reported.
            budget = self.max_substep_delta_time * self.max_substeps
            _require(
                dt <= budget + 1e-12,
                (
                    f"fixed_delta_seconds={dt} exceeds the substep budget "
                    f"max_substep_delta_time*max_substeps={budget}; CARLA would "
                    "silently lose determinism"
                ),
                f"{path}.substepping",
            )
        _require(self.warmup_ticks >= 0, "warmup_ticks must be non-negative", f"{path}.warmup_ticks")
        _require(self.max_ticks > 0, "max_ticks must be positive", f"{path}.max_ticks")
        _require(
            self.max_ticks > self.warmup_ticks,
            "max_ticks must exceed warmup_ticks",
            f"{path}.max_ticks",
        )

    @property
    def rate_hz(self) -> float:
        return 1.0 / self.fixed_delta_seconds

    @property
    def duration_s(self) -> float:
        return self.max_ticks * self.fixed_delta_seconds


# --------------------------------------------------------------------------- #
# Spacing policy and platoon
# --------------------------------------------------------------------------- #
@dataclass(frozen=True, slots=True)
class SpacingConfig:
    """Longitudinal spacing policy.

    Default is constant time headway, per the architecture review: a constant
    *distance* policy is provably string-unstable without communication, and
    is retained only as the Phase 6 baseline condition.

    Desired gap, constant time headway:  ``d = standstill_gap_m + h * v_ego``
    """

    policy: str = SpacingPolicyType.CONSTANT_TIME_HEADWAY.value
    #: Gap held at zero speed, metres.
    standstill_gap_m: float = 8.0
    #: Nominal cooperative headway with V2V available, seconds.
    time_headway_s: float = 0.6
    #: Widened headway used in DEGRADED mode; sensor-only ACC needs a larger
    #: headway to remain string stable without the acceleration feedforward.
    degraded_time_headway_s: float = 1.4
    #: Used only when policy == constant_distance (baseline condition).
    fixed_gap_m: float = 30.0
    min_gap_m: float = 5.0
    max_gap_m: float = 120.0

    def validate(self, path: str = "spacing") -> None:
        valid = {p.value for p in SpacingPolicyType}
        _require(
            self.policy in valid,
            f"policy must be one of {sorted(valid)}, got {self.policy!r}",
            f"{path}.policy",
        )
        _require(
            self.standstill_gap_m > 0,
            "standstill_gap_m must be positive",
            f"{path}.standstill_gap_m",
        )
        _require(
            self.time_headway_s > 0,
            "time_headway_s must be positive",
            f"{path}.time_headway_s",
        )
        _require(
            self.degraded_time_headway_s >= self.time_headway_s,
            (
                "degraded_time_headway_s must be >= time_headway_s: dropping the "
                "V2V acceleration feedforward requires a larger headway to stay "
                "string stable"
            ),
            f"{path}.degraded_time_headway_s",
        )
        _require(self.fixed_gap_m > 0, "fixed_gap_m must be positive", f"{path}.fixed_gap_m")
        _require(
            0 < self.min_gap_m < self.max_gap_m,
            "require 0 < min_gap_m < max_gap_m",
            f"{path}.min_gap_m",
        )
        _require(
            self.standstill_gap_m >= self.min_gap_m,
            "standstill_gap_m must be >= min_gap_m",
            f"{path}.standstill_gap_m",
        )

    @property
    def policy_type(self) -> SpacingPolicyType:
        return SpacingPolicyType(self.policy)


@dataclass(frozen=True, slots=True)
class PlatoonConfig:
    """Platoon composition and spawn geometry."""

    #: Total vehicles including the leader. Constrained to 2-5 by the brief.
    size: int = 3
    #: A box truck ("carlacola"), not the firetruck. The firetruck was chosen
    #: originally only because it is the longest truck asset, which stresses the
    #: spacing geometry; but an emergency vehicle is a poor stand-in for a
    #: freight platoon in a report, and its length gains nothing that the
    #: configured gap does not already control.
    leader_blueprint: str = "vehicle.carlamotors.carlacola"
    follower_blueprint: str = "vehicle.carlamotors.carlacola"
    #: Ordered fallbacks tried when the preferred blueprint is absent. CARLA
    #: truck assets vary by build, so a hard-coded id is a portability trap.
    #: Ordered most to least truck-like; emergency vehicles come last because
    #: they are a visual misrepresentation of a freight platoon.
    blueprint_fallbacks: Tuple[str, ...] = (
        "vehicle.carlamotors.carlacola",
        "vehicle.carlamotors.european_hgv",
        "vehicle.mercedes.sprinter",
        "vehicle.volkswagen.t2",
        "vehicle.tesla.cybertruck",
        "vehicle.carlamotors.firetruck",
    )
    #: Force identical VehiclePhysicsControl on every member, enforcing the
    #: brief's "matched engine and brake performance" precondition instead of
    #: assuming it.
    enforce_identical_physics: bool = True
    #: Bumper-to-bumper spawn gap, metres.
    initial_gap_m: float = 20.0
    initial_speed_kmh: float = 0.0
    target_cruise_kmh: float = 80.0
    #: How far a follower's speed governor may exceed the platoon cruise
    #: speed, km/h. This represents the road speed limit, not the leader's
    #: speed: with zero margin the governor saturates at exactly the leader's
    #: velocity and the follower can never close a residual gap, leaving a
    #: permanent spacing offset that looks like integrator failure.
    #: How far a follower's speed governor sits above the cruise target, km/h.
    #:
    #: This is closing headroom, not a tolerance. A follower capped at the
    #: leader's own speed can match it but can never recover lost distance, so
    #: any gap that opens is permanent.
    #:
    #: 25 km/h puts the ceiling at 105 km/h, above both the 80 km/h target and a
    #: 90 km/h road limit -- which the leader may run at on a fast section,
    #: where the traffic-manager margin is zero because no margin is needed to
    #: reach the target there.
    follower_speed_margin_kmh: float = 25.0
    #: Spawn-point index on the chosen map; the platoon is laid out backwards
    #: along the lane from here using the OpenDRIVE topology.
    #:
    #: **-1 means auto-select**, and is the default. A platoon needs a
    #: straight, junction-free stretch at least (size-1)*(gap+length) long, and
    #: which spawn points satisfy that differs between maps AND between CARLA
    #: builds -- index 0 on Town04 bends ~89 degrees through a junction under
    #: CARLA 0.9.16. A hard-coded index therefore cannot be portable, so the
    #: factory measures the map it is given and picks the straightest stretch
    #: that fits, logging and recording its choice.
    #:
    #: Set a non-negative value to pin a specific spawn point; it is then used
    #: as given and validated rather than searched for.
    spawn_point_index: int = -1
    platoon_id: int = 1

    def validate(self, path: str = "platoon") -> None:
        _require(
            2 <= self.size <= 5,
            f"size must be within the project constraint 2-5, got {self.size}",
            f"{path}.size",
        )
        _require(
            self.initial_gap_m > 0,
            "initial_gap_m must be positive",
            f"{path}.initial_gap_m",
        )
        _require(
            self.initial_speed_kmh >= 0,
            "initial_speed_kmh must be non-negative",
            f"{path}.initial_speed_kmh",
        )
        _require(
            self.target_cruise_kmh > 0,
            "target_cruise_kmh must be positive",
            f"{path}.target_cruise_kmh",
        )
        _require(
            self.spawn_point_index >= -1,
            "spawn_point_index must be >= -1 (-1 selects one automatically)",
            f"{path}.spawn_point_index",
        )
        _require(
            self.follower_speed_margin_kmh > 0,
            (
                "follower_speed_margin_kmh must be positive: with zero margin the "
                "speed governor saturates at the leader's speed and gap control "
                "loses authority in the closing direction"
            ),
            f"{path}.follower_speed_margin_kmh",
        )

    @property
    def follower_count(self) -> int:
        return self.size - 1

    @property
    def follower_speed_limit_ms(self) -> float:
        """Set speed of a follower's speed governor, m/s."""
        return (self.target_cruise_kmh + self.follower_speed_margin_kmh) / 3.6


# --------------------------------------------------------------------------- #
# Sensors (Phase 2)
# --------------------------------------------------------------------------- #
@dataclass(frozen=True, slots=True)
class RadarConfig:
    """Primary gap sensor.

    Radar leads over LiDAR per the architecture review: it reports range and
    range-rate natively, so the gap estimate needs no clustering or tracking
    front-end and stays robust under partial occlusion.
    """

    enabled: bool = True
    horizontal_fov_deg: float = 15.0
    vertical_fov_deg: float = 5.0
    range_m: float = 120.0
    points_per_second: int = 1500
    #: Sensor tick; 0.0 means "every simulation tick".
    sensor_tick_s: float = 0.0
    location: Tuple[float, float, float] = (2.5, 0.0, 1.0)
    rotation_pitch_deg: float = 0.0

    #: MEASURED noise characteristics of this radar, used for the clustering
    #: bias correction. These are physical properties of the sensor, NOT filter
    #: tuning -- ``estimation.range_std`` is the separate, tunable quantity the
    #: Kalman filter assumes. Using the filter's value for the bias correction
    #: scales the correction by the ratio between them and can easily make the
    #: bias worse than leaving it uncorrected.
    #: Like the throttle map, these must be measured against the real CARLA
    #: radar before results are reported; the defaults describe the offline
    #: stand-in.
    range_noise_std: float = 0.08          # m
    range_rate_noise_std: float = 0.04     # m/s

    def validate(self, path: str = "sensors.radar") -> None:
        _require(
            self.range_noise_std > 0,
            "range_noise_std must be positive",
            f"{path}.range_noise_std",
        )
        _require(
            self.range_rate_noise_std > 0,
            "range_rate_noise_std must be positive",
            f"{path}.range_rate_noise_std",
        )
        _require(
            self.range_m > 0, "range_m must be positive", f"{path}.range_m"
        )
        _require(
            0 < self.horizontal_fov_deg <= 180,
            "horizontal_fov_deg must lie in (0, 180]",
            f"{path}.horizontal_fov_deg",
        )


@dataclass(frozen=True, slots=True)
class LidarConfig:
    """Secondary sensor, used for cut-in detection and cross-validation."""

    enabled: bool = False
    channels: int = 32
    range_m: float = 100.0
    points_per_second: int = 120000
    rotation_frequency_hz: float = 20.0
    upper_fov_deg: float = 10.0
    lower_fov_deg: float = -25.0
    dropoff_general_rate: float = 0.10
    noise_stddev: float = 0.0
    sensor_tick_s: float = 0.0
    location: Tuple[float, float, float] = (0.0, 0.0, 2.8)

    def validate(self, path: str = "sensors.lidar") -> None:
        _require(
            self.rotation_frequency_hz > 0,
            "rotation_frequency_hz must be positive",
            f"{path}.rotation_frequency_hz",
        )


@dataclass(frozen=True, slots=True)
class GnssConfig:
    """Absolute positioning. Deliberately noisy: relative gap must come from
    radar, never from differencing two GNSS fixes (which compounds both
    errors)."""

    enabled: bool = True
    noise_lat_stddev: float = 1e-6
    noise_lon_stddev: float = 1e-6
    noise_alt_stddev: float = 0.5
    sensor_tick_s: float = 0.0


@dataclass(frozen=True, slots=True)
class ImuConfig:
    enabled: bool = True
    noise_accel_stddev: Tuple[float, float, float] = (0.05, 0.05, 0.05)
    noise_gyro_stddev: Tuple[float, float, float] = (0.005, 0.005, 0.005)
    noise_gyro_bias: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    sensor_tick_s: float = 0.0


@dataclass(frozen=True, slots=True)
class SensorsConfig:
    radar: RadarConfig = field(default_factory=RadarConfig)
    lidar: LidarConfig = field(default_factory=LidarConfig)
    gnss: GnssConfig = field(default_factory=GnssConfig)
    imu: ImuConfig = field(default_factory=ImuConfig)
    collision: bool = True
    obstacle: bool = False

    def validate(self, path: str = "sensors") -> None:
        self.radar.validate(f"{path}.radar")
        self.lidar.validate(f"{path}.lidar")
        _require(
            self.radar.enabled or self.lidar.enabled,
            "at least one ranging sensor (radar or lidar) must be enabled, "
            "otherwise the V2V-loss fallback has nothing to fall back to",
            f"{path}.radar",
        )


# --------------------------------------------------------------------------- #
# V2V (Phase 3)
# --------------------------------------------------------------------------- #
@dataclass(frozen=True, slots=True)
class EstimationConfig:
    """Target association and gap filtering (Phase 2).

    The defaults are chosen for a highway platoon of heavy vehicles. Each is a
    physical quantity rather than a tuning constant, so they can be reasoned
    about rather than swept blindly.
    """

    #: Which estimator drives the controller.
    #:
    #: Defaults to "ground_truth" deliberately. It is the condition that needs
    #: no sensor suite attached, so every scenario inherits something that
    #: works; and it is retained permanently as the Phase 6 control condition
    #: that separates estimator error from controller error. Scenarios testing
    #: perception set "sensor" explicitly, which makes the estimator an
    #: explicit experimental variable rather than an inherited default.
    estimator: str = "ground_truth"    # {"ground_truth", "sensor", "fused"}

    #: Which ranging sensor drives association when estimator is "sensor" or
    #: "fused". Orthogonal to `estimator` deliberately: radar-vs-lidar and
    #: sensor-vs-fused are independent experimental axes, and conflating them
    #: into one string would multiply the number of named conditions instead
    #: of letting Phase 6 vary one at a time.
    perception_source: str = "radar"   # {"radar", "lidar"}

    #: Height band, above the road surface, within which a lidar return is
    #: considered part of a vehicle rather than the road or an overhead
    #: gantry, metres. Lidar has no velocity field, so it cannot reuse radar's
    #: ground-speed clutter rejection; height is the substitute discriminant.
    lidar_min_height_m: float = 0.2
    lidar_max_height_m: float = 4.0

    #: Ground speed below which a radar return is treated as infrastructure,
    #: m/s. Guard rails and gantries have exactly zero ground speed; a
    #: stationary *vehicle* is a genuine hazard, so this is deliberately low
    #: and the stopped-lead-vehicle case is handled by the safety governor,
    #: not by the clutter filter.
    min_target_speed: float = 2.0
    #: Half-width of the lateral gate about the predicted lane arc, m. A
    #: 3.5 m lane with a 2.5 m truck leaves little room, so this is wide
    #: enough to hold the predecessor through a lane change but narrower than
    #: the distance to an adjacent-lane vehicle.
    lane_half_width: float = 1.8
    #: Returns within this distance of each other belong to one object, m.
    #: A truck is ~2.5 m wide, so this groups its rear face without merging
    #: two vehicles a headway apart.
    cluster_radius: float = 3.0
    #: Maximum jump between consecutive associations, m. Wider than a
    #: plausible one-tick motion, narrower than the spacing between vehicles.
    track_gate_radius: float = 6.0
    #: Consecutive missed frames tolerated before the track is dropped.
    #: At 20 Hz, 10 ticks = 0.5 s of coasting on prediction alone.
    max_dropout_ticks: int = 10

    #: Kalman process noise, as an acceleration uncertainty (m/s^2). Encodes
    #: how hard the predecessor might manoeuvre between measurements; it is
    #: the single knob trading smoothing against lag.
    process_accel_std: float = 1.5
    #: Measurement noise standard deviations.
    #: Measurement noise the Kalman filter assumes. Should track the radar's
    #: measured ``range_noise_std``; kept separate because it is a tuning
    #: choice, and slight conservatism here is often deliberate.
    range_std: float = 0.10
    range_rate_std: float = 0.06
    #: Nominal timestep supplied to the associator's track propagation.
    dt_hint: float = 0.05
    #: Disagreement between the radar gap and the V2V-derived gap above which
    #: the association is flagged as suspect, metres. Sized well above the
    #: metre-level noise of differencing two GNSS fixes, so it fires on a
    #: genuine mis-association rather than on positioning error.
    cross_check_tolerance: float = 5.0

    def validate(self, path: str = "estimation") -> None:
        valid = {"ground_truth", "sensor", "fused"}
        _require(
            self.estimator in valid,
            f"estimator must be one of {sorted(valid)}, got {self.estimator!r}",
            f"{path}.estimator",
        )
        valid_sources = {"radar", "lidar"}
        _require(
            self.perception_source in valid_sources,
            (
                f"perception_source must be one of {sorted(valid_sources)}, "
                f"got {self.perception_source!r}"
            ),
            f"{path}.perception_source",
        )
        _require(
            self.lidar_max_height_m > self.lidar_min_height_m,
            "lidar_max_height_m must exceed lidar_min_height_m",
            f"{path}.lidar_max_height_m",
        )
        _require(
            self.min_target_speed >= 0,
            "min_target_speed must be non-negative",
            f"{path}.min_target_speed",
        )
        _require(
            self.lane_half_width > 0,
            "lane_half_width must be positive",
            f"{path}.lane_half_width",
        )
        _require(
            self.cluster_radius > 0,
            "cluster_radius must be positive",
            f"{path}.cluster_radius",
        )
        _require(
            self.track_gate_radius > self.cluster_radius,
            (
                "track_gate_radius must exceed cluster_radius, or a target that "
                "moved by one cluster width could never be re-associated"
            ),
            f"{path}.track_gate_radius",
        )
        _require(
            self.max_dropout_ticks >= 1,
            "max_dropout_ticks must be at least 1",
            f"{path}.max_dropout_ticks",
        )
        _require(
            self.cross_check_tolerance > 0,
            "cross_check_tolerance must be positive",
            f"{path}.cross_check_tolerance",
        )
        for name in ("process_accel_std", "range_std", "range_rate_std"):
            _require(
                getattr(self, name) > 0,
                f"{name} must be positive",
                f"{path}.{name}",
            )


@dataclass(frozen=True, slots=True)
class V2VConfig:
    """Simulated V2V link. CARLA models no communication, so every property
    here is ours to define -- and to sweep in Phase 6."""

    enabled: bool = True
    send_rate_hz: float = 10.0
    latency_mean_s: float = 0.05
    latency_jitter_s: float = 0.01
    dropout_probability: float = 0.0
    #: Consecutive-loss burst length; real DSRC/C-V2X loss is bursty, not iid,
    #: and burst loss is far harder for the estimator than the same rate of
    #: independent loss.
    burst_loss_length: int = 1
    #: Age beyond which a message is treated as stale (-> DEGRADED).
    staleness_threshold_s: float = 0.20
    #: Age beyond which the link is declared LOST (-> DEGRADED behaviour mode).
    timeout_s: float = 0.50
    #: Topology: "predecessor" = each follower listens to the vehicle ahead;
    #: "leader" = all listen to the leader; "leader_predecessor" = both.
    topology: str = "leader_predecessor"

    #: Sustained link loss before the platoon widens its headway, seconds.
    #: Short, because following at the cooperative headway without the
    #: feedforward is the unsafe state.
    degrade_after_s: float = 0.5
    #: Sustained link health before closing back up, seconds. Deliberately
    #: much longer than ``degrade_after_s``: opening the gap is cheap and
    #: safe, closing it is neither, so recovery is the conservative direction.
    recover_after_s: float = 3.0
    #: Rate at which the commanded GAP is allowed to change during a
    #: degraded-mode transition, m/s.
    #:
    #: Specified in gap units rather than headway units deliberately. A
    #: headway rate is speed-dependent -- 0.2 s/s opens the gap at 4.4 m/s at
    #: 22 m/s but only 2.0 m/s at 10 m/s -- whereas what actually constrains
    #: the manoeuvre is the follower's ability to hold a speed differential,
    #: which is a gap rate. Measured: a 0.2 s/s ramp demanded a 4.4 m/s gap
    #: opening rate, requiring a sustained 4.4 m/s speed deficit that the
    #: comfort-limited controller could not establish, producing a 13.8 m
    #: transient spacing error and a jerk violation.
    #:
    #: 1.0 m/s takes ~18 s to open the 17.6 m between the nominal and degraded
    #: gaps at cruise. That is slow by design: the platoon is *already* at a
    #: safe distance when the transition starts, so there is nothing to gain
    #: from rushing it and a comfort violation to lose.
    gap_transition_rate_ms: float = 1.0

    def validate(self, path: str = "v2v") -> None:
        _require(self.send_rate_hz > 0, "send_rate_hz must be positive", f"{path}.send_rate_hz")
        _require(
            self.latency_mean_s >= 0,
            "latency_mean_s must be non-negative",
            f"{path}.latency_mean_s",
        )
        _require(
            self.latency_jitter_s >= 0,
            "latency_jitter_s must be non-negative",
            f"{path}.latency_jitter_s",
        )
        _require(
            0.0 <= self.dropout_probability <= 1.0,
            "dropout_probability must lie in [0,1]",
            f"{path}.dropout_probability",
        )
        _require(
            self.burst_loss_length >= 1,
            "burst_loss_length must be at least 1",
            f"{path}.burst_loss_length",
        )
        _require(
            self.timeout_s >= self.staleness_threshold_s,
            "timeout_s must be >= staleness_threshold_s",
            f"{path}.timeout_s",
        )
        _require(
            self.degrade_after_s >= 0,
            "degrade_after_s must be non-negative",
            f"{path}.degrade_after_s",
        )
        _require(
            self.recover_after_s >= self.degrade_after_s,
            (
                "recover_after_s must be >= degrade_after_s: reopening the gap is "
                "cheap and safe, closing it is neither, so recovery must be the "
                "more conservative direction"
            ),
            f"{path}.recover_after_s",
        )
        _require(
            self.gap_transition_rate_ms > 0,
            "gap_transition_rate_ms must be positive",
            f"{path}.gap_transition_rate_ms",
        )
        valid = {"predecessor", "leader", "leader_predecessor"}
        _require(
            self.topology in valid,
            f"topology must be one of {sorted(valid)}, got {self.topology!r}",
            f"{path}.topology",
        )


# --------------------------------------------------------------------------- #
# Control (Phase 4)
# --------------------------------------------------------------------------- #
@dataclass(frozen=True, slots=True)
class LongitudinalConfig:
    """CACC gap-regulation law.

    ``a_des = kp*e + kd*range_rate + kff*predecessor_accel``

    ``kff`` is the V2V-only feedforward term. It is what makes short-headway
    following string stable, and setting it to zero is exactly the Phase 6
    "ACC vs CACC" ablation.
    """

    controller: str = "cacc"          # {"pid", "cacc"}
    #: Selected by scripts/tune_gains.py as the lowest-peak-error gain set that
    #: satisfies every comfort constraint with margin. The sweep showed kd=0.60
    #: to be under-damped at h=0.6 s: it left a 2.7 m peak spacing error under a
    #: 20 km/h leader step and an error gain slightly ABOVE 1 (the disturbance
    #: grew along the string).
    #: THESE GAINS WERE FITTED AGAINST THE OFFLINE VEHICLE MODEL. Re-run
    #: scripts/tune_gains.py against the CARLA build used for reported results;
    #: gains do not transfer between vehicle models.
    kp: float = 0.60
    ki: float = 0.02
    kd: float = 1.40
    kff: float = 0.55
    integral_limit: float = 2.0
    max_accel: float = 1.5            # m/s^2, comfort limit (KPI: < 2.0)
    max_decel: float = 4.0            # m/s^2, nominal service braking
    emergency_decel: float = 7.0      # m/s^2, safety-monitor authority
    max_jerk: float = 1.0             # m/s^3, comfort limit (KPI: < 1.0)
    #: Low-pass corner on the acceleration command, Hz.
    accel_filter_hz: float = 5.0
    #: Time constant over which the feedforward gain is ramped in or out when
    #: the V2V link appears or disappears, seconds. Switching instantly would
    #: step the command by kff*a_pred -- 2.2 m/s^2 at kff=0.55 behind a
    #: 4 m/s^2 braking predecessor, a jerk violation on its own. Short relative
    #: to the headway widening the planner commands in parallel, so the two
    #: transitions do not fight each other.
    #: Fraction of ``max_jerk`` the controller actually commands.
    #:
    #: The KPI is on REALISED jerk, but the limiter acts on the COMMAND, and
    #: the plant does not track it exactly: the mapper's inner loop and the
    #: first-order actuator response overshoot the commanded rate. Measured
    #: with the limiter set to the full 1.0 m/s^3, realised p99 was 1.27 --
    #: a 27% amplification. Commanding 75% of the limit leaves margin for it.
    #: This is a controller-side allowance for a measured plant property, not
    #: a relaxation of the KPI, which is still evaluated at its full value.
    #:
    #: DEFAULTS TO 1.0 (no margin). The amplification is not uniform: it was
    #: measured at 27% in the emergency-braking scenario, where the pedal
    #: repeatedly crosses the throttle/brake boundary, and at ~0% in the Phase 1
    #: step, where it does not. A blanket margin therefore costs tracking where
    #: it buys nothing -- measured, 0.75 pushed the Phase 1 step peak gap error
    #: from 1.65 m to 2.48 m to buy 0.13 m/s^3 of headroom that scenario did not
    #: need. Scenarios that traverse the crossover set it explicitly.
    jerk_command_fraction: float = 1.0
    #: How far BELOW target the gap may be while a speed deficit still counts
    #: as divergence rather than as a commanded gap-opening manoeuvre, metres.
    #:
    #: A follower that is much slower than the vehicle ahead while its gap has
    #: already reached target can only fall further behind. One that is slower
    #: while its gap is well below a raised target is executing a cut-in or
    #: degraded-mode response, and the comfort limit should still bind.
    recovery_gap_margin_m: float = 2.0
    #: How much the jerk limit is relaxed while recovering. Still bounded, so
    #: recovery cannot become a step change.
    recovery_jerk_multiplier: float = 8.0
    #: Speed deficit against the vehicle ahead required before a large gap
    #: error counts as a recovery rather than a commanded manoeuvre, m/s.
    #: Without it, deliberately opening a gap (cut-in response, degraded
    #: headway) would relax the comfort limit during exactly the manoeuvres
    #: that ought to be smooth.
    recovery_speed_deficit_ms: float = 2.0
    kff_ramp_s: float = 0.5
    #: Low-pass corner applied to the feedforward term, Hz.
    #:
    #: Necessary, not cosmetic. The transmitted acceleration is the sender's
    #: *actual* acceleration, which carries the perception-noise ripple
    #: documented in PHASE2 §3.5. Feeding it forward unfiltered multiplies that
    #: ripple by kff and injects it straight into the pedal command -- and
    #: because each follower transmits its own now-noisier acceleration, the
    #: ripple AMPLIFIES down the string even while the spacing error
    #: attenuates. Measured at kff=0.7: acceleration ripple grew 0.0055 ->
    #: 0.0810 m/s^2/tick from leader to fourth follower, with peak jerk 4.99
    #: m/s^3 against a 1.0 KPI.
    #:
    #: Selected by measurement across the excitation band, not by rule of
    #: thumb. The filter is not free: at 0.0667 Hz a 0.6 Hz corner costs 6.3
    #: deg (264 ms) of phase, which is MORE delay than the ~100 ms of
    #: information age the feedforward exists to remove. Measured at kff=0.55:
    #:
    #:   corner   gain @0.067Hz  jerk    gain @0.125Hz  jerk
    #:   1.5 Hz       0.989      1.07        0.816      1.02
    #:   1.0 Hz       0.983      0.98        0.826      1.01
    #:   0.6 Hz       0.975      0.88        0.829      1.08
    #:
    #: 1.0 Hz dominates: lower phase cost than 0.6 Hz and better comfort at the
    #: harder excitation frequency than either neighbour.
    kff_filter_hz: float = 1.0
    #: Proportional gain of the outer speed governor. An ACC-style controller
    #: takes min(gap-control, speed-control): without this the follower would
    #: accelerate without limit whenever the gap is large.
    speed_kp: float = 0.6
    #: Use the exact constant-time-headway error derivative
    #: ``de/dt = range_rate - h * a_ego`` rather than the common
    #: ``de/dt ~ range_rate`` approximation. Exact is correct but feeds back
    #: measured acceleration, so it is switchable for noise studies.
    use_headway_rate_correction: bool = True

    def validate(self, path: str = "control.longitudinal") -> None:
        valid = {"pid", "cacc"}
        _require(
            self.controller in valid,
            f"controller must be one of {sorted(valid)}, got {self.controller!r}",
            f"{path}.controller",
        )
        _require(self.kp > 0, "kp must be positive", f"{path}.kp")
        _require(self.ki >= 0, "ki must be non-negative", f"{path}.ki")
        _require(self.kd >= 0, "kd must be non-negative", f"{path}.kd")
        # kff = 1 would in principle permit arbitrarily small headway, but the
        # transmitted acceleration is delayed, quantised and extrapolated, so a
        # unity gain amplifies communication artefacts straight into the pedal.
        _require(0.0 <= self.kff <= 1.0, "kff must lie in [0,1]", f"{path}.kff")
        _require(
            self.recovery_gap_margin_m >= 0,
            "recovery_gap_margin_m must be non-negative",
            f"{path}.recovery_gap_margin_m",
        )
        _require(
            self.recovery_speed_deficit_ms > 0,
            "recovery_speed_deficit_ms must be positive",
            f"{path}.recovery_speed_deficit_ms",
        )
        _require(
            self.recovery_jerk_multiplier >= 1.0,
            "recovery_jerk_multiplier must be at least 1 (it relaxes the limit)",
            f"{path}.recovery_jerk_multiplier",
        )
        _require(
            0.1 <= self.jerk_command_fraction <= 1.0,
            "jerk_command_fraction must lie in [0.1, 1.0]",
            f"{path}.jerk_command_fraction",
        )
        _require(
            self.kff_ramp_s >= 0.0,
            "kff_ramp_s must be non-negative",
            f"{path}.kff_ramp_s",
        )
        _require(
            self.kff_filter_hz > 0,
            "kff_filter_hz must be positive",
            f"{path}.kff_filter_hz",
        )
        _require(self.max_accel > 0, "max_accel must be positive", f"{path}.max_accel")
        _require(self.max_decel > 0, "max_decel must be positive", f"{path}.max_decel")
        _require(
            self.emergency_decel >= self.max_decel,
            "emergency_decel must be >= max_decel",
            f"{path}.emergency_decel",
        )
        _require(self.max_jerk > 0, "max_jerk must be positive", f"{path}.max_jerk")
        _require(self.speed_kp > 0, "speed_kp must be positive", f"{path}.speed_kp")
        _require(
            self.accel_filter_hz > 0,
            "accel_filter_hz must be positive",
            f"{path}.accel_filter_hz",
        )
        _require(
            self.integral_limit >= 0,
            "integral_limit must be non-negative",
            f"{path}.integral_limit",
        )


@dataclass(frozen=True, slots=True)
class LateralConfig:
    """Pure Pursuit path tracking."""

    controller: str = "pure_pursuit"
    #: Lookahead: ``L = clamp(k_gain * v + L_min, L_min, L_max)``
    lookahead_gain: float = 0.6
    lookahead_min_m: float = 6.0
    lookahead_max_m: float = 30.0
    #: Distance from rear axle to vehicle reference point, metres.
    wheelbase_m: float = 4.0
    max_steer_rad: float = 0.7
    #: Maximum steering change per second, limits actuator rate.
    max_steer_rate: float = 2.0
    #: Cross-track error above which the path is rejected as belonging to a
    #: different lane, metres. Roughly four lane widths: a genuine tracking
    #: error on a highway is well under a metre, whereas a hop into another
    #: lane group is 10 m or more. Measured on Town04 under CARLA 0.9.16, a
    #: 14.9 m cross-track error drove the steering to full lock for 71% of the
    #: run and the leader off the carriageway into a collision.
    max_cross_track_m: float = 6.0
    #: Spatial resolution of the predecessor breadcrumb path, metres.
    path_resolution_m: float = 1.0
    path_buffer_length: int = 400

    def validate(self, path: str = "control.lateral") -> None:
        _require(
            self.lookahead_min_m > 0,
            "lookahead_min_m must be positive",
            f"{path}.lookahead_min_m",
        )
        _require(
            self.lookahead_max_m > self.lookahead_min_m,
            "lookahead_max_m must exceed lookahead_min_m",
            f"{path}.lookahead_max_m",
        )
        _require(self.wheelbase_m > 0, "wheelbase_m must be positive", f"{path}.wheelbase_m")
        _require(
            self.path_resolution_m > 0,
            "path_resolution_m must be positive",
            f"{path}.path_resolution_m",
        )
        _require(
            self.max_cross_track_m > 0,
            "max_cross_track_m must be positive",
            f"{path}.max_cross_track_m",
        )
        _require(
            self.path_buffer_length > 10,
            "path_buffer_length must exceed 10",
            f"{path}.path_buffer_length",
        )


@dataclass(frozen=True, slots=True)
class MapperConfig:
    """Inversion of desired acceleration into throttle/brake.

    CARLA's throttle-to-acceleration relation is nonlinear and speed
    dependent, so a proportional mapping gives sluggish response at low speed
    and overshoot at high speed. The model used here is physically motivated
    and analytically invertible:

        a_open(v)  = min(a_max_0, specific_power / max(v, eps))   full throttle
        a_coast(v) = -(roll_c0 + drag_c2 * v^2)                   zero pedal
        a(u, v)    = a_coast(v) + u * (a_open(v) - a_coast(v))    throttle
        a(b, v)    = a_coast(v) - b * brake_authority             brake

    The defaults below are order-of-magnitude values for a loaded truck. They
    are deliberately *not* assumed correct: ``scripts/calibrate_throttle.py``
    fits the five coefficients to the actual vehicle and writes
    ``calibration_path``, and a residual inner loop absorbs whatever the model
    still misses.
    """

    #: Fitted coefficients, written by the calibration script. Empty -> defaults.
    calibration_path: str = ""
    #: Maximum acceleration at standstill, m/s^2.
    a_max_0: float = 2.2
    #: Power limit divided by mass, m^2/s^3. Caps acceleration at high speed.
    specific_power: float = 17.6
    #: Rolling-resistance deceleration at zero speed, m/s^2.
    roll_c0: float = 0.15
    #: Aerodynamic term, m^-1: contributes ``drag_c2 * v^2`` of deceleration.
    drag_c2: float = 0.0006
    #: Additional deceleration at full brake, m/s^2.
    brake_authority: float = 6.0

    #: Residual inner loop on acceleration error, operating in ACCELERATION
    #: units (m/s^2). It corrects the demand, which the inverse map then
    #: converts to pedals; correcting the pedal directly would break
    #: continuity at the throttle/brake crossover and inject a jerk step.
    use_inner_loop: bool = True
    inner_kp: float = 0.30          # dimensionless
    inner_ki: float = 0.80          # 1/s
    #: Authority of the correction, m/s^2.
    inner_limit: float = 1.50
    #: Low-pass corner applied to the *measured* acceleration, Hz. CARLA's
    #: reported acceleration is differentiated from physics and is noisy;
    #: feeding it raw into the inner loop produces pedal chatter.
    accel_measurement_filter_hz: float = 3.0

    #: Dead-band around the coast acceleration, m/s^2. DEFAULTS TO ZERO.
    #: The inverse map is continuous at the coast point -- both pedals pass
    #: through exactly zero there -- so no dead-band is needed to prevent
    #: chatter. A non-zero band actively harms: it pins realised acceleration
    #: at the coast value inside the band and then produces a jerk step equal
    #: to the band width when the demand leaves it. Measured at 0.10 m/s^2 the
    #: resulting spike was ~6 m/s^3, against a 1 m/s^3 KPI. Retained only as a
    #: study parameter.
    mode_switch_margin: float = 0.0
    mode_switch_hysteresis: float = 0.0

    #: Standstill hold. Below ``standstill_speed`` the vehicle latches a brake
    #: of ``standstill_brake`` and does not release until the demand exceeds
    #: ``standstill_release_accel``.
    #:
    #: Without the latch, a stopped vehicle whose acceleration demand hovers
    #: around zero alternates throttle and brake every tick -- measured at
    #: 30.4 m/s^3 of jerk from a creep/stop oscillation while the platoon was
    #: halted. Real vehicles solve this the same way (hill-hold / auto-hold):
    #: hold the brake and require a definite request to move off.
    standstill_speed: float = 0.15
    standstill_brake: float = 0.30
    standstill_release_accel: float = 0.25
    #: Time over which the hold brake is applied, seconds. Engaging it as a
    #: step produced 25.3 m/s^3 of jerk: a vehicle crawling at 0.15 m/s met a
    #: 0.30 brake in one tick and decelerated at 2.3 m/s^2. Ramping it in is
    #: both smoother and what a real brake actuator does -- the same argument
    #: that already applies to the governor's release.
    standstill_engage_s: float = 0.4
    #: Learn the actuator model's scale online from measured response.
    #:
    #: `throttle_for` inverts a model fitted offline. On a real vehicle that
    #: model is wrong -- the shipped fit predicts 1.5 m/s^2 at 15 m/s where the
    #: CARLA truck delivers far less -- and the error is silent: the throttle
    #: pins at 1.0 and the gap grows without bound.
    #:
    #: With this enabled the mapper compares the acceleration it ASKED for
    #: against the acceleration MEASURED, and corrects a single multiplicative
    #: gain. It converges in a few seconds and turns a fatal calibration
    #: mismatch into a transient. It does not replace `calibrate_throttle.py`,
    #: which fits the full five-coefficient model offline; it is the safety net
    #: for when that has not been run against this vehicle.
    adaptive_gain: bool = True
    #: Bounds on the learned gain. Wide enough for a genuine 3x model error,
    #: narrow enough that noise cannot run away with it.
    adaptive_gain_min: float = 0.25
    adaptive_gain_max: float = 4.0
    #: Learning rate per tick. Slow relative to the control loop, so the
    #: adaptation cannot be mistaken for control action.
    adaptive_rate: float = 0.02

    def validate(self, path: str = "control.mapper") -> None:
        _require(self.a_max_0 > 0, "a_max_0 must be positive", f"{path}.a_max_0")
        _require(
            self.specific_power > 0,
            "specific_power must be positive",
            f"{path}.specific_power",
        )
        _require(self.roll_c0 >= 0, "roll_c0 must be non-negative", f"{path}.roll_c0")
        _require(self.drag_c2 >= 0, "drag_c2 must be non-negative", f"{path}.drag_c2")
        _require(
            self.brake_authority > 0,
            "brake_authority must be positive",
            f"{path}.brake_authority",
        )
        _require(
            self.standstill_speed > 0,
            "standstill_speed must be positive",
            f"{path}.standstill_speed",
        )
        _require(
            0.0 < self.standstill_brake <= 1.0,
            "standstill_brake must lie in (0,1]",
            f"{path}.standstill_brake",
        )
        _require(
            self.standstill_engage_s > 0,
            "standstill_engage_s must be positive",
            f"{path}.standstill_engage_s",
        )
        _require(
            self.standstill_release_accel > 0,
            (
                "standstill_release_accel must be positive: a zero release "
                "threshold reintroduces the creep/stop oscillation the latch "
                "exists to prevent"
            ),
            f"{path}.standstill_release_accel",
        )
        _require(
            self.accel_measurement_filter_hz > 0,
            "accel_measurement_filter_hz must be positive",
            f"{path}.accel_measurement_filter_hz",
        )
        _require(
            self.mode_switch_margin >= 0,
            "mode_switch_margin must be non-negative",
            f"{path}.mode_switch_margin",
        )
        _require(
            self.inner_limit >= 0.0,
            "inner_limit must be non-negative (units: m/s^2)",
            f"{path}.inner_limit",
        )
        _require(
            self.inner_kp >= 0.0 and self.inner_ki >= 0.0,
            "inner-loop gains must be non-negative",
            f"{path}.inner_kp",
        )


@dataclass(frozen=True, slots=True)
class SafetyConfig:
    """Independent safety governor thresholds."""

    enabled: bool = True
    #: TTC below this triggers emergency braking. KPI requires TTC > 1.0 s at
    #: all times, so the trigger sits above the KPI threshold.
    #: TTC below which the governor intervenes, seconds.
    #:
    #: 2.5 s, not 1.5. The threshold must EXCEED the time the vehicle needs to
    #: stop, or the intervention is committed too late to prevent the impact it
    #: exists to prevent. A 10-tonne truck at 16 m/s needs 2.3 s to stop even at
    #: the 7 m/s^2 emergency rate; at 1.5 s the brake is applied with the
    #: collision already unavoidable. Measured live at 1.5 s: minimum gap
    #: 0.058 m and impact decelerations above 200 m/s^2, with the governor
    #: reporting only 4.8% engagement -- it was firing, just far too late.
    #:
    #: Raising it trades some nuisance braking for actually preventing
    #: collisions, which is the correct trade for a safety governor.
    ttc_threshold_s: float = 2.5
    #: Absolute minimum gap regardless of speed, metres.
    min_gap_m: float = 4.0
    #: Gap below which the platoon aborts.
    abort_gap_m: float = 2.0
    #: Ticks the trigger must persist before intervening, to reject estimator
    #: transients. At 20 Hz, 2 ticks = 100 ms.
    trigger_persistence_ticks: int = 2
    #: Minimum time the intervention is held once triggered, seconds. Prevents
    #: the governor releasing the instant TTC recovers -- which it does the
    #: moment the brake takes effect, producing a brake/release oscillation.
    min_hold_s: float = 0.5
    #: Time over which the brake is ramped out when the trigger clears,
    #: seconds. Releasing full brake in one tick is a comfort hazard in its own
    #: right: measured, an abrupt release produced 77.8 m/s^3 of jerk on the
    #: tick after the override ended -- larger than anything the intervention
    #: itself caused. Real AEB systems ramp out for the same reason.
    release_s: float = 0.8

    def validate(self, path: str = "control.safety") -> None:
        _require(
            self.ttc_threshold_s > 0,
            "ttc_threshold_s must be positive",
            f"{path}.ttc_threshold_s",
        )
        _require(
            0 < self.abort_gap_m < self.min_gap_m,
            "require 0 < abort_gap_m < min_gap_m",
            f"{path}.abort_gap_m",
        )
        _require(
            self.trigger_persistence_ticks >= 1,
            "trigger_persistence_ticks must be at least 1",
            f"{path}.trigger_persistence_ticks",
        )
        _require(self.min_hold_s >= 0, "min_hold_s must be non-negative",
                 f"{path}.min_hold_s")
        _require(self.release_s > 0, "release_s must be positive", f"{path}.release_s")


@dataclass(frozen=True, slots=True)
class ControlConfig:
    longitudinal: LongitudinalConfig = field(default_factory=LongitudinalConfig)
    lateral: LateralConfig = field(default_factory=LateralConfig)
    mapper: MapperConfig = field(default_factory=MapperConfig)
    safety: SafetyConfig = field(default_factory=SafetyConfig)
    #: Independent safety governor. Disabling it is the Phase 6 "no governor"
    #: control condition, not a convenience switch.
    safety_monitor: str = "passthrough"    # {"passthrough", "ttc"}
    #: Tactical planner. "fixed" and "comm_aware" are retained permanently as
    #: Phase 6 control conditions isolating what the FSM contributes.
    planner: str = "comm_aware"            # {"fixed", "comm_aware", "fsm"}

    def validate(self, path: str = "control") -> None:
        self.longitudinal.validate(f"{path}.longitudinal")
        self.lateral.validate(f"{path}.lateral")
        self.mapper.validate(f"{path}.mapper")
        self.safety.validate(f"{path}.safety")
        planners = {"fixed", "comm_aware", "fsm"}
        _require(
            self.planner in planners,
            f"planner must be one of {sorted(planners)}, got {self.planner!r}",
            f"{path}.planner",
        )
        valid = {"passthrough", "ttc"}
        _require(
            self.safety_monitor in valid,
            f"safety_monitor must be one of {sorted(valid)}, got {self.safety_monitor!r}",
            f"{path}.safety_monitor",
        )


# --------------------------------------------------------------------------- #
# Telemetry and reproducibility
# --------------------------------------------------------------------------- #
@dataclass(frozen=True, slots=True)
class LoggingConfig:
    output_root: str = "runs"
    #: Rows buffered before a disk flush. Streaming writes mean a crashed run
    #: still yields all data up to the last flush.
    flush_every: int = 100
    write_csv: bool = True
    #: Parquet is ~5x smaller and typed; used for the Phase 6 batch sweeps.
    write_parquet: bool = False
    console_level: str = "INFO"
    file_level: str = "DEBUG"
    #: Record per-tick wall-clock compute cost, supporting the real-time
    #: feasibility argument separately from the synchronous-mode KPIs.
    profile_ticks: bool = True
    #: Save a copy of the resolved config into the run directory.
    snapshot_config: bool = True
    log_every_n_ticks: int = 1

    def validate(self, path: str = "logging") -> None:
        _require(self.flush_every >= 1, "flush_every must be at least 1", f"{path}.flush_every")
        _require(
            self.log_every_n_ticks >= 1,
            "log_every_n_ticks must be at least 1",
            f"{path}.log_every_n_ticks",
        )
        _require(
            self.write_csv or self.write_parquet,
            "at least one telemetry output format must be enabled",
            f"{path}.write_csv",
        )
        levels = {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}
        for attr in ("console_level", "file_level"):
            value = getattr(self, attr)
            _require(
                value.upper() in levels,
                f"{attr} must be one of {sorted(levels)}, got {value!r}",
                f"{path}.{attr}",
            )


@dataclass(frozen=True, slots=True)
class SeedConfig:
    """Single master seed; every component seed is derived from it.

    Derivation rather than independent seeds means one number in the run
    metadata reproduces the entire stochastic state of the experiment.
    """

    master_seed: int = 42
    #: Explicit override for CARLA's TrafficManager; ``None`` derives it.
    traffic_manager_seed: Optional[int] = None

    def validate(self, path: str = "seed") -> None:
        _require(
            self.master_seed >= 0,
            "master_seed must be non-negative",
            f"{path}.master_seed",
        )


@dataclass(frozen=True, slots=True)
class LeaderConfig:
    """Scripted leader speed profile.

    The leader is *not* an autopilot: reproducible experiments need a leader
    whose velocity trajectory is identical in every repetition, and CARLA's
    TrafficManager gives no such guarantee. Each profile is an explicit
    function of simulation time.

    ``sine`` is the string-stability excitation: a sinusoidal speed
    perturbation whose amplitude is compared vehicle to vehicle to obtain the
    error gain that is the project's headline metric.

    **Steering.** By default the leader's *lateral* control is handed to CARLA's
    Traffic Manager (``use_autopilot``), while its *speed* continues to follow
    the profile below. The reproducibility argument above concerns the velocity
    trajectory, which the profile still fixes; it never required hand-rolling
    lane following, and doing so added a class of map-dependent failure the
    project is not about. See ``use_autopilot``.
    """

    #: Hand the leader's STEERING to CARLA's Traffic Manager.
    #:
    #: The right default for this project: the contribution being assessed is
    #: the FOLLOWER platooning logic, and the leader only has to be a plausible
    #: lead vehicle. The Traffic Manager handles junctions, curvature and lane
    #: discipline correctly on every map because it is part of the simulator.
    #:
    #: Hand-rolling it produced lane-graph queries that returned parallel lanes,
    #: cached paths that went stale, and steering that saturated at full lock on
    #: a divided highway -- measured on Town04, the leader left the carriageway
    #: within 24 s. None of it was reproducible offline, where the lane is one
    #: straight infinite line.
    #:
    #: Speed still follows the profile, applied through the Traffic Manager's
    #: desired-speed control, so constant / step / sine excitation is preserved
    #: and the experiments are unchanged.
    #:
    #: Set false for the project's own lane-follower, which is what Phases 1-6
    #: measured and remains a legitimate comparison.
    use_autopilot: bool = True

    #: {"constant", "step", "sine", "brake", "ramp"}
    profile: str = "constant"
    cruise_speed_kmh: float = 80.0
    #: Time at which the manoeuvre begins, measured from the end of warm-up.
    event_time_s: float = 20.0
    #: Target speed after a step, km/h.
    step_speed_kmh: float = 60.0
    #: Deceleration demanded by the "brake" profile, m/s^2.
    brake_decel: float = 4.0
    #: Duration of the braking event, seconds.
    brake_duration_s: float = 4.0
    #: Sinusoidal excitation, for the string-stability frequency response.
    sine_amplitude_kmh: float = 4.0
    sine_period_s: float = 15.0
    #: Rate for the "ramp" profile, m/s^2.
    ramp_accel: float = 0.5
    #: Jerk limit on the leader's own acceleration, m/s^3.
    #: A speed *step* is a discontinuity in the setpoint, not a licence for a
    #: discontinuity in acceleration: without this the leader demands ~100
    #: m/s^3 of its own drivetrain, and the follower error that results
    #: measures the unrealisable input rather than the controller under test.
    #: The "brake" profile is deliberately exempt -- it exists to be a hard,
    #: uncomfortable input.
    max_jerk: float = 1.0

    def validate(self, path: str = "leader") -> None:
        valid = {"constant", "step", "sine", "brake", "ramp"}
        _require(
            self.profile in valid,
            f"profile must be one of {sorted(valid)}, got {self.profile!r}",
            f"{path}.profile",
        )
        _require(
            self.cruise_speed_kmh > 0,
            "cruise_speed_kmh must be positive",
            f"{path}.cruise_speed_kmh",
        )
        _require(
            self.event_time_s >= 0,
            "event_time_s must be non-negative",
            f"{path}.event_time_s",
        )
        _require(
            self.step_speed_kmh >= 0,
            "step_speed_kmh must be non-negative",
            f"{path}.step_speed_kmh",
        )
        _require(self.brake_decel > 0, "brake_decel must be positive", f"{path}.brake_decel")
        _require(
            self.sine_period_s > 0,
            "sine_period_s must be positive",
            f"{path}.sine_period_s",
        )
        _require(
            self.sine_amplitude_kmh >= 0,
            "sine_amplitude_kmh must be non-negative",
            f"{path}.sine_amplitude_kmh",
        )
        _require(self.max_jerk > 0, "max_jerk must be positive", f"{path}.max_jerk")


@dataclass(frozen=True, slots=True)
class CutInConfig:
    """A foreign vehicle merging into the platoon gap (Phase 5).

    The intruder is a real spawned actor driven by an explicit trajectory, not
    a synthetic radar return: a synthetic target would exercise the association
    logic while bypassing the physics, so the follower's radar would see
    something it could never actually collide with and the safety result would
    be meaningless.
    """

    enabled: bool = False
    blueprint: str = "vehicle.tesla.model3"
    #: Which follower's gap is taken. 1 is the first follower.
    target_index: int = 1
    #: Seconds after the scenario starts before the intruder appears.
    spawn_time_s: float = 25.0
    #: Seconds it then travels alongside before merging.
    merge_delay_s: float = 3.0
    #: Duration of the lateral move, seconds. A real lane change at highway
    #: speed takes 3-5 s; anything faster is an evasive manoeuvre, not a
    #: cut-in, and would test the emergency path rather than the tactical one.
    merge_duration_s: float = 4.0
    #: Starting lateral offset from the platoon's lane centre, metres.
    lane_offset_m: float = 3.5
    #: Longitudinal offset ahead of the target follower at spawn, metres.
    longitudinal_offset_m: float = 12.0
    speed_kmh: float = 80.0
    #: Cross-track proportional gain of the intruder's lateral controller.
    steer_gain: float = 0.08
    #: Heading damping gain. Cross-track error alone integrates through the
    #: vehicle kinematics, so a proportional law on it overshoots; damping on
    #: heading makes the approach asymptotic.
    heading_gain: float = 0.9
    #: Where in the gap the intruder is placed, as a fraction from the
    #: follower's bumper. 0.5 is mid-gap. Expressed as a fraction because the
    #: gap scales with speed under the time-headway policy, so a fixed offset
    #: would mean something different at every cruise speed.
    gap_fraction: float = 0.5
    #: Lateral half-width used to declare the intruder "in lane", metres.
    #: Matched to estimation.lane_half_width so the scenario's notion of
    #: entering the lane is the same as the associator's gate -- otherwise the
    #: measured detection latency would include a definitional offset.
    lane_half_width_m: float = 1.8

    def validate(self, path: str = "cutin") -> None:
        _require(
            self.target_index >= 1,
            "target_index must be at least 1 (0 is the leader)",
            f"{path}.target_index",
        )
        _require(
            self.spawn_time_s >= 0,
            "spawn_time_s must be non-negative",
            f"{path}.spawn_time_s",
        )
        _require(
            self.merge_duration_s > 0,
            "merge_duration_s must be positive",
            f"{path}.merge_duration_s",
        )
        _require(
            abs(self.lane_offset_m) >= 2.0,
            (
                "lane_offset_m must be at least one half-lane (2 m): a smaller "
                "offset spawns the intruder inside the platoon's own lane"
            ),
            f"{path}.lane_offset_m",
        )
        _require(
            self.longitudinal_offset_m > 0,
            "longitudinal_offset_m must be positive",
            f"{path}.longitudinal_offset_m",
        )
        _require(self.speed_kmh > 0, "speed_kmh must be positive", f"{path}.speed_kmh")
        _require(
            0.1 <= self.gap_fraction <= 0.9,
            (
                "gap_fraction must lie in [0.1, 0.9]: outside that the intruder "
                "spawns on top of one of the platoon vehicles rather than between "
                "them"
            ),
            f"{path}.gap_fraction",
        )
        _require(
            self.heading_gain >= 0,
            "heading_gain must be non-negative",
            f"{path}.heading_gain",
        )


@dataclass(frozen=True, slots=True)
class ExperimentConfig:
    name: str = "phase0_foundation"
    description: str = ""
    #: A LABEL, recorded in run metadata for grouping results. It selects no
    #: behaviour whatsoever.
    #:
    #: Spelled out because the name invites the opposite assumption, and that
    #: assumption was made: configs/scenarios/emergency_braking.yaml sets
    #: `scenario: emergency_braking` and describes "a hard deceleration from
    #: cruise", while leaving `leader.profile` at the inherited "constant" --
    #: so its leader never brakes and the run measures steady cruise under a
    #: file named for braking. The manoeuvre is chosen by `leader.profile`
    #: ({constant, step, sine, brake, ramp}) and by `cutin.enabled`; nothing
    #: reads this field.
    scenario: str = "steady_cruise"
    #: Repetitions with distinct derived seeds. Results are reported as
    #: mean +/- CI across repetitions, never as a single run.
    repetitions: int = 1
    tags: Tuple[str, ...] = ()
    #: Speed below which comfort jerk is measured but not judged, m/s.
    #:
    #: Ride-comfort specifications describe vibration experienced at road speed
    #: (ISO 2631 is defined for whole-body vibration in a moving vehicle). At
    #: crawl speed the acceleration trace is dominated by discrete stopping
    #: transients -- the brake taking hold, the vehicle settling -- which are
    #: unavoidable and are not what the jerk KPI is about. Measured in the
    #: emergency-braking scenario: p99 jerk is 0.67 m/s^3 in normal cruise and
    #: 5.06 during the stop-and-crawl phase, on the same controller.
    #:
    #: Low-speed ticks are counted and reported separately, never discarded
    #: silently. This is a uniform rule applied to every scenario, not a
    #: scenario-specific exemption.
    comfort_min_speed_ms: float = 5.0
    #: Half-width of the platoon-stability band, metres. A follower is counted
    #: as "in formation" while its gap error stays inside +/- this value; the
    #: reported percentage is over the post-settling window.
    stability_band_m: float = 10.0
    #: Seconds of simulation discarded before KPI accumulation begins.
    #: The platoon spawns at a fixed gap that is generally not the policy's
    #: desired gap at cruise, so the opening seconds are a deliberate
    #: gap-closing manoeuvre. Including them would report a transient that the
    #: experiment did not set out to measure. This is an analysis window, not
    #: a filter: the telemetry still contains every tick.
    kpi_settle_s: float = 15.0

    def validate(self, path: str = "experiment") -> None:
        _require(bool(self.name), "name must not be empty", f"{path}.name")
        _require(
            self.repetitions >= 1,
            "repetitions must be at least 1",
            f"{path}.repetitions",
        )
        _require(
            self.stability_band_m > 0,
            "stability_band_m must be positive",
            f"{path}.stability_band_m",
        )
        _require(
            self.comfort_min_speed_ms >= 0,
            "comfort_min_speed_ms must be non-negative",
            f"{path}.comfort_min_speed_ms",
        )
        _require(
            self.kpi_settle_s >= 0,
            "kpi_settle_s must be non-negative",
            f"{path}.kpi_settle_s",
        )


# --------------------------------------------------------------------------- #
# Root
# --------------------------------------------------------------------------- #
@dataclass(frozen=True, slots=True)
class RootConfig:
    """Complete resolved configuration for one run."""

    experiment: ExperimentConfig = field(default_factory=ExperimentConfig)
    carla: CarlaConfig = field(default_factory=CarlaConfig)
    simulation: SimulationConfig = field(default_factory=SimulationConfig)
    platoon: PlatoonConfig = field(default_factory=PlatoonConfig)
    spacing: SpacingConfig = field(default_factory=SpacingConfig)
    leader: LeaderConfig = field(default_factory=LeaderConfig)
    cutin: CutInConfig = field(default_factory=CutInConfig)
    sensors: SensorsConfig = field(default_factory=SensorsConfig)
    estimation: EstimationConfig = field(default_factory=EstimationConfig)
    v2v: V2VConfig = field(default_factory=V2VConfig)
    control: ControlConfig = field(default_factory=ControlConfig)
    logging: LoggingConfig = field(default_factory=LoggingConfig)
    seed: SeedConfig = field(default_factory=SeedConfig)

    def validate(self) -> None:
        """Validate every section, then the cross-section invariants."""
        self.experiment.validate()
        self.carla.validate()
        self.simulation.validate()
        self.platoon.validate()
        self.spacing.validate()
        self.leader.validate()
        self.cutin.validate()
        self.sensors.validate()
        self.estimation.validate()
        self.v2v.validate()
        self.control.validate()
        self.logging.validate()
        self.seed.validate()
        self._validate_cross_section()

    def _validate_cross_section(self) -> None:
        """Invariants that span sections.

        These are the constraints most likely to be violated by an otherwise
        plausible YAML file, and each one would produce a run that looks
        successful while measuring something other than what was intended.
        """
        dt = self.simulation.fixed_delta_seconds

        # A V2V send rate above the tick rate is unachievable: the transmitter
        # is driven by the world tick and cannot emit between ticks.
        _require(
            self.v2v.send_rate_hz <= self.simulation.rate_hz + 1e-9,
            (
                f"v2v.send_rate_hz={self.v2v.send_rate_hz} exceeds the simulation "
                f"rate {self.simulation.rate_hz:.1f} Hz; the transmitter cannot "
                "emit between world ticks"
            ),
            "v2v.send_rate_hz",
        )

        # Sub-tick latency is not representable by a tick-driven channel.
        if self.v2v.enabled and self.v2v.latency_mean_s > 0:
            _require(
                self.v2v.latency_mean_s >= dt,
                (
                    f"v2v.latency_mean_s={self.v2v.latency_mean_s} is below one "
                    f"timestep ({dt}); it would quantise to zero delay. Either "
                    "raise the latency or lower fixed_delta_seconds"
                ),
                "v2v.latency_mean_s",
            )

        # Spawn gap must not start inside the safety envelope, or the safety
        # monitor fires on tick 1 and the run measures recovery, not cruise.
        _require(
            self.platoon.initial_gap_m > self.control.safety.min_gap_m,
            (
                f"platoon.initial_gap_m={self.platoon.initial_gap_m} is inside the "
                f"safety envelope min_gap_m={self.control.safety.min_gap_m}; the "
                "safety monitor would trigger on the first tick"
            ),
            "platoon.initial_gap_m",
        )

        # The desired gap at cruise must be representable by the policy limits.
        cruise_ms = self.platoon.target_cruise_kmh / 3.6
        if self.spacing.policy_type is SpacingPolicyType.CONSTANT_TIME_HEADWAY:
            desired = self.spacing.standstill_gap_m + self.spacing.time_headway_s * cruise_ms
        else:
            desired = self.spacing.fixed_gap_m
        _require(
            self.spacing.min_gap_m <= desired <= self.spacing.max_gap_m,
            (
                f"the desired gap at cruise ({desired:.1f} m) falls outside "
                f"[{self.spacing.min_gap_m}, {self.spacing.max_gap_m}] m"
            ),
            "spacing",
        )

        # A sinusoidal excitation needs enough samples per period to be a
        # sinusoid rather than a staircase; below ~20 samples the measured
        # error gain reflects sampling, not vehicle dynamics.
        if self.leader.profile == "sine":
            samples = self.leader.sine_period_s / dt
            _require(
                samples >= 20,
                (
                    f"leader.sine_period_s={self.leader.sine_period_s} gives only "
                    f"{samples:.0f} samples per period at dt={dt}; the string-"
                    "stability excitation would be a staircase"
                ),
                "leader.sine_period_s",
            )

        # A sinusoidal speed excitation of amplitude A and angular frequency w
        # demands peak acceleration A*w and peak jerk A*w^2 from EVERY vehicle.
        # If that consumes the whole comfort budget the followers saturate and
        # fall progressively behind, and the experiment measures actuator
        # saturation rather than string stability -- with divergent spacing
        # errors that look exactly like instability. Require the excitation to
        # leave headroom for the controller to correct spacing error with.
        if self.leader.profile == "sine":
            amplitude = self.leader.sine_amplitude_kmh / 3.6
            omega = 2.0 * math.pi / self.leader.sine_period_s
            required_accel = amplitude * omega
            budget = 0.6 * self.control.longitudinal.max_accel
            _require(
                required_accel <= budget,
                (
                    f"the sine excitation demands {required_accel:.2f} m/s^2 of peak "
                    f"acceleration, above the {budget:.2f} m/s^2 budget "
                    f"(60% of max_accel={self.control.longitudinal.max_accel}). "
                    "Followers would saturate and the run would measure actuator "
                    "limits, not string stability. Reduce sine_amplitude_kmh or "
                    "lengthen sine_period_s."
                ),
                "leader.sine_amplitude_kmh",
            )
            required_jerk = amplitude * omega * omega
            _require(
                required_jerk <= self.control.longitudinal.max_jerk,
                (
                    f"the sine excitation demands {required_jerk:.2f} m/s^3 of peak "
                    f"jerk, above max_jerk={self.control.longitudinal.max_jerk}"
                ),
                "leader.sine_period_s",
            )

        # The leader's cruise target defines the operating point the spacing
        # policy was sized for; a silent mismatch would make the desired gap
        # unreachable.
        _require(
            abs(self.leader.cruise_speed_kmh - self.platoon.target_cruise_kmh) < 1e-6,
            (
                f"leader.cruise_speed_kmh={self.leader.cruise_speed_kmh} disagrees "
                f"with platoon.target_cruise_kmh={self.platoon.target_cruise_kmh}"
            ),
            "leader.cruise_speed_kmh",
        )

        # Sensor-driven estimation needs a ranging sensor -- radar or lidar,
        # selected by estimation.perception_source. Falling back silently to a
        # gapless estimate would make the follower coast at its set speed and
        # look like a controller failure.
        if self.estimation.estimator in ("sensor", "fused"):
            using_lidar = self.estimation.perception_source == "lidar"
            ranging_enabled = (
                self.sensors.lidar.enabled if using_lidar else self.sensors.radar.enabled
            )
            _require(
                ranging_enabled,
                (
                    f"estimation.estimator={self.estimation.estimator!r} with "
                    f"perception_source={self.estimation.perception_source!r} requires "
                    f"sensors.{'lidar' if using_lidar else 'radar'}.enabled"
                ),
                "estimation.estimator",
            )
            # The ranging sensor must see past the desired gap with margin, or
            # the target leaves the sensor's range during any gap-opening
            # transient and the track drops exactly when it is needed.
            desired = self.spacing.standstill_gap_m + (
                self.spacing.degraded_time_headway_s * cruise_ms
            )
            sensor_range = (
                self.sensors.lidar.range_m if using_lidar else self.sensors.radar.range_m
            )
            _require(
                sensor_range >= desired * 1.5,
                (
                    f"sensors.{'lidar' if using_lidar else 'radar'}.range_m="
                    f"{sensor_range} is less than 1.5x the widest desired gap "
                    f"({desired:.1f} m); the target would leave sensor range "
                    "during a gap-opening transient"
                ),
                f"sensors.{'lidar' if using_lidar else 'radar'}.range_m",
            )

        # The filter's assumed range noise should be within a factor of a few
        # of the sensor's measured noise. Far below it and the filter trusts
        # noise as signal; far above and it ignores good measurements and
        # lags. Neither is fatal, so this is a bounded sanity check rather
        # than an exact-match requirement.
        #
        # Radar's range_rate_std is checked against the sensor's own measured
        # velocity noise; lidar has no such field, because it has no velocity
        # field at all -- its range rate comes from differencing successive
        # range measurements, which SensorStateEstimator derives its own
        # measurement-noise figure for rather than reading one from the
        # schema, so there is nothing to cross-check here for lidar.
        if (
            self.estimation.estimator in ("sensor", "fused")
            and self.estimation.perception_source == "radar"
            and self.sensors.radar.enabled
        ):
            for filter_std, sensor_std, key in (
                (self.estimation.range_std,
                 self.sensors.radar.range_noise_std, "range_std"),
                (self.estimation.range_rate_std,
                 self.sensors.radar.range_rate_noise_std, "range_rate_std"),
            ):
                ratio = filter_std / sensor_std
                _require(
                    0.2 <= ratio <= 5.0,
                    (
                        f"estimation.{key}={filter_std} is {ratio:.1f}x the radar's "
                        f"measured noise ({sensor_std}). Below ~0.2x the filter "
                        "treats noise as signal; above ~5x it ignores good "
                        "measurements and lags."
                    ),
                    f"estimation.{key}",
                )

        if self.estimation.estimator == "fused":
            _require(
                self.v2v.enabled,
                (
                    "estimation.estimator='fused' requires v2v.enabled; without a "
                    "link the fused estimator degrades to the sensor estimator and "
                    "the run would not measure what its name claims"
                ),
                "estimation.estimator",
            )
            period = 1.0 / self.v2v.send_rate_hz
            _require(
                self.v2v.timeout_s > period,
                (
                    f"v2v.timeout_s={self.v2v.timeout_s} is not greater than the "
                    f"transmission period ({period:.3f} s); the link would be "
                    "declared LOST between consecutive messages even on a perfect "
                    "channel"
                ),
                "v2v.timeout_s",
            )
            _require(
                self.v2v.staleness_threshold_s >= period,
                (
                    f"v2v.staleness_threshold_s={self.v2v.staleness_threshold_s} is "
                    f"below the transmission period ({period:.3f} s); every message "
                    "would be DEGRADED on arrival"
                ),
                "v2v.staleness_threshold_s",
            )

        if self.cutin.enabled:
            _require(
                self.cutin.target_index < self.platoon.size,
                (
                    f"cutin.target_index={self.cutin.target_index} exceeds the "
                    f"platoon size {self.platoon.size}; there is no such follower"
                ),
                "cutin.target_index",
            )
            _require(
                self.control.planner == "fsm",
                (
                    "cutin.enabled requires control.planner='fsm'; the simpler "
                    "planners have no CUTIN_RESPONSE state and would regulate "
                    "against a vehicle that is no longer ahead"
                ),
                "control.planner",
            )

        # Warm-up must be long enough for the slowest sensor to deliver at
        # least one frame, else Phase 2 estimators start on empty buffers.
        slowest_tick = max(
            self.sensors.radar.sensor_tick_s if self.sensors.radar.enabled else 0.0,
            self.sensors.lidar.sensor_tick_s if self.sensors.lidar.enabled else 0.0,
            self.sensors.gnss.sensor_tick_s if self.sensors.gnss.enabled else 0.0,
            self.sensors.imu.sensor_tick_s if self.sensors.imu.enabled else 0.0,
        )
        if slowest_tick > 0:
            _require(
                self.simulation.warmup_ticks * dt >= slowest_tick,
                (
                    f"warmup ({self.simulation.warmup_ticks * dt:.2f} s) is shorter "
                    f"than the slowest sensor period ({slowest_tick:.2f} s)"
                ),
                "simulation.warmup_ticks",
            )
