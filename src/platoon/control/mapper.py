"""Map desired acceleration to throttle and brake using a speed-dependent vehicle model and
a residual PI correction.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Optional

from platoon.config.schema import MapperConfig
from platoon.core.exceptions import ConfigError
from platoon.core.types import ControlCommand, EgoState
from platoon.telemetry.console import get_logger
from platoon.utils.hysteresis import Hysteresis

__all__ = ["LongitudinalModel", "ControlMapper", "MapperDiagnostics"]

_log = get_logger(__name__)

#: Report persistent braking above this achieved/demanded ratio.
_BRAKE_OVERSHOOT_RATIO = 2.0

#: Consecutive over-braking ticks before a calibration warning.
_BRAKE_OVERSHOOT_TICKS = 8

#: Speed below which over-braking is expected rather than diagnostic: the
#: standstill latch (mapper.standstill_brake) holds a stopped vehicle
#: deliberately, and the model is not claimed to hold as the wheels stop.
_BRAKE_CHECK_MIN_SPEED = 2.0

#: Demand below which the ratio is meaningless -- dividing a large measured
#: value by a near-zero demand produces an arbitrary multiple, m/s^2.
_BRAKE_CHECK_MIN_DEMAND = 0.5

#: Ticks after an external override during which the brake check is suspended.
#: Covers the governor's minimum hold (control.safety.min_hold_s, 0.5 s) plus
#: the settling of the measured-acceleration filter, so the deceleration the
#: governor caused is never charged to the actuator model.
_OVERRIDE_BLACKOUT_TICKS = 15

#: Speed floor for the power-limited branch, m/s. Below this the model is
#: torque limited and ``a_open`` saturates at ``a_max_0``.
_SPEED_EPS = 0.5


@dataclass(frozen=True, slots=True)
class LongitudinalModel:
    """Invertible acceleration model of the vehicle's longitudinal response."""

    a_max_0: float = 2.2
    specific_power: float = 17.6
    roll_c0: float = 0.15
    drag_c2: float = 0.0006
    brake_authority: float = 6.0
    throttle_exponent: float = 1.0
    brake_exponent: float = 1.0

    # forward
    def tractive_max(self, speed: float) -> float:
        """Drivetrain acceleration available at full throttle, m/s^2.

        Torque limited at low speed, power limited above it. This speed
        dependence -- a factor of ~3 across the operating range -- is exactly
        why a constant throttle-to-acceleration gain cannot work.
        """
        return min(self.a_max_0, self.specific_power / max(abs(speed), _SPEED_EPS))

    def accel_coast(self, speed: float) -> float:
        """Acceleration with both pedals released, m/s^2 (negative)."""
        return -(self.roll_c0 + self.drag_c2 * speed * speed)

    def accel_open(self, speed: float) -> float:
        """Net acceleration at full throttle, m/s^2. Zero at top speed."""
        return self.tractive_max(speed) + self.accel_coast(speed)

    def top_speed(self) -> float:
        """Speed at which full throttle no longer accelerates, m/s."""
        lo, hi = 0.0, 200.0
        for _ in range(60):  # bisection; accel_open is monotone decreasing
            mid = 0.5 * (lo + hi)
            if self.accel_open(mid) > 0.0:
                lo = mid
            else:
                hi = mid
        return 0.5 * (lo + hi)

    def accel_for(self, throttle: float, brake: float, speed: float) -> float:
        """Predicted acceleration for a pedal pair. Used by the calibrator."""
        coast = self.accel_coast(speed)
        if brake > 0.0:
            return coast - brake ** self.brake_exponent * self.brake_authority
        return coast + throttle ** self.throttle_exponent * self.tractive_max(speed)

    # inverse
    def throttle_for(self, desired_accel: float, speed: float) -> float:
        """Throttle achieving ``desired_accel``, clamped to [0, 1]."""
        tractive = self.tractive_max(speed)
        if tractive <= 1e-6:  # pragma: no cover - degenerate calibration
            return 0.0
        fraction = max(
            0.0, min(1.0, (desired_accel - self.accel_coast(speed)) / tractive)
        )
        return fraction ** (1.0 / self.throttle_exponent)

    def brake_for(self, desired_accel: float, speed: float) -> float:
        """Brake achieving ``desired_accel``, clamped to [0, 1]."""
        coast = self.accel_coast(speed)
        fraction = max(0.0, min(1.0, (coast - desired_accel) / self.brake_authority))
        return fraction ** (1.0 / self.brake_exponent)

    # persistence
    @classmethod
    def from_config(cls, config: MapperConfig) -> "LongitudinalModel":
        """Build from config, preferring a calibration file when present."""
        if config.calibration_path:
            path = Path(config.calibration_path)
            if path.exists():
                model = cls.load(path)
                _log.info("loaded throttle calibration from %s: %s", path, model)
                return model
            _log.warning(
                "calibration file %s not found; using schema defaults. Run "
                "scripts/calibrate_throttle.py to fit this vehicle.", path,
            )
        return cls(
            a_max_0=config.a_max_0,
            specific_power=config.specific_power,
            roll_c0=config.roll_c0,
            drag_c2=config.drag_c2,
            brake_authority=config.brake_authority,
            throttle_exponent=config.throttle_exponent,
            brake_exponent=config.brake_exponent,
        )

    @classmethod
    def load(cls, path: Path) -> "LongitudinalModel":
        try:
            data = json.loads(Path(path).read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ConfigError(f"could not read calibration {path}: {exc}") from exc
        fields = {f for f in cls.__dataclass_fields__}
        unknown = set(data) - fields - {"metadata"}
        if unknown:
            raise ConfigError(f"unknown keys in calibration {path}: {sorted(unknown)}")
        return cls(**{k: float(v) for k, v in data.items() if k in fields})

    def save(self, path: Path, metadata: Optional[dict] = None) -> Path:
        payload = asdict(self)
        if metadata:
            payload["metadata"] = metadata
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return out

    def __repr__(self) -> str:  # pragma: no cover - diagnostic
        return (
            f"LongitudinalModel(a_max_0={self.a_max_0:.2f}, "
            f"P/m={self.specific_power:.1f}, c0={self.roll_c0:.3f}, "
            f"c2={self.drag_c2:.5f}, brake={self.brake_authority:.1f}, "
            f"throttle_exp={self.throttle_exponent:.2f}, "
            f"brake_exp={self.brake_exponent:.2f})"
        )


@dataclass(frozen=True, slots=True)
class MapperDiagnostics:
    """Internal state of the last mapping, for telemetry and tuning."""

    desired_accel: float = 0.0
    measured_accel: float = 0.0
    accel_error: float = 0.0
    feedforward: float = 0.0
    inner_correction: float = 0.0
    coast_accel: float = 0.0
    open_accel: float = 0.0
    mode: str = "coast"  # {"throttle", "brake", "coast"}


class ControlMapper:
    """Maps desired acceleration and steering to a :class:`ControlCommand`.

    Satisfies :class:`platoon.core.interfaces.ControlMapper`.
    """

    def __init__(self, config: MapperConfig, model: Optional[LongitudinalModel] = None) -> None:
        self._cfg = config
        self._model = model or LongitudinalModel.from_config(config)
        self._integral = 0.0
        self._filtered_accel: Optional[float] = None
        self._mode = "coast"
        #: Whether the pedal saturated on the previous tick, per direction.
        #: Feeds the inner loop's conditional integration.
        self._last_saturated_high = False
        self._last_saturated_low = False
        #: Whether the standstill hold is latched. See ``to_command``.
        self._holding = False
        #: Hold brake currently applied, ramped rather than stepped.
        self._hold_brake = 0.0
        #: Ticks spent at full throttle while still short of the demand. A run
        #: of these means the ACTUATOR MODEL is wrong for this vehicle, not
        #: that the controller is mis-tuned.
        self._starved = 0
        self._starve_warned = False
        self._over_braked = 0
        self._over_brake_warned = False
        self._override_blackout = 0
        #: Multiplicative correction on the model's predicted capability,
        #: learned online. 1.0 means the fitted model is believed exactly.
        self._gain = 1.0
        self._gain_logged = False
        self._last_request = 0.0
        self._diagnostics = MapperDiagnostics()

    # interface
    def _adapt(self, requested: float, measured: float, speed: float) -> None:
        """Learn the ratio between requested and delivered acceleration."""
        cfg = self._cfg
        if not cfg.adaptive_gain:
            return
        if requested < 0.15 or speed < 1.0:
            return
        if measured < -0.5:  # braking or an impact
            return
        ratio = max(0.05, min(20.0, measured / requested))
        # The gain multiplies the DEMAND, so under-delivery means it must rise.
        target = self._gain / ratio if ratio > 0.05 else cfg.adaptive_gain_max
        target = max(cfg.adaptive_gain_min, min(cfg.adaptive_gain_max, target))
        self._gain += cfg.adaptive_rate * (target - self._gain)
        self._gain = max(cfg.adaptive_gain_min,
                         min(cfg.adaptive_gain_max, self._gain))
        if not self._gain_logged and abs(self._gain - 1.0) > 0.35:
            self._gain_logged = True
            _log.info(
                "actuator model correction learned online: demand scaled by "
                "%.2f. The fitted model over-predicts this vehicle's "
                "capability; run calibrate_throttle.py for a proper fit.",
                self._gain,
            )

    def to_command(
            self,
            desired_accel: float,
            steer: float,
            ego: EgoState,
            dt: float,
    ) -> ControlCommand:
        if dt <= 0.0:
            raise ValueError(f"dt must be positive, got {dt}")

        speed = max(ego.speed, 0.0)
        measured = self._filter_measured(ego.accel, dt)

        # residual inner loop, in ACCELERATION units
        # The correction adjusts the acceleration *demand*, not the pedal
        # position. Correcting the pedal directly breaks continuity at the
        # throttle/brake crossover -- just above the coast point the throttle
        # jumps to the correction value while the brake is still zero -- and
        # that discontinuity shows up directly as a jerk spike. Correcting the
        # demand keeps both pedals passing smoothly through zero.
        correction = 0.0
        error = desired_accel - measured
        if self._cfg.use_inner_loop:
            # Do not integrate an error that a saturated or held vehicle cannot
            # correct. This prevents a throttle surge when the hold ends.
            saturating = (
                    (error > 0.0 and self._last_saturated_high)
                    or (error < 0.0 and self._last_saturated_low)
            )
            # Also suspended while the standstill hold is latched: the plant
            # is deliberately being held, so the error is not the loop's to fix.
            stalled = (
                              speed < self._cfg.standstill_speed and error > 0.0
                      ) or self._holding
            if stalled:
                # Bleed stored error so it cannot fire when the hold releases.
                self._integral *= 0.85
            elif not saturating:
                self._integral += error * dt
            i_limit = (
                self._cfg.inner_limit / self._cfg.inner_ki
                if self._cfg.inner_ki > 0 else 0.0
            )
            self._integral = max(-i_limit, min(i_limit, self._integral))
            correction = self._cfg.inner_kp * error + self._cfg.inner_ki * self._integral
            correction = max(
                -self._cfg.inner_limit, min(self._cfg.inner_limit, correction)
            )
        # Learn from the PREVIOUS tick before acting on this one.
        self._adapt(self._last_request, measured, speed)
        self._last_request = desired_accel

        commanded_accel = desired_accel + correction
        # Scale the demand by the learned gain so the inverse model asks for
        # what this vehicle actually needs, not what the fit assumed.
        if commanded_accel > 0.0:
            commanded_accel *= self._gain

        # pedal selection
        # The inverse map is CONTINUOUS at the coast point: throttle_for and
        # brake_for both return exactly 0 there. A dead-band is therefore
        # unnecessary, and a non-zero one is harmful -- it pins realised
        # acceleration at the coast value inside the band and produces a jerk
        # step equal to the band width on exit. ``mode_switch_margin`` defaults
        # to 0 for this reason and is retained only as a study parameter.
        coast = self._model.accel_coast(speed)
        margin = self._cfg.mode_switch_margin
        hysteresis = self._cfg.mode_switch_hysteresis

        throttle_threshold = coast + margin + (
            hysteresis if self._mode != "throttle" else -hysteresis
        )
        brake_threshold = coast - margin - (
            hysteresis if self._mode != "brake" else -hysteresis
        )

        throttle = brake = 0.0
        if commanded_accel >= throttle_threshold:
            self._mode = "throttle"
            throttle = self._model.throttle_for(commanded_accel, speed)
        elif commanded_accel <= brake_threshold:
            self._mode = "brake"
            brake = self._model.brake_for(commanded_accel, speed)
        else:
            self._mode = "coast"
            # Open loop inside the band: bleed the integral rather than let it
            # wind up against a pedal that is not applied.
            self._integral *= 0.9

        # The pedal inverse is the final saturation boundary.  The conditional
        # integration above can only observe the previous tick's pedal, so a
        # newly reached full-throttle boundary would otherwise store another
        # tick of positive residual error and keep the pedal pinned after the
        # outer controller has reduced its demand.  Bleed that current-tick
        # windup immediately; this preserves the acceleration PID and only
        # removes unrealisable actuator demand.
        if self._cfg.use_inner_loop:
            if throttle >= 0.999 and error > 0.0:
                self._integral -= error * dt
            elif brake >= 0.999 and error < 0.0:
                self._integral -= error * dt
            self._integral = max(-i_limit, min(i_limit, self._integral))
        # standstill hold, with hysteresis
        # A stopped vehicle must hold the brake rather than creep on idle
        # torque. The latch is what makes it stable: releasing the moment the
        # demand turns positive, then re-applying the moment it turns negative,
        # produced a throttle/brake alternation every tick and 30.4 m/s^3 of
        # jerk with the platoon standing still. Moving off requires a definite
        # request, exactly as an auto-hold system behaves.
        if self._holding:
            if desired_accel >= self._cfg.standstill_release_accel:
                self._holding = False
                self._hold_brake = 0.0
            else:
                self._hold_brake = min(
                    self._cfg.standstill_brake,
                    self._hold_brake + dt / self._cfg.standstill_engage_s
                    * self._cfg.standstill_brake,
                )
                self._mode = "brake"
                throttle, brake = 0.0, max(brake, self._hold_brake)
        elif speed < self._cfg.standstill_speed and desired_accel < 0.0:
            self._holding = True
            self._hold_brake = min(
                self._cfg.standstill_brake,
                dt / self._cfg.standstill_engage_s * self._cfg.standstill_brake,
            )
            self._mode = "brake"
            throttle, brake = 0.0, max(brake, self._hold_brake)

        self._diagnostics = MapperDiagnostics(
            desired_accel=desired_accel,
            measured_accel=measured,
            accel_error=error,
            feedforward=(
                self._model.throttle_for(desired_accel, speed)
                if self._mode == "throttle"
                else self._model.brake_for(desired_accel, speed)
                if self._mode == "brake" else 0.0
            ),
            inner_correction=correction,
            coast_accel=coast,
            open_accel=self._model.accel_open(speed),
            mode=self._mode,
        )
        self._last_saturated_high = throttle >= 0.999
        self._last_saturated_low = brake >= 0.999

        # A saturated pedal is only evidence of a bad model when the model says
        # the requested acceleration is available.  Demands above ``accel_open``
        # are ordinary physical saturation, especially near the truck's top speed.
        model_can_meet = desired_accel <= self._model.accel_open(speed) - 0.05
        materially_short = measured < desired_accel - 0.20
        if throttle >= 0.95 and model_can_meet and materially_short:
            self._starved += 1
            if self._starved > 100 and not self._starve_warned:
                self._starve_warned = True
                _log.warning(
                    "full throttle has failed to meet the achievable demand %.2f m/s^2 "
                    "for %d consecutive ticks. The actuator model in "
                    "control.mapper does not match this vehicle: it predicts "
                    "more acceleration than the vehicle delivers, so the "
                    "controller can never catch up and the gap will grow "
                    "without bound.\n"
                    "This is a CALIBRATION fault, not a control fault. Run:\n"
                    "    python scripts/calibrate_throttle.py "
                    "--out calibration/<vehicle>.json\n"
                    "then set control.mapper.calibration_path to it.",
                    desired_accel, self._starved,
                )
        else:
            self._starved = 0

        # Detect a brake model that underestimates the vehicle's authority.
        # Ignore low-speed standstill holding and downstream safety overrides,
        # because their deceleration was not requested by this mapper.
        if self._override_blackout > 0:
            self._override_blackout -= 1
            self._over_braked = 0
            return ControlCommand.clamped(throttle=throttle, brake=brake, steer=steer)

        over_braking = (
                desired_accel < -_BRAKE_CHECK_MIN_DEMAND
                and speed > _BRAKE_CHECK_MIN_SPEED
                and measured < desired_accel * _BRAKE_OVERSHOOT_RATIO
        )
        if over_braking:
            self._over_braked += 1
            if self._over_braked > _BRAKE_OVERSHOOT_TICKS and not self._over_brake_warned:
                self._over_brake_warned = True
                _log.warning(
                    "braking is delivering %.2f m/s^2 against a demanded "
                    "%.2f m/s^2 (%.1fx) for %d consecutive ticks at %.1f m/s. "
                    "The actuator model in control.mapper under-predicts this "
                    "vehicle's brake authority, so a scripted deceleration is "
                    "executed harder than the scenario specifies.\n"
                    "This is a CALIBRATION fault, not a control fault. Run:\n"
                    "    python scripts/calibrate_throttle.py "
                    "--out calibration/<vehicle>.json\n"
                    "then set control.mapper.calibration_path to it.",
                    measured, desired_accel, measured / desired_accel,
                    self._over_braked, speed,
                )
        else:
            self._over_braked = 0
        return ControlCommand.clamped(throttle=throttle, brake=brake, steer=steer)

    # internals
    def _filter_measured(self, measured: float, dt: float) -> float:
        if self._filtered_accel is None:
            self._filtered_accel = measured
            return measured
        tau = 1.0 / (2.0 * math.pi * self._cfg.accel_measurement_filter_hz)
        alpha = dt / (tau + dt)
        self._filtered_accel += alpha * (measured - self._filtered_accel)
        return self._filtered_accel

    # lifecycle
    def note_external_override(self, overridden: bool) -> None:
        """Record that something downstream replaced this mapper's pedals.

        The safety governor overrides the command after the mapper has
        produced it, so the acceleration measured on the following ticks is
        the governor's and not the model's. Without this the brake-calibration
        check charges the governor's work to the actuator model.
        """
        if overridden:
            self._override_blackout = _OVERRIDE_BLACKOUT_TICKS

    def reset(self) -> None:
        self._integral = 0.0
        self._override_blackout = 0
        self._filtered_accel = None
        self._mode = "coast"
        self._last_saturated_high = False
        self._last_saturated_low = False
        self._holding = False
        self._hold_brake = 0.0
        self._starved = 0
        self._starve_warned = False
        self._over_braked = 0
        self._over_brake_warned = False
        self._gain = 1.0
        self._gain_logged = False
        self._last_request = 0.0
        self._diagnostics = MapperDiagnostics()

    @property
    def model(self) -> LongitudinalModel:
        return self._model

    @property
    def diagnostics(self) -> MapperDiagnostics:
        return self._diagnostics

    def __repr__(self) -> str:  # pragma: no cover - diagnostic
        return f"ControlMapper({self._model!r}, inner_loop={self._cfg.use_inner_loop})"
