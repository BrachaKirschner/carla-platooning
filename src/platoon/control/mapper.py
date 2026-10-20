"""Inversion of desired acceleration into CARLA pedal commands.

This is the component most commonly skipped, and the reason gap control in
CARLA projects usually oscillates. CARLA's throttle input is not proportional
to acceleration: the relation is nonlinear, speed dependent (an engine is
power limited, so available acceleration falls roughly as 1/v), and offset by
drag and rolling resistance that grow with speed. A linear map
``throttle = k * a_desired`` is therefore too weak at high speed and too strong
at low speed, and no amount of outer-loop tuning fixes it -- the plant gain the
outer loop sees changes by a factor of three across the speed range.

The solution here has two parts.

**A physically-motivated feedforward inverse.**

    tractive(v) = min(a_max_0, specific_power / max(v, eps))   drivetrain limit
    a_coast(v)  = -(roll_c0 + drag_c2 * v^2)                   resistance
    a(u, v)     = a_coast(v) + u * tractive(v)                 throttle
    a(b, v)     = a_coast(v) - b * brake_authority             brake

Resistance is subtracted rather than folded into the full-throttle term, so
the model has a genuine top speed -- the point where ``tractive(v)`` and the
resistance cancel. Folding it in makes full throttle accelerate the vehicle
without limit, which is both unphysical and unidentifiable from a sweep.

Five coefficients, all with physical meaning, all analytically invertible, and
all fittable from a throttle sweep by ``scripts/calibrate_throttle.py``.

**A residual PI inner loop on acceleration error.** The model is never exact:
grade, load, tyre state and CARLA's own gearbox all move the operating point.
The inner loop absorbs the residual so the outer gap loop sees a plant that
actually delivers the acceleration it asks for.

Two smaller details that matter as much:

* **Dead-band and hysteresis around the coast point.** Demanding exactly the
  coasting deceleration otherwise makes the mapper alternate between a tiny
  throttle and a tiny brake every tick.
* **Filtering the measured acceleration.** CARLA's reported acceleration is
  differentiated from physics and is noisy; feeding it raw to the inner loop
  turns that noise into pedal chatter.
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

#: Achieved/demanded deceleration ratio above which the brake model is judged
#: to under-predict the vehicle's authority. Wide: the inner loop legitimately
#: overshoots a little, and tyre grip varies with load and surface. Measured
#: healthy tracking sits at 1.00-1.05; the fault this catches ran at 3.0-3.4.
_BRAKE_OVERSHOOT_RATIO = 2.0

#: Consecutive ticks of over-braking before it is reported. 0.4 s at 20 Hz --
#: short, because the event it exists to catch lasted 0.6 s and still stopped
#: a 4600 kg leader dead in the middle of an emergency-braking scenario.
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

    # -- forward ------------------------------------------------------------ #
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
            return coast - brake * self.brake_authority
        return coast + throttle * self.tractive_max(speed)

    # -- inverse ------------------------------------------------------------ #
    def throttle_for(self, desired_accel: float, speed: float) -> float:
        """Throttle achieving ``desired_accel``, clamped to [0, 1]."""
        tractive = self.tractive_max(speed)
        if tractive <= 1e-6:  # pragma: no cover - degenerate calibration
            return 0.0
        return max(0.0, min(1.0, (desired_accel - self.accel_coast(speed)) / tractive))

    def brake_for(self, desired_accel: float, speed: float) -> float:
        """Brake achieving ``desired_accel``, clamped to [0, 1]."""
        coast = self.accel_coast(speed)
        return max(0.0, min(1.0, (coast - desired_accel) / self.brake_authority))

    # -- persistence -------------------------------------------------------- #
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
            f"c2={self.drag_c2:.5f}, brake={self.brake_authority:.1f})"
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
    mode: str = "coast"          # {"throttle", "brake", "coast"}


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

    # -- interface ---------------------------------------------------------- #
    def _adapt(self, requested: float, measured: float, speed: float) -> None:
        """Learn the ratio between requested and delivered acceleration.

        One scalar, updated slowly. It captures the dominant calibration error
        -- the vehicle being heavier or less powerful than the fit assumed --
        without pretending to re-fit the whole model online.

        Only meaningful while actually accelerating and not saturated in a way
        that would bias the estimate, so both cases are excluded.
        """
        cfg = self._cfg
        if not cfg.adaptive_gain:
            return
        if requested < 0.15 or speed < 1.0:
            return
        if measured < -0.5:                    # braking or an impact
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

        # --- residual inner loop, in ACCELERATION units --------------------
        # The correction adjusts the acceleration *demand*, not the pedal
        # position. Correcting the pedal directly breaks continuity at the
        # throttle/brake crossover -- just above the coast point the throttle
        # jumps to the correction value while the brake is still zero -- and
        # that discontinuity shows up directly as a jerk spike. Correcting the
        # demand keeps both pedals passing smoothly through zero.
        correction = 0.0
        error = desired_accel - measured
        if self._cfg.use_inner_loop:
            # Conditional integration. The clamp on ``correction`` bounds the
            # output but does nothing to stop the integral accumulating, and
            # this loop had no anti-windup at all -- unlike the Phase 1 PID,
            # which has had it since it was written.
            #
            # The failure this causes is severe and was measured: a follower
            # held at standstill behind a stopped predecessor has a persistent
            # positive acceleration error it physically cannot resolve, so the
            # correction ramps to the 1.5 m/s^2 clamp. When the brake finally
            # releases, the mapper commands throttle 0.95 for a 0.43 m/s^2
            # demand and the vehicle launches at 2.45 m/s^2 -- 5.6x the demand,
            # and 27.3 m/s^3 of jerk.
            #
            # Integration is therefore suspended whenever the pedal is already
            # saturated in the direction the error is pushing, and whenever the
            # vehicle is stationary and being asked to accelerate: in both
            # cases the error is not something more integral can fix.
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
                # Bleed, do not merely freeze. Suspending integration protects
                # against further windup but preserves whatever was already
                # stored, and that stale value fires the instant the plant can
                # respond: measured, a follower released its standstill hold
                # with a 0.32 m/s^2 demand and launched at 2.31 m/s^2 because
                # the integral from its approach was still loaded.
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

        # --- pedal selection ------------------------------------------------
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

        # --- standstill hold, with hysteresis -------------------------------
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

        # Detect an actuator model that cannot meet the demand.
        #
        # `throttle_for` inverts a FITTED model. If the real vehicle is heavier
        # or less powerful than the fit, the inverse returns 1.0 and the demand
        # is silently never met: the controller keeps asking, the throttle stays
        # pinned, and the gap grows. Measured live on CARLA 0.9.16 with the
        # shipped offline calibration, followers sat at full throttle for 58%
        # and 62% of ticks and fell 190 m behind -- which looks exactly like a
        # control failure and is not one.
        if self._last_saturated_high and desired_accel > 0.05:
            self._starved += 1
            if self._starved > 100 and not self._starve_warned:
                self._starve_warned = True
                _log.warning(
                    "full throttle has failed to meet the demanded %.2f m/s^2 "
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

        # The same fault on the BRAKE, in the opposite direction.
        #
        # The check above catches a model that promises more than the vehicle
        # delivers. Nothing caught the mirror image -- a model that
        # under-predicts brake authority, so the pedal it computes stops the
        # vehicle far harder than asked. Measured on Town04/0.9.16 during
        # phase5_emergency_brake: the leader tracked its commanded -4.0 m/s^2
        # faithfully from 22 m/s down to 11 m/s (achieved/demanded 1.00-1.05),
        # then below ~7 m/s the SAME model produced -12 to -13.6 m/s^2 from a
        # SMALLER pedal (0.39), and the leader stopped dead 0.65 s early
        # instead of levelling off at the 2.2 m/s its profile specified.
        #
        # That matters because the leader's deceleration is the scenario's
        # input. Distorting it by 3x in the final second of an emergency stop
        # changes what the followers were asked to survive, and nothing said
        # so. Deliberately NOT a claim about whether the followers should have
        # coped -- only that the input was not the one specified.
        #
        # Gated above `_BRAKE_CHECK_MIN_SPEED` because the standstill latch
        # deliberately over-brakes near zero (see standstill_brake), and that
        # is by design rather than mis-calibration.
        # Only when the vehicle was actually driven by THIS mapper's pedals.
        # The safety governor replaces them downstream (see FollowerAgent step
        # 5), so on those ticks the measured deceleration is the governor's
        # doing and the model is innocent. Blaming it fired this warning on two
        # offline scenarios whose only fault was that the governor worked:
        # -7.41 m/s^2 measured against a -1.91 m/s^2 demand the vehicle was
        # never given.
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

    # -- internals ---------------------------------------------------------- #
    def _filter_measured(self, measured: float, dt: float) -> float:
        if self._filtered_accel is None:
            self._filtered_accel = measured
            return measured
        tau = 1.0 / (2.0 * math.pi * self._cfg.accel_measurement_filter_hz)
        alpha = dt / (tau + dt)
        self._filtered_accel += alpha * (measured - self._filtered_accel)
        return self._filtered_accel

    # -- lifecycle ---------------------------------------------------------- #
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
        self._diagnostics = MapperDiagnostics()

    @property
    def model(self) -> LongitudinalModel:
        return self._model

    @property
    def diagnostics(self) -> MapperDiagnostics:
        return self._diagnostics

    def __repr__(self) -> str:  # pragma: no cover - diagnostic
        return f"ControlMapper({self._model!r}, inner_loop={self._cfg.use_inner_loop})"
