"""CARLA world setup, synchronous stepping, and restoration."""

from __future__ import annotations

import math
from typing import Any, Callable, Optional

from platoon.config.schema import SimulationConfig
from platoon.core.exceptions import DeterminismError, WorldSetupError
from platoon.core.types import SimSnapshot
from platoon.simulation.carla_api import get_carla
from platoon.simulation.clock import SimClock
from platoon.telemetry.console import get_logger

__all__ = ["WorldManager", "MAX_SPEED_MARGIN_PERCENT", "tm_achievable_speed_kmh"]

_log = get_logger(__name__)

#: Per-vehicle Traffic Manager margin assumed when ranking candidate spawn roads.
#: This does not set the global Traffic Manager margin below.
MAX_SPEED_MARGIN_PERCENT = -60.0


def tm_achievable_speed_kmh(road_limit_kmh: float) -> float:
    """Speed allowed by the spawn-road Traffic Manager margin assumption."""
    return road_limit_kmh * (1.0 - MAX_SPEED_MARGIN_PERCENT / 100.0)


class WorldManager:
    """Owns world settings and the simulation clock for one run."""

    def __init__(
        self,
        world: Any,
        config: SimulationConfig,
        traffic_manager: Optional[Any] = None,
        traffic_manager_seed: Optional[int] = None,
        cruise_speed_kmh: float = 80.0,
    ) -> None:
        self._world = world
        self._config = config
        self._traffic_manager = traffic_manager
        self._traffic_manager_seed = traffic_manager_seed
        self._cruise_speed_kmh = float(cruise_speed_kmh)
        # Last spectator target, used to smooth camera motion.
        self._spectator_pose = None

        self._original_settings: Optional[Any] = None
        self._original_weather: Optional[Any] = None
        self._settings_applied = False
        self._setup_complete = False
        self._cleanup_pending = False
        self._used = False
        self._restore_error: Optional[str] = None
        self._clock = SimClock(
            fixed_delta_seconds=config.fixed_delta_seconds,
            strict=config.strict_timestep_check,
            tolerance=config.timestep_tolerance,
            strict_frames=config.strict_frame_check,
        )

    # setup
    def apply_settings(self) -> None:
        """Enable synchronous mode with a fixed timestep. Idempotent."""
        if self._setup_complete:
            return
        if self._used:
            raise WorldSetupError("a WorldManager cannot be reused after setup has started")
        self._used = True
        try:
            self._original_settings = self._world.get_settings()
            self._original_weather = self._world.get_weather()
            settings = self._world.get_settings()
        except Exception as exc:
            raise WorldSetupError(f"could not read the current world state: {exc}") from exc

        cfg = self._config
        settings.synchronous_mode = True
        settings.fixed_delta_seconds = cfg.fixed_delta_seconds
        settings.no_rendering_mode = cfg.no_rendering_mode

        # Substepping and deterministic ragdolls are set defensively: the
        # attributes were added in different CARLA releases, and a hard set on
        # an older build raises AttributeError mid-setup.
        for attr, value in (
            ("substepping", cfg.substepping),
            ("max_substep_delta_time", cfg.max_substep_delta_time),
            ("max_substeps", cfg.max_substeps),
            ("deterministic_ragdolls", cfg.deterministic_ragdolls),
        ):
            if hasattr(settings, attr):
                setattr(settings, attr, value)
            else:  # pragma: no cover - version dependent
                _log.debug("world settings lack %r on this CARLA build", attr)

        # Mark restoration as necessary before the RPC. A timed-out apply may
        # still have changed the server.
        self._settings_applied = True
        self._cleanup_pending = True
        try:
            try:
                self._world.apply_settings(settings)
            except Exception as exc:
                raise WorldSetupError(f"could not apply world settings: {exc}") from exc

            _log.info(
                "synchronous mode enabled: dt=%.4f s (%.1f Hz), substepping=%s "
                "(%d x %.4f s), rendering=%s",
                cfg.fixed_delta_seconds, cfg.rate_hz, cfg.substepping,
                cfg.max_substeps, cfg.max_substep_delta_time,
                "off" if cfg.no_rendering_mode else "on",
            )

            self._configure_traffic_manager()
            self.set_weather(cfg.weather_preset)
            self._setup_complete = True
        except BaseException:
            # __exit__ is not called when __enter__ fails, so setup must undo
            # its own partial changes.
            self.restore_settings()
            raise

    @property
    def traffic_manager(self) -> Optional[Any]:
        """The Traffic Manager configured for synchronous operation."""
        return self._traffic_manager

    #: Slowest road limit used when calculating the global Traffic Manager
    #: margin. The project leader uses its own controller, not this margin.
    _ASSUMED_MIN_ROAD_LIMIT_KMH = 50.0

    #: Separate from the -60% spawn-road assumption above. The global setting
    #: is capped more conservatively because it affects every TM-controlled actor.
    _MAX_GLOBAL_MARGIN_PERCENT = -25.0

    def _global_speed_margin_percent(self) -> float:
        """Percentage below the road limit; negative permits exceeding it."""
        target = self._cruise_speed_kmh
        margin = 100.0 * (1.0 - target / self._ASSUMED_MIN_ROAD_LIMIT_KMH)
        # Bounded so a very low assumed limit cannot authorise a large multiple
        # of the road speed.
        return max(self._MAX_GLOBAL_MARGIN_PERCENT, min(0.0, margin))

    def _configure_traffic_manager(self) -> None:
        """Configure the Traffic Manager for a highway platoon."""
        manager = self._traffic_manager
        if manager is not None:
            try:
                # CARLA exposes no getter for the previous global margin. The
                # same bounded value is applied at the start of every run.
                manager.global_percentage_speed_difference(
                    self._global_speed_margin_percent()
                )
            except Exception as exc:  # pragma: no cover - build specific
                _log.debug("could not set the global speed margin: %s", exc)

        self._configure_traffic_manager_seed()

    def _configure_traffic_manager_seed(self) -> None:
        """Put the TrafficManager into synchronous, seeded mode.

        The seed keeps Traffic Manager behavior repeatable when it is used.
        """
        if self._traffic_manager is None:
            return
        try:
            self._traffic_manager.set_synchronous_mode(True)
            if self._traffic_manager_seed is not None:
                self._traffic_manager.set_random_device_seed(self._traffic_manager_seed)
                _log.info(
                    "traffic manager: synchronous, seed=%d", self._traffic_manager_seed
                )
            else:
                _log.warning(
                    "traffic manager has no random seed; ambient traffic will "
                    "not be reproducible between runs"
                )
        except Exception as exc:  # pragma: no cover - version dependent
            _log.warning("could not configure the traffic manager: %s", exc)

    def set_weather(self, preset: str) -> None:
        """Apply a named ``carla.WeatherParameters`` preset."""
        carla = get_carla()
        weather = getattr(carla.WeatherParameters, preset, None)
        if weather is None:
            available = [
                a for a in dir(carla.WeatherParameters)
                if not a.startswith("_") and a[0].isupper()
            ]
            raise WorldSetupError(
                f"unknown weather preset {preset!r}. Available: {sorted(available)}"
            )
        try:
            self._world.set_weather(weather)
        except Exception as exc:
            raise WorldSetupError(f"could not set weather: {exc}") from exc
        _log.info("weather preset applied: %s", preset)

    # ticking
    def tick_raw(self) -> int:
        """Advance one teardown frame without updating the simulation clock."""
        return int(self._world.tick())

    def tick(self) -> SimSnapshot:
        """Advance the world one fixed step and validate determinism."""
        if not self._setup_complete:
            raise WorldSetupError("apply_settings() must be called before tick()")
        try:
            frame = self._world.tick()
        except Exception as exc:
            raise WorldSetupError(
                f"world.tick() failed: {exc}. If the client timed out, raise "
                f"carla.timeout_s; the server may also have stopped."
            ) from exc

        try:
            snapshot = self._world.get_snapshot()
            snapshot_frame = int(snapshot.frame)
            timestamp = snapshot.timestamp
            server_delta = getattr(timestamp, "delta_seconds", None)
        except Exception as exc:
            raise WorldSetupError(f"could not read the world snapshot: {exc}") from exc

        if snapshot_frame != int(frame):
            raise DeterminismError(
                f"world.tick() returned frame {frame}, but the snapshot is frame "
                f"{snapshot_frame}. Another client may be ticking the server."
            )

        return self._clock.advance(
            frame=snapshot_frame,
            elapsed_seconds=float(timestamp.elapsed_seconds),
            # CARLA may report the old delta on the first post-settings frame.
            server_delta=(
                float(server_delta)
                if server_delta is not None and self._clock.tick > 0
                else None
            ),
            platform_time=float(getattr(timestamp, "platform_timestamp", 0.0)),
        )

    def warmup(
        self,
        ticks: Optional[int] = None,
        check_interrupted: Optional[Callable[[], None]] = None,
    ) -> int:
        """Tick without logging so physics and sensors settle.

        Vehicles spawn slightly above the road and drop onto their suspension;
        logging that transient would put a spurious vertical acceleration
        spike at t=0 of every single run.
        """
        count = self._config.warmup_ticks if ticks is None else ticks
        if count < 0:
            raise ValueError("warm-up ticks must be non-negative")
        for _ in range(count):
            if check_interrupted is not None:
                check_interrupted()
            self.tick()
            if check_interrupted is not None:
                check_interrupted()
        if count:
            _log.info("warm-up complete: %d ticks (%.2f s)", count, count * self._clock.dt)
        return count

    # spectator
    def follow_with_spectator(
        self, actor: Any, height: float = 20.0, back: float = 55.0,
        pitch: float = -18.0, tail: Any = None,
    ) -> None:
        """Follow the platoon with the spectator camera."""
        carla = get_carla()
        try:
            transform = actor.get_transform()
            forward = transform.get_forward_vector()
            forward_x, forward_y = forward.x, forward.y
            camera_yaw = transform.rotation.yaw
            anchor = transform.location
            if tail is not None:
                tail_location = tail.get_transform().location
                anchor = carla.Location(
                    x=(anchor.x + tail_location.x) / 2.0,
                    y=(anchor.y + tail_location.y) / 2.0,
                    z=(anchor.z + tail_location.z) / 2.0,
                )
                dx = transform.location.x - tail_location.x
                dy = transform.location.y - tail_location.y
                length = math.hypot(dx, dy)
                if length > 1.0:
                    forward_x, forward_y = dx / length, dy / length
                    camera_yaw = math.degrees(math.atan2(dy, dx))
            target = (
                anchor.x - back * forward_x,
                anchor.y - back * forward_y,
                anchor.z + height,
            )
            # Smooth camera motion between ticks.
            if self._spectator_pose is None:
                self._spectator_pose = target
            else:
                a = 0.08
                self._spectator_pose = tuple(
                    previous + a * (new - previous)
                    for previous, new in zip(self._spectator_pose, target)
                )
            location = carla.Location(
                x=self._spectator_pose[0],
                y=self._spectator_pose[1],
                z=self._spectator_pose[2],
            )
            rotation = carla.Rotation(pitch=pitch, yaw=camera_yaw, roll=0.0)
            self._world.get_spectator().set_transform(carla.Transform(location, rotation))
        except Exception as exc:  # pragma: no cover - cosmetic only
            _log.debug("could not move the spectator: %s", exc)

    # teardown
    def restore_settings(self) -> bool:
        """Restore weather, world settings, and Traffic Manager sync mode."""
        if not self._cleanup_pending:
            return True
        self._setup_complete = False
        self._restore_error = None
        errors = []

        if self._traffic_manager is not None:
            try:
                # CARLA has no mode getter, so reset TM to asynchronous mode.
                self._traffic_manager.set_synchronous_mode(False)
            except Exception as exc:  # pragma: no cover - build specific
                errors.append(f"Traffic Manager: {type(exc).__name__}: {exc}")

        if self._original_weather is not None:
            try:
                self._world.set_weather(self._original_weather)
            except Exception as exc:
                errors.append(f"weather: {type(exc).__name__}: {exc}")

        try:
            if self._original_settings is not None:
                self._world.apply_settings(self._original_settings)
            else:  # pragma: no cover - defensive
                settings = self._world.get_settings()
                settings.synchronous_mode = False
                settings.fixed_delta_seconds = None
                self._world.apply_settings(settings)
        except Exception as exc:
            errors.append(f"world settings: {type(exc).__name__}: {exc}")
        else:
            self._settings_applied = False
            mode = getattr(self._original_settings, "synchronous_mode", False)
            _log.info(
                "world settings restored (synchronous mode %s)",
                "enabled" if mode else "disabled",
            )

        if errors:
            self._restore_error = "; ".join(errors)
            _log.error(
                "cleanup did not fully restore the CARLA world (%s). Restart "
                "the server if later clients hang.", self._restore_error,
            )
            return False

        self._cleanup_pending = False
        return True

    def __enter__(self) -> "WorldManager":
        self.apply_settings()
        return self

    def __exit__(self, exc_type: object, _exc: object, _tb: object) -> None:
        restored = self.restore_settings()
        if not restored and exc_type is None:
            raise WorldSetupError(
                f"could not restore the CARLA world: {self._restore_error}"
            )

    # accessors
    @property
    def world(self) -> Any:
        return self._world

    @property
    def clock(self) -> SimClock:
        return self._clock

    @property
    def settings_applied(self) -> bool:
        return self._settings_applied

    @property
    def restore_error(self) -> Optional[str]:
        return self._restore_error
