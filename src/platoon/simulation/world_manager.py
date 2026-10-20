"""World settings, synchronous mode, weather, and guaranteed restoration.

This class exists to make one failure impossible. When a client enables
synchronous mode and then dies without restoring it, the CARLA server is left
waiting forever for a ``tick()`` that will never come. Every subsequent
connection -- including the CARLA-provided example scripts -- appears to hang
for no reason, and the usual "fix" is restarting the simulator.

The settings are therefore captured on entry and restored in a ``finally``
path that runs on normal exit, on exception, and on ``KeyboardInterrupt``. The
TrafficManager's synchronous flag is restored with them, since it has the same
failure mode and is easy to forget.
"""

from __future__ import annotations

import math

from typing import Any, Optional

from platoon.config.schema import SimulationConfig
from platoon.core.exceptions import WorldSetupError
from platoon.core.types import SimSnapshot
from platoon.simulation.carla_api import get_carla
from platoon.simulation.clock import SimClock
from platoon.telemetry.console import get_logger

__all__ = ["WorldManager", "MAX_SPEED_MARGIN_PERCENT", "tm_achievable_speed_kmh"]

_log = get_logger(__name__)

#: Most the Traffic Manager's speed margin may be pushed below zero, percent.
#:
#: The margin is expressed relative to the road limit, and a NEGATIVE value
#: authorises exceeding it. This bound stops a very low limit from authorising
#: a reckless multiple of the road speed -- but it also means a commanded
#: cruise speed more than this far above the limit is simply unreachable.
#:
#: Lives here, with the rest of the Traffic Manager's configuration, because
#: two unrelated places depend on it and must not drift apart: the leader
#: agent, which sets the margin and warns when this clamp binds, and the
#: vehicle factory, which prefers a spawn point on a road fast enough that it
#: never does.
MAX_SPEED_MARGIN_PERCENT = -60.0


def tm_achievable_speed_kmh(road_limit_kmh: float) -> float:
    """Fastest the Traffic Manager can drive on a road posted at this limit."""
    return road_limit_kmh * (1.0 - MAX_SPEED_MARGIN_PERCENT / 100.0)


class WorldManager:
    """Applies and restores world settings; owns the tick loop."""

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
        #: Smoothed spectator pose, so the camera chases rather than teleports.
        self._spectator_pose = None

        self._original_settings: Optional[Any] = None
        self._settings_applied = False
        self._clock = SimClock(
            fixed_delta_seconds=config.fixed_delta_seconds,
            strict=config.strict_timestep_check,
            tolerance=config.timestep_tolerance,
            strict_frames=config.strict_frame_check,
        )

    # -- setup -------------------------------------------------------------- #
    def apply_settings(self) -> None:
        """Enable synchronous mode with a fixed timestep. Idempotent."""
        if self._settings_applied:
            return
        try:
            self._original_settings = self._world.get_settings()
            settings = self._world.get_settings()
        except Exception as exc:
            raise WorldSetupError(f"could not read world settings: {exc}") from exc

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

        try:
            self._world.apply_settings(settings)
        except Exception as exc:
            raise WorldSetupError(f"could not apply world settings: {exc}") from exc

        self._settings_applied = True
        _log.info(
            "synchronous mode enabled: dt=%.4f s (%.1f Hz), substepping=%s "
            "(%d x %.4f s), rendering=%s",
            cfg.fixed_delta_seconds, cfg.rate_hz, cfg.substepping,
            cfg.max_substeps, cfg.max_substep_delta_time,
            "off" if cfg.no_rendering_mode else "on",
        )

        self._configure_traffic_manager()
        self.set_weather(cfg.weather_preset)

    @property
    def traffic_manager(self) -> Optional[Any]:
        """The Traffic Manager, used to impose the leader's desired speed."""
        return self._traffic_manager

    #: Slowest road limit the platoon is expected to encounter, km/h. The
    #: global margin is sized so the configured cruise speed is reachable here;
    #: on faster sections the per-vehicle desired speed remains the binding
    #: constraint.
    _ASSUMED_MIN_ROAD_LIMIT_KMH = 50.0

    #: Hard bound on the global margin. The margin is a percentage of whatever
    #: the road limit happens to be, so a value sized for a slow section
    #: authorises a dangerous speed on a fast one: -60%, chosen so an 80 km/h
    #: target is reachable on a 50 km/h road, permits 144 km/h on a 90 km/h
    #: road. Measured on Town04, the leader held the commanded speed correctly
    #: and then left the road on a bend. The per-vehicle absolute speed is the
    #: real control; this only prevents the default from binding.
    _MAX_GLOBAL_MARGIN_PERCENT = -25.0

    def _global_speed_margin_percent(self) -> float:
        """Percentage below the road limit; negative permits exceeding it."""
        target = self._cruise_speed_kmh
        margin = 100.0 * (1.0 - target / self._ASSUMED_MIN_ROAD_LIMIT_KMH)
        # Bounded so a very low assumed limit cannot authorise a large multiple
        # of the road speed.
        return max(self._MAX_GLOBAL_MARGIN_PERCENT, min(0.0, margin))

    def _configure_traffic_manager(self) -> None:
        """Configure the Traffic Manager for a highway platoon.

        Its defaults are tuned for urban traffic: vehicles are held BELOW the
        road speed limit by a percentage, and they slow for junctions and for
        each other. Measured live, the leader averaged 15.9 m/s against a
        commanded 22.2 and dipped to 4.0 -- turning a "constant speed" scenario
        into a large unscripted disturbance that the followers then chased,
        which is what destroyed the platoon before the KPI window even opened.

        The global setting is applied here, before any vehicle is spawned, so
        no vehicle can spend its first seconds under the default.
        """
        manager = self._traffic_manager
        if manager is not None:
            for description, call in (
                # Negative = ABOVE the road limit.
                #
                # ONLY enough to stop the Traffic Manager's default (which
                # holds vehicles ~30% BELOW the limit) from capping the
                # platoon's 80 km/h target. The absolute speed is set
                # per-vehicle by set_desired_speed; this is a ceiling, not a
                # target.
                #
                # An earlier version used -50%, which on a 90 km/h section
                # authorises 135 km/h. Combined with lights, signs and other
                # vehicles all being ignored, the leader drove off the road
                # within seconds. A 10% margin covers the default without
                # licensing reckless speed.
                # Derived from the configured target, not guessed.
                #
                # A fixed margin cannot work: it is applied to whatever the
                # road limit happens to be. Measured on Town04, a -10% margin
                # on a 60 km/h section capped the leader at exactly 66.0 km/h
                # against an 80 km/h target, and no per-vehicle setting could
                # lift it. The margin must be large enough that the target is
                # reachable on the slowest section the platoon will use.
                ("allow the configured cruise speed above the road limit",
                 lambda: manager.global_percentage_speed_difference(
                     self._global_speed_margin_percent())),
            ):
                try:
                    call()
                except Exception as exc:      # pragma: no cover - build specific
                    _log.debug("could not %s: %s", description, exc)

        self._configure_traffic_manager_seed()

    def _configure_traffic_manager_seed(self) -> None:
        """Put the TrafficManager into synchronous, seeded mode.

        Determinism in CARLA requires all three of: synchronous mode, a fixed
        timestep, and a TrafficManager random seed. Omitting the seed makes
        ambient traffic diverge between otherwise identical runs, which would
        silently break the cut-in and traffic-impact experiments.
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

    # -- ticking ------------------------------------------------------------ #
    def tick_raw(self) -> int:
        """Advance the server one frame WITHOUT the determinism check.

        For teardown only. Actor destruction consumes a server frame, so a
        checked tick across it reports a false frame discontinuity. Every other
        caller must use :meth:`tick`, which is what makes the determinism
        guarantee meaningful.
        """
        return int(self._world.tick())

    def tick(self) -> SimSnapshot:
        """Advance the world one fixed step and validate determinism."""
        if not self._settings_applied:
            raise WorldSetupError("apply_settings() must be called before tick()")
        try:
            frame = self._world.tick()
        except Exception as exc:
            raise WorldSetupError(
                f"world.tick() failed: {exc}. If the client timed out, raise "
                f"carla.timeout_s; the server may also have stopped."
            ) from exc

        snapshot = self._world.get_snapshot()
        timestamp = snapshot.timestamp
        server_delta = getattr(timestamp, "delta_seconds", None)

        return self._clock.advance(
            frame=int(frame),
            elapsed_seconds=float(timestamp.elapsed_seconds),
            # The first tick's delta reflects the pre-settings state, so it is
            # exempt from the determinism check rather than being a false alarm.
            server_delta=float(server_delta) if (server_delta and self._clock.tick > 0) else None,
            platform_time=float(getattr(timestamp, "platform_timestamp", 0.0)),
        )

    def warmup(self, ticks: Optional[int] = None) -> int:
        """Tick without logging so physics and sensors settle.

        Vehicles spawn slightly above the road and drop onto their suspension;
        logging that transient would put a spurious vertical acceleration
        spike at t=0 of every single run.
        """
        count = self._config.warmup_ticks if ticks is None else ticks
        for _ in range(count):
            self.tick()
        if count:
            _log.info("warm-up complete: %d ticks (%.2f s)", count, count * self._clock.dt)
        return count

    # -- spectator ---------------------------------------------------------- #
    def follow_with_spectator(
        self, actor: Any, height: float = 18.0, back: float = 42.0,
        pitch: float = -14.0, tail: Any = None,
    ) -> None:
        """Place the spectator camera behind the platoon, for observation.

        Framing the whole platoon rather than a single actor matters: with the
        camera pinned to the leader, followers holding station 40 m behind sit
        outside the frame, and a correctly working platoon is indistinguishable
        from one whose followers never spawned. That is exactly how a healthy
        run was misread as a failure.

        This is the ONLY spectator implementation. A second one was briefly
        added to PlatoonPipeline; two controllers writing the same viewport on
        different tick intervals produced camera jitter and a view that jumped
        between vehicles. The camera is a simulation concern, and it belongs
        here.
        """
        carla = get_carla()
        try:
            transform = actor.get_transform()
            forward = transform.get_forward_vector()
            # Anchor on the midpoint of the platoon when the tail is known, and
            # pull back far enough to keep the whole group in shot.
            # Fixed framing. Scaling the offset with the platoon's length made
            # the camera lurch whenever spacing changed, which is the very
            # thing one wants to watch steadily.
            anchor = transform.location
            target = (
                anchor.x - back * forward.x,
                anchor.y - back * forward.y,
                anchor.z + height,
            )
            # Exponential smoothing, updated every tick.
            #
            # The camera previously teleported to a new pose every few ticks,
            # which at 22 m/s is a jump of tens of metres -- the trucks appeared
            # to blink in and out of frame. Smoothing turns that into a chase
            # camera. It is cosmetic and touches nothing the simulation reads.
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
            rotation = carla.Rotation(pitch=pitch, yaw=transform.rotation.yaw, roll=0.0)
            self._world.get_spectator().set_transform(carla.Transform(location, rotation))
        except Exception as exc:  # pragma: no cover - cosmetic only
            _log.debug("could not move the spectator: %s", exc)

    # -- teardown ----------------------------------------------------------- #
    def restore_settings(self) -> None:
        """Restore the world to its pre-run settings. Idempotent, never raises.

        Failing to do this leaves the server hanging on the next client, so it
        is treated as mandatory cleanup rather than best-effort tidying.
        """
        if not self._settings_applied:
            return
        try:
            if self._traffic_manager is not None:
                try:
                    self._traffic_manager.set_synchronous_mode(False)
                except Exception as exc:  # pragma: no cover
                    _log.debug("could not reset the traffic manager: %s", exc)

            if self._original_settings is not None:
                self._world.apply_settings(self._original_settings)
            else:  # pragma: no cover - defensive
                settings = self._world.get_settings()
                settings.synchronous_mode = False
                settings.fixed_delta_seconds = None
                self._world.apply_settings(settings)
            _log.info("world settings restored (synchronous mode disabled)")
        except Exception as exc:
            _log.error(
                "could not restore world settings (%s). The server may be left "
                "in synchronous mode; restart it if later clients hang.", exc,
            )
        finally:
            self._settings_applied = False

    def __enter__(self) -> "WorldManager":
        self.apply_settings()
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.restore_settings()

    # -- accessors ---------------------------------------------------------- #
    @property
    def world(self) -> Any:
        return self._world

    @property
    def clock(self) -> SimClock:
        return self._clock

    @property
    def settings_applied(self) -> bool:
        return self._settings_applied
