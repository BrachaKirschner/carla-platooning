"""Top-level simulation lifecycle and tick loop."""

from __future__ import annotations

import signal
from types import FrameType
from typing import Any, List, Optional

from platoon.config.manager import ConfigManager
from platoon.config.schema import RootConfig
from platoon.control.mapper import ControlMapper
from platoon.core.enums import TerminationReason
from platoon.core.exceptions import SimulationError
from platoon.core.types import SimSnapshot
from platoon.simulation.carla_client import CarlaConnection
from platoon.simulation.vehicle_factory import VehicleFactory
from platoon.simulation.world_manager import WorldManager
from platoon.telemetry.console import (
    close_log_file,
    get_logger,
    set_sim_time,
    setup_logging,
)
from platoon.telemetry.run_context import RunContext
from platoon.telemetry.telemetry import DataLogger, EventLogger
from platoon.utils.seeding import SeedManager
from platoon.utils.timing import TickProfiler
from platoon.vehicles.registry import ActorRegistry
from platoon.vehicles.vehicle import Vehicle

__all__ = ["SimulationManager"]

_log = get_logger(__name__)


class SimulationManager:
    """Owns connection, world, vehicles, telemetry and the tick loop."""

    def __init__(
            self,
            config_manager: ConfigManager,
            repetition: int = 0,
    ) -> None:
        self._config_manager = config_manager
        self._config: RootConfig = config_manager.config
        self._repetition = repetition

        self._seeds = SeedManager(self._config.seed.master_seed, repetition)
        self._profiler = TickProfiler(enabled=self._config.logging.profile_ticks)

        self._run: Optional[RunContext] = None
        self._connection: Optional[CarlaConnection] = None
        self._world_manager: Optional[WorldManager] = None
        self._registry: Optional[ActorRegistry] = None
        self._factory: Optional[VehicleFactory] = None
        self._data_logger: Optional[DataLogger] = None
        self._event_logger: Optional[EventLogger] = None

        self._vehicles: List[Vehicle] = []
        self._setup_complete = False
        self._torn_down = False
        self._tearing_down = False
        self._interrupted = False
        self._termination = TerminationReason.COMPLETED
        self._error: Optional[str] = None
        self._cleanup_errors: list[str] = []
        self._previous_sigint: Any = None
        self._run_start_tick = 0

    # setup
    def setup(self) -> "SimulationManager":
        """Set up one run and clean partial state if setup fails."""
        if self._torn_down:
            raise SimulationError("a SimulationManager cannot be reused after teardown")
        try:
            return self._setup()
        except BaseException as exc:
            if isinstance(exc, KeyboardInterrupt):
                self._termination = TerminationReason.USER_INTERRUPT
            else:
                self._termination = TerminationReason.ERROR
                self._error = f"{type(exc).__name__}: {exc}"
            self.teardown()
            raise

    def _setup(self) -> "SimulationManager":
        """Internal setup implementation. Safe to call once."""
        if self._setup_complete:
            return self

        self._create_run_context()
        self._install_signal_handler()
        self._check_setup_interrupted()

        cfg = self._config
        _log.info(
            "run %s | experiment=%s | config=%s | seed=%d (rep %d)",
            self._run.run_id, cfg.experiment.name, self._config_manager.hash,
            self._seeds.master_seed, self._repetition,
        )

        self._connection = CarlaConnection(cfg.carla)
        self._connection.connect()
        self._check_setup_interrupted()
        world = self._connection.load_world()
        traffic_manager = self._connection.get_traffic_manager()
        self._check_setup_interrupted()

        self._world_manager = WorldManager(
            world=world,
            config=cfg.simulation,
            traffic_manager=traffic_manager,
            cruise_speed_kmh=cfg.platoon.target_cruise_kmh,
            traffic_manager_seed=self._seeds.traffic_manager_seed(
                cfg.seed.traffic_manager_seed
            ),
        )
        self._world_manager.apply_settings()

        # One tick before spawning: the settings change takes effect on the
        # next frame, and spawning into the pre-settings frame produces actors
        # whose first physics step uses the old timestep.
        self._setup_tick()

        self._registry = ActorRegistry(self._connection.client)
        # How far the leader will travel: the whole point of the forward-lane
        # requirement is that this is much larger than the platoon's own length.
        # 1.3x margin covers the settling transient and any speed overshoot.
        duration_s = cfg.simulation.max_ticks * cfg.simulation.fixed_delta_seconds
        cruise_ms = cfg.platoon.target_cruise_kmh / 3.6
        forward_required = 1.3 * duration_s * cruise_ms

        self._factory = VehicleFactory(
            world, self._registry, cfg.platoon,
            forward_required_m=forward_required,
        )
        # The factory advances the world itself before measuring geometry:
        # CARLA only publishes actor transforms on tick, so spawn verification
        # is meaningless without one. Passing the clock-aware tick keeps the
        # SimClock's determinism checks covering those steps too.
        self._vehicles = self._factory.spawn_platoon(
            settle=self._setup_tick
        )
        spawn_report = self._factory.spawn_geometry_report(self._vehicles)
        self._check_setup_interrupted()

        if cfg.platoon.initial_speed_kmh > 0:
            self._apply_initial_speed()
            self._condition_drivetrains()
        else:
            self._world_manager.warmup(
                check_interrupted=self._check_setup_interrupted
            )
        self._record_setup_metadata(spawn_report)

        self._setup_complete = True
        assert self._world_manager is not None
        self._run_start_tick = self._world_manager.clock.tick
        _log.info(
            "setup complete: %d vehicles, %d actors registered",
            len(self._vehicles), self._registry.count,
        )
        return self

    def _create_run_context(self) -> None:
        cfg = self._config
        self._run = RunContext.create(
            output_root=cfg.logging.output_root,
            experiment_name=cfg.experiment.name,
            config_hash=self._config_manager.hash,
            repetition=self._repetition,
        )
        setup_logging(
            console_level=cfg.logging.console_level,
            file_level=cfg.logging.file_level,
            log_file=self._run.log_path,
        )
        if cfg.logging.snapshot_config:
            self._config_manager.save(self._run.config_path)

        self._data_logger = DataLogger(
            csv_path=self._run.telemetry_path if cfg.logging.write_csv else None,
            parquet_path=(
                self._run.path("telemetry.parquet") if cfg.logging.write_parquet else None
            ),
            flush_every=cfg.logging.flush_every,
            log_every_n_ticks=cfg.logging.log_every_n_ticks,
        )
        self._event_logger = EventLogger(self._run.events_path)

    def _apply_initial_speed(self) -> None:
        """Start the platoon at the configured initial speed."""
        speed_ms = self._config.platoon.initial_speed_kmh / 3.6
        for vehicle in self._vehicles:
            vehicle.set_target_velocity(speed_ms)
        _log.info("initial velocity injected: %.1f m/s", speed_ms)

    def _condition_drivetrains(self) -> None:
        assert self._world_manager is not None
        target = self._config.platoon.initial_speed_kmh / 3.6
        dt = self._config.simulation.fixed_delta_seconds
        mappers = [ControlMapper(self._config.control.mapper) for _ in self._vehicles]
        ticks = self._config.simulation.warmup_ticks
        for _ in range(ticks):
            self._check_setup_interrupted()
            for vehicle, mapper in zip(self._vehicles, mappers):
                ego = vehicle.get_ground_truth(0.0)
                desired = self._config.control.longitudinal.speed_kp * (target - ego.speed)
                desired = max(
                    -self._config.control.longitudinal.max_decel,
                    min(self._config.control.longitudinal.max_accel, desired),
                )
                vehicle.apply_control(mapper.to_command(desired, 0.0, ego, dt))
            self._setup_tick()
        # Conditioning lets the suspension and drivetrain settle, but the
        # inverse actuator model is deliberately conservative and the trucks
        # can shed several metres per second during this phase.  The scenario
        # contract is an initial *speed*, not merely a velocity request made
        # one second earlier, so establish it again at the logging boundary.
        # No world tick follows here: the first agent command and the injected
        # velocity therefore take effect in the same deterministic frame.
        self._apply_initial_speed()
        if ticks:
            _log.info(
                "drivetrain conditioning complete: %d ticks (%.2f s) at %.1f m/s",
                ticks, ticks * dt, target,
            )

    def _setup_tick(self) -> SimSnapshot:
        """Advance setup by one frame, stopping promptly after an interrupt."""
        self._check_setup_interrupted()
        assert self._world_manager is not None
        snapshot = self._world_manager.tick()
        self._check_setup_interrupted()
        return snapshot

    def prime_sensors(self, suites: Any, ticks: Optional[int] = None) -> None:
        """Fill newly attached sensor buffers before agents take control.

        CARLA may deliver a partial first radar revolution.  Priming keeps that
        frame out of the estimator while preserving the configured initial
        velocity and bumper gaps.  These frames are setup, not experiment
        duration, so the run counter is re-anchored afterwards.
        """
        count = self._config.simulation.warmup_ticks if ticks is None else ticks
        if count < 1:
            raise ValueError("sensor priming requires at least one tick")
        target_speed = self._config.platoon.initial_speed_kmh / 3.6
        suite_values = list(suites.values())
        for _ in range(count):
            if target_speed > 0.0:
                for vehicle in self._vehicles:
                    vehicle.set_target_velocity(target_speed)
            snapshot = self._setup_tick()
            for suite in suite_values:
                suite.poll(snapshot.frame)
                if suite.radar is not None:
                    suite.radar.observe_convention(
                        suite.radar_scan(), target_speed
                    )
        if target_speed > 0.0:
            self._apply_initial_speed()
        assert self._world_manager is not None
        self._run_start_tick = self._world_manager.clock.tick
        _log.info("sensor priming complete: %d ticks", count)

    def _check_setup_interrupted(self) -> None:
        if self._interrupted:
            raise KeyboardInterrupt

    def _record_setup_metadata(self, spawn_report: dict[str, Any]) -> None:
        assert self._run is not None
        carla_info = self._connection.version_info() if self._connection else {}
        self._run.update_metadata(
            simulation_backend=carla_info.get("backend", "unknown"),
            config_sources=list(self._config_manager.sources),
            carla=carla_info,
            seeds={
                "master": self._seeds.master_seed,
                "repetition": self._repetition,
                "effective": self._seeds.effective_seed,
                "issued": self._seeds.issued(),
            },
            spawn=spawn_report,
            timestep={
                "fixed_delta_seconds": self._config.simulation.fixed_delta_seconds,
                "rate_hz": self._config.simulation.rate_hz,
                "warmup_ticks": self._config.simulation.warmup_ticks,
            },
        )
        self._run.write_metadata()

    # signal handling
    def _install_signal_handler(self) -> None:
        """Turn Ctrl-C into a clean shutdown request."""

        def handler(_signum: int, _frame: Optional[FrameType]) -> None:
            if self._tearing_down:
                _log.warning("interrupt received during cleanup; cleanup will continue")
                return
            if self._interrupted:  # second Ctrl-C: let it through
                raise KeyboardInterrupt
            self._interrupted = True
            self._termination = TerminationReason.USER_INTERRUPT
            _log.warning("interrupt received; finishing the current tick and stopping")

        try:
            self._previous_sigint = signal.signal(signal.SIGINT, handler)
        except (ValueError, OSError):  # pragma: no cover - non-main thread
            _log.debug("could not install a SIGINT handler in this context")

    def _restore_signal_handler(self) -> None:
        if self._previous_sigint is not None:
            try:
                signal.signal(signal.SIGINT, self._previous_sigint)
            except (ValueError, OSError):  # pragma: no cover
                pass
            self._previous_sigint = None

    # run loop
    def tick(self) -> SimSnapshot:
        """Advance one step and report the manager-side tick cost."""
        if self._torn_down:
            raise SimulationError("tick() cannot be called after teardown")
        if not self._setup_complete:
            raise SimulationError("setup() must be called before tick()")
        assert self._world_manager is not None

        self._profiler.begin_tick()
        try:
            with self._profiler.section("world_tick"):
                snapshot = self._world_manager.tick()

            set_sim_time(snapshot.sim_time, snapshot.tick)

            if self._config.simulation.spectator_follow and self._vehicles:
                # Frame the full platoon.
                tail = self._vehicles[-1].actor if len(self._vehicles) > 1 else None
                self._world_manager.follow_with_spectator(
                    self._vehicles[0].actor, tail=tail
                )
        except BaseException:
            self._profiler.cancel_tick()
            raise

        compute = self._profiler.end_tick()
        return SimSnapshot(
            tick=snapshot.tick,
            frame=snapshot.frame,
            sim_time=snapshot.sim_time,
            dt=snapshot.dt,
            platform_time=snapshot.platform_time,
            compute_time=compute,
        )

    def should_continue(self) -> bool:
        """Whether the run loop should perform another tick."""
        if not self._setup_complete or self._torn_down or self._interrupted:
            return False
        assert self._world_manager is not None
        run_ticks = self._world_manager.clock.tick - self._run_start_tick
        if run_ticks >= self._config.simulation.max_ticks:
            self._termination = TerminationReason.MAX_TICKS
            return False
        return True

    def stop(self, reason: TerminationReason = TerminationReason.SCENARIO_END) -> None:
        """Request loop termination with a recorded reason."""
        self._interrupted = True
        self._termination = reason

    # teardown
    def teardown(self) -> None:
        """Release run resources. Safe to call more than once."""
        if self._torn_down:
            return
        self._torn_down = True
        self._tearing_down = True
        try:
            _log.info("tearing down (reason: %s)", self._termination)

            # Close telemetry before destroying actors.
            for closable in (self._data_logger, self._event_logger):
                if closable is None:
                    continue
                try:
                    closable.close()
                except Exception as exc:
                    self._record_cleanup_error("closing a telemetry sink", exc)

            # Execute actor destruction before leaving synchronous mode.
            if self._registry is not None:
                try:
                    self._registry.destroy_all()
                    if self._registry.count:
                        raise RuntimeError(
                            f"{self._registry.count} actor(s) remain pending"
                        )
                except Exception as exc:
                    self._record_cleanup_error("destroying actors", exc)

            # Restore the world after actor destruction.
            if self._world_manager is not None:
                try:
                    if not self._world_manager.restore_settings():
                        detail = self._world_manager.restore_error or "unknown error"
                        self._record_cleanup_error(
                            "restoring world settings", RuntimeError(detail)
                        )
                except Exception as exc:
                    self._record_cleanup_error("restoring world settings", exc)

            # Record log closure failures in the final metadata.
            try:
                close_log_file()
            except Exception as exc:
                self._record_cleanup_error("closing the log file", exc)

            if self._cleanup_errors and self._error is None:
                self._error = "cleanup failed: " + "; ".join(self._cleanup_errors)
                if self._termination is not TerminationReason.USER_INTERRUPT:
                    self._termination = TerminationReason.ERROR

            # Include the cleanup outcome in the metadata.
            if self._run is not None:
                try:
                    self._run.finalise(
                        reason=self._termination,
                        error=self._error,
                        ticks=(
                            self._world_manager.clock.tick
                            if self._world_manager else 0
                        ),
                        telemetry_rows=(
                            self._data_logger.row_count if self._data_logger else 0
                        ),
                        events=self._event_logger.count if self._event_logger else 0,
                        determinism_violations=(
                            self._world_manager.clock.violations
                            if self._world_manager else 0
                        ),
                        profiling=self._profiler.summary(
                            self._config.simulation.fixed_delta_seconds
                        ),
                        cleanup_errors=list(self._cleanup_errors),
                    )
                    _log.info("run artefacts written to %s", self._run.run_dir)
                except Exception as exc:
                    _log.error("error finalising run metadata: %s", exc)
        finally:
            self._restore_signal_handler()
            self._tearing_down = False

    def _record_cleanup_error(self, action: str, exc: Exception) -> None:
        message = f"{action}: {type(exc).__name__}: {exc}"
        self._cleanup_errors.append(message)
        _log.error("cleanup error while %s: %s", action, exc)

    # context manager
    def __enter__(self) -> "SimulationManager":
        return self.setup()

    def __exit__(self, exc_type: Any, exc: Any, _tb: Any) -> bool:
        if exc_type is KeyboardInterrupt:
            self._termination = TerminationReason.USER_INTERRUPT
        elif exc_type is not None:
            self._termination = TerminationReason.ERROR
            self._error = f"{exc_type.__name__}: {exc}"
        self.teardown()
        return False  # never swallow exceptions

    # accessors
    @property
    def config(self) -> RootConfig:
        return self._config

    @property
    def spectator(self):
        """The spectator camera, for following the platoon."""
        try:
            if self._world_manager is None:
                return None
            return self._world_manager.world.get_spectator()
        except Exception:  # pragma: no cover - viewing aid
            return None

    @property
    def traffic_manager(self):
        """The Traffic Manager configured for this simulation."""
        return (
            self._world_manager.traffic_manager
            if self._world_manager is not None else None
        )

    @property
    def vehicles(self) -> List[Vehicle]:
        return list(self._vehicles)

    @property
    def leader(self) -> Vehicle:
        if not self._vehicles:
            raise SimulationError("no vehicles have been spawned")
        return self._vehicles[0]

    @property
    def followers(self) -> List[Vehicle]:
        return list(self._vehicles[1:])

    @property
    def world(self) -> Any:
        if self._world_manager is None:
            raise SimulationError("setup() has not been called")
        return self._world_manager.world

    @property
    def clock(self) -> Any:
        if self._world_manager is None:
            raise SimulationError("setup() has not been called")
        return self._world_manager.clock

    @property
    def data_logger(self) -> DataLogger:
        if self._data_logger is None:
            raise SimulationError("setup() has not been called")
        return self._data_logger

    @property
    def events(self) -> EventLogger:
        if self._event_logger is None:
            raise SimulationError("setup() has not been called")
        return self._event_logger

    @property
    def run(self) -> RunContext:
        if self._run is None:
            raise SimulationError("setup() has not been called")
        return self._run

    @property
    def profiler(self) -> TickProfiler:
        return self._profiler

    @property
    def seeds(self) -> SeedManager:
        return self._seeds
