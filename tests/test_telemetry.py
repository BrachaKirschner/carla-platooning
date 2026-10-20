"""Telemetry schema, streaming writers and run artefacts."""

from __future__ import annotations

import csv
import json
import tempfile
from pathlib import Path

from conftest import *  # noqa: F401,F403

from platoon.core.enums import BehaviorMode, CommQuality, TerminationReason
from platoon.core.exceptions import TelemetryError
from platoon.telemetry.run_context import RunContext
from platoon.telemetry.telemetry import (
    TELEMETRY_FIELDS,
    DataLogger,
    EventLogger,
    TelemetryRecord,
)


def _raises(exc_type, fn, *args, **kwargs) -> bool:
    try:
        fn(*args, **kwargs)
    except exc_type:
        return True
    except Exception:
        return False
    return False


def _record(tick: int = 0, **kwargs) -> TelemetryRecord:
    defaults = dict(tick=tick, sim_time=tick * 0.05, vehicle_id=1, platoon_index=1)
    defaults.update(kwargs)
    return TelemetryRecord(**defaults)


# --------------------------------------------------------------------------- #
# Schema
# --------------------------------------------------------------------------- #
def test_schema_covers_every_kpi_signal():
    """Declared in full up front so logs from all phases share one schema."""
    required = {
        "gap", "gap_error", "target_gap", "range_rate", "ttc", "time_headway",
        "speed", "accel", "jerk", "throttle", "brake", "steer",
        "mode", "v2v_quality", "v2v_latency", "collision", "compute_ms",
        "platoon_index", "sim_time",
    }
    assert required <= set(TELEMETRY_FIELDS)


def test_record_serialises_enums_and_booleans_for_csv():
    record = _record(mode=str(BehaviorMode.EMERGENCY_BRAKE), safety_override=True)
    row = record.to_row()
    assert row["mode"] == "emergency_brake"
    assert row["safety_override"] == 1        # booleans as 0/1, not True/False


def test_record_rounds_floats_below_sensor_resolution():
    row = _record(gap=20.123456789).to_row()
    assert row["gap"] == 20.123457


# --------------------------------------------------------------------------- #
# DataLogger
# --------------------------------------------------------------------------- #
def test_csv_round_trip_preserves_values_and_column_order():
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "telemetry.csv"
        with DataLogger(csv_path=path, flush_every=2) as logger:
            for tick in range(5):
                logger.write(_record(tick=tick, gap=20.0 + tick, speed=22.2))
            assert logger.row_count == 5

        with path.open(newline="", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))

        assert len(rows) == 5
        assert list(rows[0]) == list(TELEMETRY_FIELDS)   # frozen column order
        assert float(rows[3]["gap"]) == 23.0
        assert rows[0]["jerk"] == ""                     # unpopulated stays empty


def test_partial_run_is_recoverable_up_to_the_last_flush():
    """A crashed run must still yield usable data -- the interesting failures
    are exactly the ones that crash."""
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "telemetry.csv"
        logger = DataLogger(csv_path=path, flush_every=10)
        for tick in range(25):
            logger.write(_record(tick=tick))
        # Simulate a crash: no close(), only the automatic flushes.
        with path.open(newline="", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        assert len(rows) == 20      # two flushes of ten
        logger.close()


def test_decimation_reduces_rows_deterministically():
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "telemetry.csv"
        with DataLogger(csv_path=path, flush_every=100, log_every_n_ticks=5) as logger:
            for tick in range(50):
                logger.write(_record(tick=tick))
            assert logger.row_count == 10

        with path.open(newline="", encoding="utf-8") as handle:
            ticks = [int(row["tick"]) for row in csv.DictReader(handle)]
        assert ticks == [0, 5, 10, 15, 20, 25, 30, 35, 40, 45]


def test_writing_after_close_is_rejected():
    with tempfile.TemporaryDirectory() as tmp:
        logger = DataLogger(csv_path=Path(tmp) / "t.csv")
        logger.close()
        assert _raises(TelemetryError, logger.write, _record())


def test_logger_requires_an_output_target():
    assert _raises(TelemetryError, DataLogger)


def test_close_is_idempotent():
    with tempfile.TemporaryDirectory() as tmp:
        logger = DataLogger(csv_path=Path(tmp) / "t.csv")
        logger.close()
        logger.close()
        assert logger.closed


# --------------------------------------------------------------------------- #
# EventLogger
# --------------------------------------------------------------------------- #
def test_events_are_written_as_independently_valid_json_lines():
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "events.jsonl"
        with EventLogger(path) as events:
            events.log("v2v_lost", sim_time=12.5, tick=250, vehicle_id=7,
                       quality=str(CommQuality.LOST))
            events.log("emergency_brake", sim_time=13.0, tick=260,
                       vehicle_id=7, ttc=0.8)
            assert events.count == 2

        entries = [json.loads(line) for line in path.read_text().splitlines()]
        assert entries[0]["event"] == "v2v_lost"
        assert entries[0]["quality"] == "lost"
        assert entries[1]["ttc"] == 0.8


# --------------------------------------------------------------------------- #
# RunContext
# --------------------------------------------------------------------------- #
def test_run_directory_embeds_experiment_and_config_hash():
    with tempfile.TemporaryDirectory() as tmp:
        run = RunContext.create(tmp, "steady_cruise", "a1b2c3d4")
        assert "steady_cruise" in run.run_id and "a1b2c3d4" in run.run_id
        assert run.run_dir.is_dir()


def test_metadata_marks_a_run_as_running_before_completion():
    """A killed run must be distinguishable from a successful one."""
    with tempfile.TemporaryDirectory() as tmp:
        run = RunContext.create(tmp, "exp", "hash1234")
        assert json.loads(run.metadata_path.read_text())["status"] == "running"

        run.finalise(TerminationReason.MAX_TICKS, ticks=6000)
        metadata = json.loads(run.metadata_path.read_text())
        assert metadata["status"] == "complete"
        assert metadata["termination_reason"] == "max_ticks"
        assert metadata["ticks"] == 6000
        assert "wall_clock_seconds" in metadata


def test_metadata_records_an_error_outcome():
    with tempfile.TemporaryDirectory() as tmp:
        run = RunContext.create(tmp, "exp", "hash1234")
        run.finalise(TerminationReason.ERROR, error="SpawnError: occupied")
        metadata = json.loads(run.metadata_path.read_text())
        assert metadata["status"] == "error"
        assert "SpawnError" in metadata["error"]


def test_finalise_is_idempotent():
    with tempfile.TemporaryDirectory() as tmp:
        run = RunContext.create(tmp, "exp", "hash1234")
        run.finalise(TerminationReason.COMPLETED)
        first = run.metadata["ended_at"]
        run.finalise(TerminationReason.ERROR, error="ignored")
        assert run.metadata["ended_at"] == first
        assert run.finalised


def test_environment_and_git_provenance_are_captured():
    with tempfile.TemporaryDirectory() as tmp:
        run = RunContext.create(tmp, "exp", "hash1234")
        env = run.metadata["environment"]
        assert "python" in env and "packages" in env
        assert set(run.metadata["git"]) == {"available", "commit", "branch", "dirty"}


def test_concurrent_runs_do_not_collide():
    with tempfile.TemporaryDirectory() as tmp:
        a = RunContext.create(tmp, "exp", "samehash")
        b = RunContext.create(tmp, "exp", "samehash")
        assert a.run_dir != b.run_dir


# --------------------------------------------------------------------------- #
# Log file lifecycle
# --------------------------------------------------------------------------- #
def test_log_file_handler_is_closed_when_a_run_ends():
    """A leaked handler makes the run directory undeletable on Windows.

    POSIX allows unlinking an open file, so this defect was invisible on Linux
    while failing 35 tests on Windows with `PermissionError: [WinError 32]`.
    The assertion is therefore on the *handler*, not on directory removal, so
    it catches the fault on every platform.
    """
    import logging

    from fakes import fake_carla

    from platoon.config.manager import ConfigManager
    from platoon.simulation.carla_api import using_carla_module
    from platoon.simulation.simulation_manager import SimulationManager

    root = Path(__file__).resolve().parent.parent
    with using_carla_module(fake_carla), tempfile.TemporaryDirectory() as tmp:
        manager = ConfigManager.load(
            root / "configs" / "default.yaml",
            set_args=[f"logging.output_root={tmp}",
                      "logging.console_level=CRITICAL",
                      "simulation.max_ticks=30"],
        )
        with SimulationManager(manager) as sim:
            for _ in range(3):
                sim.tick()

        handlers = [
            h for h in logging.getLogger("platoon").handlers
            if isinstance(h, logging.FileHandler)
        ]
        assert not handlers, (
            f"{len(handlers)} log file handler(s) left open after teardown; "
            "the run directory cannot be deleted on Windows"
        )


def test_close_log_file_is_idempotent():
    import logging

    from platoon.telemetry.console import close_log_file, setup_logging

    with tempfile.TemporaryDirectory() as tmp:
        setup_logging(console_level="CRITICAL", log_file=Path(tmp) / "run.log")
        assert close_log_file() == 1
        assert close_log_file() == 0
        assert not [
            h for h in logging.getLogger("platoon").handlers
            if isinstance(h, logging.FileHandler)
        ]


def test_an_abandoned_run_is_still_finalised():
    """A run that dies abruptly must not claim to be still running.

    Observed live: a timeout during map reload left `metadata.json` reporting
    `status: running` permanently. An artefact that describes itself as in
    progress cannot be distinguished from one that genuinely is, which makes a
    directory of runs unusable as an experimental record.
    """
    import atexit

    from platoon.telemetry.run_context import RunContext

    with tempfile.TemporaryDirectory() as tmp:
        run_dir = Path(tmp) / "abandoned"
        run_dir.mkdir()
        run = RunContext(run_dir=run_dir, run_id="abandoned",
                         experiment_name="test", config_hash="deadbeef")
        run.metadata["status"] = "running"
        run.write_metadata()

        # Invoke the handler directly: atexit itself only fires at interpreter
        # shutdown, which a test cannot reach without ending the process.
        run._finalise_on_exit()

        import json
        recorded = json.loads((run_dir / "metadata.json").read_text())
        assert recorded["status"] == "error"
        assert "error" in recorded
        assert run.finalised

        # Idempotent: a later normal finalisation must not double-write.
        run._finalise_on_exit()
        atexit.unregister(run._finalise_on_exit)
