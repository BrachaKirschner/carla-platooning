"""Per-run artefact directory and provenance capture.

Every run gets an isolated, self-describing directory:

    runs/20260726-143012_phase0_foundation_a1b2c3d4/
        config.yaml       fully resolved configuration
        metadata.json     provenance: versions, git commit, seeds, outcome
        telemetry.csv     per-tick time series
        events.jsonl      discrete events
        run.log           full-verbosity console log

The directory name embeds the config hash, so two runs of the same parameters
are visibly the same experiment, and a changed parameter is visible without
opening a file.

The metadata is written on entry *and* rewritten on exit. A run killed
mid-flight therefore still leaves a metadata file marking it incomplete, so a
partial run can never be mistaken for a successful one during analysis.
"""

from __future__ import annotations

import json
import platform
import socket
import subprocess
import sys
import atexit
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional, Union

from platoon.core.enums import TerminationReason
from platoon.core.exceptions import TelemetryError

__all__ = ["RunContext", "capture_environment", "git_revision"]


def git_revision(root: Optional[Path] = None) -> Dict[str, Any]:
    """Best-effort capture of the git state.

    ``dirty`` matters more than the commit hash: results produced from an
    uncommitted working tree are not reproducible from the repository alone,
    and the report should say so rather than imply otherwise.
    """
    cwd = str(root or Path.cwd())
    info: Dict[str, Any] = {"available": False, "commit": None, "branch": None, "dirty": None}
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=cwd, capture_output=True, text=True, timeout=5
        )
        if commit.returncode != 0:
            return info
        info["available"] = True
        info["commit"] = commit.stdout.strip()

        branch = subprocess.run(
            ["git", "rev-parse", "--abbrev-ref", "HEAD"],
            cwd=cwd, capture_output=True, text=True, timeout=5,
        )
        if branch.returncode == 0:
            info["branch"] = branch.stdout.strip()

        status = subprocess.run(
            ["git", "status", "--porcelain"], cwd=cwd, capture_output=True, text=True, timeout=5
        )
        if status.returncode == 0:
            info["dirty"] = bool(status.stdout.strip())
    except (OSError, subprocess.SubprocessError):
        return info
    return info


def capture_environment() -> Dict[str, Any]:
    """Software and host environment, archived with every run."""
    env: Dict[str, Any] = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "processor": platform.processor() or platform.machine(),
        "hostname": socket.gethostname(),
        "packages": {},
    }
    for name in ("numpy", "scipy", "pandas", "yaml", "carla"):
        try:
            module = __import__(name)
            env["packages"][name] = getattr(module, "__version__", "unknown")
        except Exception:
            env["packages"][name] = None
    return env


@dataclass
class RunContext:
    """Owns one run's output directory and metadata lifecycle."""

    run_dir: Path
    run_id: str
    experiment_name: str
    config_hash: str
    started_at: float = field(default_factory=time.time)
    metadata: Dict[str, Any] = field(default_factory=dict)
    _finalised: bool = field(default=False, init=False, repr=False)

    def __post_init__(self) -> None:
        # Registered as soon as the record exists, so an abrupt exit still
        # closes it. See _finalise_on_exit for why this matters.
        atexit.register(self._finalise_on_exit)

    # -- construction ------------------------------------------------------- #
    @classmethod
    def create(
        cls,
        output_root: Union[str, Path],
        experiment_name: str,
        config_hash: str,
        repetition: int = 0,
        extra_metadata: Optional[Dict[str, Any]] = None,
    ) -> "RunContext":
        """Create a fresh, uniquely-named run directory."""
        timestamp = datetime.now(timezone.utc).astimezone().strftime("%Y%m%d-%H%M%S")
        safe_name = "".join(c if c.isalnum() or c in "-_" else "_" for c in experiment_name)
        run_id = f"{timestamp}_{safe_name}_{config_hash}"
        if repetition:
            run_id = f"{run_id}_rep{repetition:02d}"

        root = Path(output_root)
        run_dir = root / run_id
        # A collision means two runs started in the same second with the same
        # parameters; suffix rather than overwrite, never silently clobber.
        suffix = 1
        while run_dir.exists():
            run_dir = root / f"{run_id}_{suffix}"
            suffix += 1

        try:
            run_dir.mkdir(parents=True, exist_ok=False)
        except OSError as exc:
            raise TelemetryError(f"could not create run directory {run_dir}: {exc}") from exc

        context = cls(
            run_dir=run_dir,
            run_id=run_dir.name,
            experiment_name=experiment_name,
            config_hash=config_hash,
        )
        context.metadata = {
            "run_id": context.run_id,
            "experiment": experiment_name,
            "config_hash": config_hash,
            "repetition": repetition,
            "started_at": datetime.fromtimestamp(
                context.started_at, timezone.utc
            ).isoformat(),
            "status": "running",
            "termination_reason": None,
            "environment": capture_environment(),
            "git": git_revision(),
        }
        if extra_metadata:
            context.metadata.update(extra_metadata)
        context.write_metadata()
        return context

    # -- paths -------------------------------------------------------------- #
    def path(self, filename: str) -> Path:
        return self.run_dir / filename

    @property
    def config_path(self) -> Path:
        return self.path("config.yaml")

    @property
    def metadata_path(self) -> Path:
        return self.path("metadata.json")

    @property
    def telemetry_path(self) -> Path:
        return self.path("telemetry.csv")

    @property
    def events_path(self) -> Path:
        return self.path("events.jsonl")

    @property
    def log_path(self) -> Path:
        return self.path("run.log")

    # -- metadata ----------------------------------------------------------- #
    def update_metadata(self, **entries: Any) -> None:
        self.metadata.update(entries)

    def write_metadata(self) -> None:
        """Persist metadata atomically.

        Write-then-rename means an interrupted write can never leave a
        truncated JSON file that breaks the whole batch analysis.
        """
        tmp = self.metadata_path.with_suffix(".json.tmp")
        try:
            tmp.write_text(
                json.dumps(self.metadata, indent=2, default=str), encoding="utf-8"
            )
            tmp.replace(self.metadata_path)
        except OSError as exc:
            raise TelemetryError(f"could not write metadata: {exc}") from exc

    def finalise(
        self,
        reason: TerminationReason = TerminationReason.COMPLETED,
        error: Optional[str] = None,
        **extra: Any,
    ) -> None:
        """Mark the run complete and flush final metadata. Idempotent."""
        if self._finalised:
            return
        ended = time.time()
        self.metadata.update(
            {
                "status": "error" if error else "complete",
                "termination_reason": str(reason),
                "ended_at": datetime.fromtimestamp(ended, timezone.utc).isoformat(),
                "wall_clock_seconds": round(ended - self.started_at, 3),
            }
        )
        if error:
            self.metadata["error"] = error
        self.metadata.update(extra)
        self.write_metadata()
        self._finalised = True
        # The run reached a normal end, so the safety net is no longer needed.
        atexit.unregister(self._finalise_on_exit)

    def _finalise_on_exit(self) -> None:
        """Last-resort finalisation, registered with :mod:`atexit`.

        Without this a run that dies abruptly -- a timeout during map reload,
        an interrupt, an unhandled error in a caller that never reaches its
        cleanup -- leaves `metadata.json` claiming `status: running` forever.
        An artefact that describes itself as in progress cannot be told apart
        from one that is genuinely still going, which makes a directory of runs
        unusable as an experimental record.

        Deliberately silent: at interpreter shutdown there is nowhere useful to
        report, and failing here would mask the original error.
        """
        if self._finalised:
            return
        try:
            self.finalise(
                reason=TerminationReason.ERROR,
                error="process exited before the run was finalised",
            )
        except Exception:  # pragma: no cover - interpreter shutdown
            pass

    @property
    def finalised(self) -> bool:
        return self._finalised

    def __repr__(self) -> str:  # pragma: no cover - diagnostic
        return f"RunContext(run_id={self.run_id!r}, dir={str(self.run_dir)!r})"
