#!/usr/bin/env python3
"""Run the complete project acceptance campaign against a live CARLA server.

This is deliberately an orchestrator rather than another simulation.  It runs
the component suite and every scenario configuration through the phase runner
that owns it, keeps a separate log for each command, and writes one final JSON
and Markdown report.  A non-zero result from an explicitly documented baseline
or experiment is recorded as a finding; infrastructure errors and failures in
the required acceptance cases fail the campaign.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable, Optional, Sequence

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from platoon.config.manager import ConfigManager  # noqa: E402


SCENARIO_CONFIGS = frozenset(path.name for path in (ROOT / "configs/scenarios").glob("*.yaml"))
PINNED_SPAWNS = {2: 72, 3: 72, 4: 134, 5: 152}


@dataclass(frozen=True)
class Case:
    id: str
    title: str
    command: tuple[str, ...]
    kind: str = "required"  # required or evidence
    config: Optional[str] = None
    timeout_factor: float = 1.0


@dataclass
class Result:
    id: str
    title: str
    kind: str
    status: str
    exit_code: Optional[int]
    elapsed_s: float
    command: list[str]
    log: str
    config: Optional[str]
    detail: str = ""


def _scenario(
    case_id: str,
    title: str,
    runner: str,
    config: str,
    *,
    kind: str = "required",
    extra: Sequence[str] = (),
    timeout_factor: float = 1.0,
) -> Case:
    command = [runner, "--config", f"configs/scenarios/{config}"]
    if runner != "scripts/run_phase0_smoke.py":
        command.append("--quiet")
    command.extend(extra)
    return Case(case_id, title, tuple(command), kind, config, timeout_factor)


def build_cases(ablation_repetitions: int = 1) -> list[Case]:
    """Return the ordered complete campaign catalog.

    ``evidence`` cases still execute and are always reported.  Exit code 1 is
    permitted for them because the project intentionally retains failed
    baselines and experiments whose validity criteria are not met.  Exit code
    2+, a timeout, or inability to start remains a campaign error.
    """
    cases = [
        Case(
            "components",
            "All unit and component tests",
            ("tests/run_tests.py",),
        ),
        Case(
            "phase0",
            "CARLA connection, deterministic ticks, spawn, logging and cleanup",
            ("scripts/run_phase0_smoke.py", "--config", "configs/default.yaml"),
            config="default.yaml",
        ),
        _scenario("p1_cruise", "Ground-truth steady cruise", "scripts/run_phase1.py", "phase1_steady_cruise.yaml"),
        _scenario("p1_step", "Leader speed-step response", "scripts/run_phase1.py", "phase1_leader_step.yaml", kind="evidence"),
        _scenario("p1_sine", "Dynamic sine tracking", "scripts/run_phase1.py", "phase1_sine.yaml", kind="evidence"),
        _scenario("constant_30m", "Original 30 m constant-distance baseline", "scripts/run_phase1.py", "brief_constant_distance_30m.yaml", kind="evidence"),
        _scenario("p2_radar", "Radar target association and sensor control", "scripts/run_phase2.py", "phase2_steady_cruise.yaml", kind="evidence"),
        _scenario("p2_radar_step", "Radar response to a leader speed step", "scripts/run_phase2.py", "phase2_leader_step.yaml", kind="evidence"),
        _scenario("p2_lidar", "LiDAR target association and sensor control", "scripts/run_phase2.py", "phase2_lidar_steady_cruise.yaml", kind="evidence"),
        _scenario("p3_fusion", "Radar/V2V fusion at steady cruise", "scripts/run_phase3.py", "phase3_steady_cruise.yaml"),
        _scenario("p3_burst", "Bursty packet-loss robustness", "scripts/run_phase3.py", "phase3_burst_loss.yaml", kind="evidence"),
        _scenario(
            "p3_outage",
            "Complete V2V outage, sensor fallback and recovery",
            "scripts/run_phase3.py",
            "phase3_v2v_loss.yaml",
            extra=("--outage", "40", "55"),
        ),
        _scenario("v2v_degradation", "Legacy degraded-link configuration", "scripts/run_phase3.py", "v2v_degradation.yaml", kind="evidence"),
        _scenario("p4_cacc_cruise", "CACC feedforward at steady cruise", "scripts/run_phase3.py", "phase4_cacc_cruise.yaml"),
        _scenario("p4_string", "Live ACC/CACC string-stability validity experiment", "scripts/run_phase4.py", "phase4_string_stability.yaml", kind="evidence", timeout_factor=2.0),
        _scenario("p5_fsm", "Tactical state-machine cruise", "scripts/run_phase5.py", "phase5_fsm_cruise.yaml"),
        _scenario("p5_cutin", "Cut-in detection and response", "scripts/run_phase5.py", "phase5_cutin.yaml"),
        _scenario("p5_brake", "Emergency braking and reaction time", "scripts/run_phase5.py", "phase5_emergency_brake.yaml"),
        _scenario("legacy_brake", "Legacy emergency-braking configuration audit", "scripts/run_phase5.py", "emergency_braking.yaml", kind="evidence"),
        Case(
            "fuel_proxy",
            "Matched fuel-efficiency proxy experiment",
            ("scripts/run_fuel_proxy.py", "--config", "configs/scenarios/phase1_sine.yaml", "--quiet"),
            kind="evidence",
            config="phase1_sine.yaml",
        ),
        Case(
            "ablations",
            "All Phase 6 component ablations",
            (
                "scripts/run_ablations.py",
                "--config", "configs/scenarios/phase6_ablation_base.yaml",
                "--repetitions", str(ablation_repetitions),
                "--out", "{campaign}/ablations.json",
            ),
            kind="evidence",
            config="phase6_ablation_base.yaml",
            timeout_factor=4.0,
        ),
    ]
    return cases


def covered_scenarios(cases: Iterable[Case]) -> set[str]:
    covered: set[str] = set()
    for case in cases:
        if case.config is not None and case.config != "default.yaml":
            covered.add(case.config)
    return covered


def classify(kind: str, exit_code: Optional[int], timed_out: bool = False) -> tuple[str, str]:
    if timed_out:
        return "ERROR", "timed out"
    if exit_code is None:
        return "ERROR", "process could not be started"
    if exit_code == 0:
        return "PASS", "all runner criteria passed"
    if kind == "evidence" and exit_code == 1:
        return "FINDING", "runner completed but one or more stated criteria failed"
    if exit_code >= 2:
        return "ERROR", f"runner/configuration error (exit {exit_code})"
    return "FAIL", "required acceptance criteria failed"


def _resolved_command(case: Case, campaign: Path, render: bool) -> list[str]:
    command = [sys.executable]
    command.extend(part.replace("{campaign}", campaign.as_posix()) for part in case.command)
    if case.config is None:
        return command

    config_path = ROOT / ("configs" if case.config == "default.yaml" else "configs/scenarios") / case.config
    size = ConfigManager.load(config_path).config.platoon.size
    spawn = PINNED_SPAWNS.get(size)
    overrides = [
        "carla.map_name=Town04",
        "carla.reload_map=true",
        f"simulation.no_rendering_mode={'false' if render else 'true'}",
        f"logging.output_root={(campaign / 'artifacts').as_posix()}",
    ]
    if spawn is not None:
        overrides.append(f"platoon.spawn_point_index={spawn}")
    for value in overrides:
        command.extend(("--set", value))
    return command


def probe_carla(host: str, port: int, timeout_s: float) -> dict[str, object]:
    try:
        import carla  # type: ignore
    except ImportError as exc:
        raise RuntimeError("the CARLA Python client is not installed in this interpreter") from exc
    try:
        client = carla.Client(host, port)
        client.set_timeout(timeout_s)
        server_version = client.get_server_version()
        client_version = client.get_client_version()
        world = client.get_world()
        map_name = world.get_map().name
        settings = world.get_settings()
        actors = world.get_actors()
    except Exception as exc:
        raise RuntimeError(f"cannot connect to CARLA at {host}:{port}: {exc}") from exc
    return {
        "host": host,
        "port": port,
        "client_version": client_version,
        "server_version": server_version,
        "initial_map": map_name,
        "initial_synchronous_mode": bool(settings.synchronous_mode),
        "initial_vehicle_count": len(actors.filter("vehicle.*")),
        "initial_sensor_count": len(actors.filter("sensor.*")),
    }


def _run_case(case: Case, command: list[str], campaign: Path, timeout_s: float) -> Result:
    log_path = campaign / "logs" / f"{case.id}.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    timed_out = False
    exit_code: Optional[int] = None
    print(f"\n[{case.id}] {case.title}")
    print("  " + subprocess.list2cmdline(command), flush=True)
    process: Optional[subprocess.Popen[bytes]] = None
    try:
        with log_path.open("w", encoding="utf-8", errors="replace") as log:
            child = subprocess.Popen(
                command,
                cwd=ROOT,
                stdout=log,
                stderr=subprocess.STDOUT,
                env={**os.environ, "PYTHONUNBUFFERED": "1"},
            )
            process = child
            next_update = started + 30.0
            while child.poll() is None:
                now = time.monotonic()
                if now - started > timeout_s:
                    timed_out = True
                    child.terminate()
                    try:
                        child.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        child.kill()
                        child.wait()
                    break
                if now >= next_update:
                    print(f"  still running ({(now - started) / 60:.1f} min); log: {log_path}", flush=True)
                    next_update = now + 30.0
                time.sleep(1.0)
            exit_code = child.returncode
    except (OSError, KeyboardInterrupt) as exc:
        if isinstance(exc, KeyboardInterrupt):
            if process is not None and process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
            raise
        detail = f"could not start: {exc}"
    else:
        detail = ""
    elapsed = time.monotonic() - started
    status, classified_detail = classify(case.kind, exit_code, timed_out)
    detail = detail or classified_detail
    print(f"  {status} in {elapsed:.1f}s - {detail}")
    return Result(
        case.id, case.title, case.kind, status, exit_code, round(elapsed, 3),
        command, str(log_path.relative_to(ROOT)), case.config, detail,
    )


def _write_report(campaign: Path, metadata: dict[str, object], results: list[Result]) -> None:
    required_failed = [r for r in results if r.kind == "required" and r.status != "PASS"]
    errors = [r for r in results if r.status == "ERROR"]
    campaign_error = bool(metadata.get("preflight_error") or metadata.get("interrupted"))
    payload = {
        **metadata,
        "finished_utc": datetime.now(timezone.utc).isoformat(),
        "overall_passed": not campaign_error and not required_failed and not errors,
        "counts": {status: sum(r.status == status for r in results) for status in ("PASS", "FINDING", "FAIL", "ERROR")},
        "results": [asdict(result) for result in results],
    }
    (campaign / "report.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    lines = [
        "# Live CARLA acceptance campaign",
        "",
        f"- Overall: **{'PASS' if payload['overall_passed'] else 'FAIL'}**",
        f"- Started: {str(metadata['started_utc'])}",
        f"- Finished: {payload['finished_utc']}",
    ]
    carla_info = metadata.get("carla")
    if isinstance(carla_info, dict):
        lines.extend([
            f"- CARLA client/server: {carla_info.get('client_version')} / {carla_info.get('server_version')}",
            f"- Initial map: {carla_info.get('initial_map')}; scenarios reload Town04",
        ])
    lines.extend([
        "",
        "`FINDING` means the diagnostic ran normally and retained an unsuccessful or invalid experimental result. It is evidence, not a hidden pass.",
        "",
        "| Case | Role | Result | Time | Detail | Log |",
        "|---|---|---:|---:|---|---|",
    ])
    for result in results:
        lines.append(
            f"| {result.id} | {result.kind} | **{result.status}** | {result.elapsed_s:.1f}s | "
            f"{result.detail} | `{result.log}` |"
        )
    lines.extend(["", "The JSON report contains the exact commands and exit codes.", ""])
    (campaign / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")


def _print_catalog(cases: Sequence[Case]) -> None:
    print(f"{len(cases)} cases; {len(covered_scenarios(cases))}/{len(SCENARIO_CONFIGS)} scenario files covered\n")
    for case in cases:
        marker = "must pass" if case.kind == "required" else "record evidence"
        print(f"{case.id:<18} {marker:<15} {case.title}")


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Complete live-CARLA project acceptance campaign")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=2000)
    parser.add_argument("--connect-timeout", type=float, default=30.0)
    parser.add_argument("--case-timeout-minutes", type=float, default=45.0)
    parser.add_argument("--ablation-repetitions", type=int, default=1,
                        help="use 5 for report-quality confidence intervals")
    parser.add_argument("--output", help="campaign directory (default: timestamped under runs/)")
    parser.add_argument("--only", action="append", default=[], metavar="CASE",
                        help="run only this case; repeat to select several")
    parser.add_argument("--start-at", metavar="CASE", help="resume from this case in catalog order")
    parser.add_argument("--render", action="store_true", help="leave CARLA rendering enabled")
    parser.add_argument("--list", action="store_true", help="list the complete catalog without connecting")
    args = parser.parse_args(argv)

    if args.ablation_repetitions < 1:
        parser.error("--ablation-repetitions must be at least 1")
    cases = build_cases(args.ablation_repetitions)
    missing = SCENARIO_CONFIGS - covered_scenarios(cases)
    if missing:
        print(f"internal error: scenario catalog misses {', '.join(sorted(missing))}", file=sys.stderr)
        return 2
    if args.list:
        _print_catalog(cases)
        return 0

    known = {case.id for case in cases}
    selected = set(args.only)
    unknown = selected - known
    if args.start_at and args.start_at not in known:
        unknown.add(args.start_at)
    if unknown:
        parser.error("unknown case(s): " + ", ".join(sorted(unknown)))
    if selected:
        cases = [case for case in cases if case.id in selected]
    if args.start_at:
        if args.start_at not in {case.id for case in cases}:
            parser.error("--start-at must be included by --only when both are used")
        start = next(i for i, case in enumerate(cases) if case.id == args.start_at)
        cases = cases[start:]

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    campaign = Path(args.output) if args.output else Path("runs") / f"live_acceptance_{stamp}"
    if not campaign.is_absolute():
        campaign = ROOT / campaign
    campaign.mkdir(parents=True, exist_ok=False)
    metadata: dict[str, object] = {
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "python": sys.version,
        "root": str(ROOT),
        "selected_cases": [case.id for case in cases],
        "scenario_files_covered": sorted(covered_scenarios(build_cases(args.ablation_repetitions))),
        "ablation_repetitions": args.ablation_repetitions,
    }

    print("Complete live CARLA acceptance campaign")
    print(f"output: {campaign}")
    try:
        metadata["carla"] = probe_carla(args.host, args.port, args.connect_timeout)
    except RuntimeError as exc:
        metadata["preflight_error"] = str(exc)
        _write_report(campaign, metadata, [])
        print(f"PRE-FLIGHT ERROR: {exc}")
        print(f"report: {campaign / 'REPORT.md'}")
        return 2
    info = metadata["carla"]
    assert isinstance(info, dict)
    print(f"CARLA {info['client_version']} -> {info['server_version']}; map {info['initial_map']}")
    print(f"running {len(cases)} cases; detailed output is saved per case")

    results: list[Result] = []
    try:
        for case in cases:
            command = _resolved_command(case, campaign, args.render)
            timeout_s = args.case_timeout_minutes * 60.0 * case.timeout_factor
            results.append(_run_case(case, command, campaign, timeout_s))
    except KeyboardInterrupt:
        print("\nInterrupted; writing the partial report.")
        metadata["interrupted"] = True
        _write_report(campaign, metadata, results)
        return 130

    _write_report(campaign, metadata, results)
    failed = [r for r in results if r.status == "ERROR" or (r.kind == "required" and r.status != "PASS")]
    print(f"\nCampaign {'FAILED' if failed else 'PASSED'}; report: {campaign / 'REPORT.md'}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
