#!/usr/bin/env python3
"""Run the live CARLA experiments used to reproduce the project results."""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def _python_executable() -> Path:
    """Use the checked project environment when it is available.

    Selecting the repository environment here keeps NumPy, PyYAML and the
    CARLA client consistent for every child experiment.
    """
    candidate = ROOT / ".venv" / "Scripts" / "python.exe"
    return candidate if candidate.is_file() else Path(sys.executable)


@dataclass(frozen=True)
class LiveCase:
    name: str
    script: str
    arguments: tuple[str, ...] = ()
    required: bool = True


@dataclass(frozen=True)
class CaseResult:
    case: LiveCase
    status: str
    exit_code: int
    elapsed_s: float


CASES = (
    LiveCase(
        "CARLA connection and spawning",
        "check_carla_setup.py",
        ("--no-determinism-check",),
    ),
    LiveCase(
        "Steady gap control",
        "run_gap_control.py",
        ("--config", "configs/scenarios/gap_control_steady_cruise.yaml", "--quiet"),
    ),
    LiveCase(
        "Leader speed step",
        "run_gap_control.py",
        ("--config", "configs/scenarios/gap_control_leader_step.yaml", "--quiet"),
    ),
    LiveCase(
        "Leader sine disturbance",
        "run_gap_control.py",
        ("--config", "configs/scenarios/gap_control_sine.yaml", "--quiet"),
    ),
    LiveCase(
        "Original 30 m spacing comparison",
        "run_gap_control.py",
        ("--config", "configs/scenarios/brief_constant_distance_30m.yaml", "--quiet"),
        required=False,
    ),
    LiveCase(
        "Radar sensing",
        "run_sensor_experiments.py",
        ("--config", "configs/scenarios/radar_steady_cruise.yaml", "--quiet"),
    ),
    LiveCase(
        "LiDAR sensing comparison",
        "run_sensor_experiments.py",
        ("--config", "configs/scenarios/lidar_steady_cruise.yaml", "--quiet"),
        required=False,
    ),
    LiveCase(
        "Radar and V2V fusion",
        "run_v2v_experiments.py",
        ("--config", "configs/scenarios/v2v_steady_cruise.yaml", "--quiet"),
    ),
    LiveCase(
        "Complete V2V outage",
        "run_v2v_experiments.py",
        (
            "--config",
            "configs/scenarios/v2v_outage.yaml",
            "--outage",
            "40",
            "55",
            "--quiet",
        ),
    ),
    LiveCase(
        "ACC and CACC disturbance comparison",
        "run_acc_cacc_comparison.py",
        ("--config", "configs/scenarios/acc_cacc_live_string_stability.yaml", "--quiet"),
    ),
    LiveCase(
        "Tactical state-machine cruise",
        "run_safety_scenarios.py",
        ("--config", "configs/scenarios/tactical_cruise.yaml", "--quiet"),
    ),
    LiveCase(
        "Cut-in response",
        "run_safety_scenarios.py",
        ("--config", "configs/scenarios/cutin.yaml", "--quiet"),
    ),
    LiveCase(
        "Emergency braking",
        "run_safety_scenarios.py",
        ("--config", "configs/scenarios/emergency_braking.yaml", "--quiet"),
    ),
    LiveCase(
        "Formation and weather disengagement",
        "run_safety_scenarios.py",
        ("--config", "configs/scenarios/weather_lifecycle.yaml", "--quiet"),
    ),
    LiveCase(
        "Fuel proxy comparison",
        "run_fuel_proxy.py",
        ("--config", "configs/scenarios/gap_control_sine.yaml", "--quiet"),
        required=False,
    ),
    LiveCase(
        "Normal and compact gap comparison",
        "compare_gaps.py",
        ("--quick", "--no-render"),
        required=False,
    ),
)


def _command(case: LiveCase, strict_realtime: bool = False) -> list[str]:
    command = [
        str(_python_executable()),
        str(ROOT / "scripts" / case.script),
        *case.arguments,
    ]
    if strict_realtime and case.script == "check_carla_setup.py":
        command.append("--strict-realtime")
    return command


def _run(case: LiveCase, strict_realtime: bool = False) -> CaseResult:
    command = _command(case, strict_realtime)
    print(f"\n{'=' * 72}\n{case.name}\n{'=' * 72}")
    if not case.required:
        print(
            "Comparison/ablation case: an unmet hypothesis is reported as a "
            "FINDING and does not fail the validated experiment campaign."
        )
    print(subprocess.list2cmdline(command), flush=True)
    started = time.perf_counter()
    realtime_warning = False
    try:
        if case.script == "check_carla_setup.py":
            completed = subprocess.run(
                command,
                cwd=ROOT,
                check=False,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
            )
            output = completed.stdout or ""
            print(output, end="", flush=True)
            realtime_warning = "WARN" in output and "per-tick compute" in output
        else:
            completed = subprocess.run(command, cwd=ROOT, check=False)
        exit_code = completed.returncode
    except OSError as exc:
        print(f"Could not start the experiment: {exc}")
        exit_code = 127
    elapsed = time.perf_counter() - started

    if exit_code == 0:
        status = "WARN" if realtime_warning else "PASS"
    elif exit_code == 1 and not case.required:
        status = "FINDING"
    else:
        status = "FAIL"
    return CaseResult(case, status, exit_code, elapsed)


def _print_summary(results: list[CaseResult]) -> None:
    print(f"\n{'=' * 72}\nLive CARLA results\n{'=' * 72}")
    width = max(len(result.case.name) for result in results)
    for result in results:
        print(
            f"{result.case.name:<{width}}  {result.status:<7}  "
            f"{result.elapsed_s:7.1f} s  exit {result.exit_code}"
        )

    failed = [result.case.name for result in results if result.status == "FAIL"]
    warnings = [result.case.name for result in results if result.status == "WARN"]
    findings = [result.case.name for result in results if result.status == "FINDING"]
    passed = sum(result.status == "PASS" for result in results)
    warning_label = "warning" if len(warnings) == 1 else "warnings"
    finding_label = "finding" if len(findings) == 1 else "findings"
    failure_label = "failure" if len(failed) == 1 else "failures"
    print(
        f"\nSummary: {passed} passed, {len(warnings)} {warning_label}, "
        f"{len(findings)} {finding_label}, {len(failed)} {failure_label}."
    )
    if warnings:
        print("\nWarnings (non-fatal):")
        for name in warnings:
            print(f"- {name}")
    if findings:
        print("\nComparison cases that did not meet their target:")
        for name in findings:
            print(f"- {name}")
    if failed:
        print("\nFailed required experiments:")
        for name in failed:
            print(f"- {name}")
    else:
        print("\nAll required live experiments passed.")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--strict-realtime",
        action="store_true",
        help="make the CARLA setup check's 50 ms p95 real-time budget fatal",
    )
    args = parser.parse_args(argv)

    print("Live CARLA experiment runner")
    print("CARLA must already be running in Town04 with a matching Python client.")
    print(f"Python environment: {_python_executable()}")

    results: list[CaseResult] = []
    for index, case in enumerate(CASES):
        result = _run(case, strict_realtime=args.strict_realtime)
        results.append(result)
        if index == 0 and result.status == "FAIL":
            print("\nThe CARLA connection check failed; remaining experiments were not run.")
            break

    _print_summary(results)
    return 1 if any(result.status == "FAIL" for result in results) else 0


if __name__ == "__main__":
    raise SystemExit(main())
