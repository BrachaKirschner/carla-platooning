"""Tests for the one-command live acceptance orchestrator."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "run_live_acceptance.py"
SPEC = importlib.util.spec_from_file_location("run_live_acceptance", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)


def test_catalog_covers_every_scenario_configuration() -> None:
    cases = MODULE.build_cases()
    assert MODULE.covered_scenarios(cases) == MODULE.SCENARIO_CONFIGS


def test_case_ids_are_unique_and_all_commands_are_python_scripts() -> None:
    cases = MODULE.build_cases()
    assert len({case.id for case in cases}) == len(cases)
    assert all(case.command[0].endswith(".py") for case in cases)


def test_required_failure_fails_but_retained_result_is_a_finding() -> None:
    assert MODULE.classify("required", 0)[0] == "PASS"
    assert MODULE.classify("required", 1)[0] == "FAIL"
    assert MODULE.classify("evidence", 1)[0] == "FINDING"
    assert MODULE.classify("evidence", 2)[0] == "ERROR"
    assert MODULE.classify("evidence", None, timed_out=True)[0] == "ERROR"


def test_ablation_repetition_argument_reaches_the_command() -> None:
    case = next(case for case in MODULE.build_cases(5) if case.id == "ablations")
    index = case.command.index("--repetitions")
    assert case.command[index + 1] == "5"
