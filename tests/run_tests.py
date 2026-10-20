#!/usr/bin/env python3
"""Dependency-free test runner.

``pytest tests/`` is the normal entry point. This runner exists so the suite
can also be executed on a bare Python installation -- a lab machine, a marker's
environment, or a CI image without the dev extras. It discovers ``test_*``
functions in ``test_*.py`` modules and reports the same pass/fail summary.

Usage:
    python tests/run_tests.py [-v] [pattern]
"""

from __future__ import annotations

import importlib.util
import logging
import sys
import time
import traceback
from pathlib import Path

TESTS_DIR = Path(__file__).resolve().parent
ROOT = TESTS_DIR.parent
for path in (str(ROOT / "src"), str(TESTS_DIR)):
    if path not in sys.path:
        sys.path.insert(0, path)

GREEN, RED, YELLOW, DIM, RESET = (
    "\033[32m", "\033[31m", "\033[33m", "\033[2m", "\033[0m"
)


def _load(path: Path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"could not load {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[path.stem] = module
    spec.loader.exec_module(module)
    return module


def main(argv: list[str]) -> int:
    verbose = "-v" in argv
    pattern = next((a for a in argv[1:] if not a.startswith("-")), "test_*.py")

    # Test output is about assertions, not application logs.
    logging.getLogger("platoon").setLevel(logging.CRITICAL)

    files = sorted(p for p in TESTS_DIR.glob(pattern) if p.name != "conftest.py")
    if not files:
        print(f"no test files matched {pattern!r}")
        return 1

    passed = failed = 0
    failures: list[tuple[str, str]] = []
    started = time.perf_counter()

    for file in files:
        try:
            module = _load(file)
        except Exception:
            print(f"{RED}ERROR{RESET} importing {file.name}")
            traceback.print_exc()
            failed += 1
            failures.append((file.name, "import error"))
            continue

        tests = sorted(
            name for name in dir(module)
            if name.startswith("test_") and callable(getattr(module, name))
        )
        if not tests:
            continue

        print(f"\n{DIM}{file.name}{RESET}")
        for name in tests:
            try:
                getattr(module, name)()
                passed += 1
                if verbose:
                    print(f"  {GREEN}PASS{RESET} {name}")
                else:
                    print(f"  {GREEN}.{RESET}", end="", flush=True)
            except Exception:
                failed += 1
                detail = traceback.format_exc()
                failures.append((f"{file.name}::{name}", detail))
                if verbose:
                    print(f"  {RED}FAIL{RESET} {name}")
                else:
                    print(f"  {RED}F{RESET}", end="", flush=True)
        if not verbose:
            print()

    elapsed = time.perf_counter() - started

    if failures:
        print(f"\n{RED}{'=' * 70}{RESET}")
        for name, detail in failures:
            print(f"{RED}FAILED{RESET} {name}")
            print(detail)

    total = passed + failed
    colour = GREEN if failed == 0 else RED
    print(f"\n{colour}{'=' * 70}{RESET}")
    print(f"{colour}{passed}/{total} passed{RESET}  ({failed} failed)  in {elapsed:.2f}s")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
