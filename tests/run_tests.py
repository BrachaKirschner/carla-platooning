#!/usr/bin/env python3
"""Run the project test suite with pytest."""

from __future__ import annotations

import sys
from pathlib import Path

TESTS_DIR = Path(__file__).resolve().parent


def main(argv: list[str]) -> int:
    try:
        import pytest
    except ImportError:
        print("pytest is required; install the project development dependencies.")
        return 2

    verbose = "-v" in argv
    pattern = next((arg for arg in argv[1:] if not arg.startswith("-")), "test_*.py")
    files = sorted(TESTS_DIR.glob(pattern))
    if not files:
        print(f"no test files matched {pattern!r}")
        return 1

    args = ["-v" if verbose else "-q", *(str(path) for path in files)]
    return int(pytest.main(args))


if __name__ == "__main__":
    sys.exit(main(sys.argv))
