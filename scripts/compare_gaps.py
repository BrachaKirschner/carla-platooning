#!/usr/bin/env python3
"""Compare normal and close truck following in one easy-to-run CARLA test.

The script runs two otherwise identical three-truck demonstrations on the
already-running CARLA Town04 server:

* normal:  8 m + 0.6 s x speed (18 m at 60 km/h)
* compact: 6 m + 0.6 s x speed (16 m at 60 km/h)

Each run contains steady cruise, a gentle leader speed disturbance, and a total
V2V blackout.  V2V, CACC gains, filtering, and the 1.4 s sensor-only fallback
are kept identical.  At the end, one table compares tracking, clearance, TTC,
comfort jerk, and safety-governor use.
"""

from __future__ import annotations

import argparse
import sys
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from typing import Iterable, List, Tuple


_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_ROOT / "scripts"))

from demo_platoon import Demo, _offline_context  # noqa: E402
from platoon.core.exceptions import PlatoonError  # noqa: E402


def _demo_args(args: argparse.Namespace, compact_gap: bool, label: str) -> SimpleNamespace:
    """Arguments consumed by :class:`demo_platoon.Demo` for one fair arm."""
    return SimpleNamespace(
        offline=args.offline,
        quick=args.quick,
        render=not args.no_render,
        compact_gap=compact_gap,
        output_root=str(Path(args.output_root) / label),
        set=[],
    )


def _run_one(args: argparse.Namespace, compact_gap: bool, label: str) -> Tuple[int, Demo]:
    demo = Demo(_demo_args(args, compact_gap, label))
    context = _offline_context() if args.offline else nullcontext()
    with context:
        result = demo.run()
    return result, demo


def _judged(demo: Demo) -> Iterable[object]:
    return (report for report in demo.reports if report.key != "formation")


def _print_comparison(normal: Demo, compact: Demo) -> None:
    normal_reports = {report.key: report for report in _judged(normal)}
    compact_reports = {report.key: report for report in _judged(compact)}

    print("\n" + "=" * 100)
    print("NORMAL 18 m versus COMPACT 16 m -- same CACC, V2V, and fallback settings")
    print("=" * 100)
    print(f"{'scenario':<20} {'normal: error / gap / TTC / jerk / gov':<38} "
          "compact: error / gap / TTC / jerk / gov")
    print("-" * 100)
    names = {
        "cruise": "Cruise",
        "disturbance": "Speed disturbance",
        "blackout": "V2V blackout",
    }
    for key in ("cruise", "disturbance", "blackout"):
        baseline = normal_reports[key]
        closer = compact_reports[key]
        left = (f"{baseline.mean_abs_gap_error:.2f}m / {baseline.min_gap:.2f}m / "
                f"{baseline.min_ttc:.2f}s / {baseline.p99_comfort_jerk:.2f} / "
                f"{baseline.interventions}")
        right = (f"{closer.mean_abs_gap_error:.2f}m / {closer.min_gap:.2f}m / "
                 f"{closer.min_ttc:.2f}s / {closer.p99_comfort_jerk:.2f} / "
                 f"{closer.interventions}")
        print(f"{names[key]:<20} {left:<46} {right}")
    print("\nValues are: mean absolute gap error / minimum observed gap / minimum TTC / "
          "comfort-jerk p99 / safety-governor interventions.")
    print("The compact result is experimental; a completed comparison is not a claim "
          "that it replaces the validated normal gap.")


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Compare normal and compact following gaps in live CARLA",
    )
    parser.add_argument("--quick", action="store_true",
                        help="shorten observation windows without cutting the outage")
    parser.add_argument("--offline", action="store_true",
                        help="use the included fake CARLA module instead of the server")
    parser.add_argument("--no-render", action="store_true",
                        help="disable CARLA rendering for a faster measurement run")
    parser.add_argument("--output-root", default=str(_ROOT / "runs" / "gap_comparison"),
                        help="folder for the normal/ and compact/ telemetry")
    return parser


def main(argv: List[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    try:
        print("\nRunning normal 18 m gap...\n")
        normal_code, normal = _run_one(args, compact_gap=False, label="normal_18m")
        print("\nRunning compact 16 m gap...\n")
        compact_code, compact = _run_one(args, compact_gap=True, label="compact_16m")
    except PlatoonError as exc:
        print(f"\nCould not complete the comparison: {type(exc).__name__}: {exc}")
        return 2

    _print_comparison(normal, compact)
    print(f"\nTelemetry: {args.output_root}")
    if normal_code or compact_code:
        print("One or both arms missed a demo criterion; that result is part of the comparison.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
