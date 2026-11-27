#!/usr/bin/env python3
"""Regenerate the figures used in the project report."""

from __future__ import annotations

import argparse
import csv
import math
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_ROOT / "src"))

GREEN, RED, YELLOW, BOLD, DIM, RESET = (
    "\033[32m", "\033[31m", "\033[33m", "\033[1m", "\033[2m", "\033[0m"
)

#: Cache for intermediate artefacts, so figures regenerate without re-running
#: the experiments unless asked.
_CACHE = _ROOT / "runs" / "_figures"


def _require_matplotlib():
    try:
        import matplotlib

        matplotlib.use("Agg")          # headless: no display on a lab machine
        import matplotlib.pyplot as plt

        return plt
    except ImportError:
        print(
            f"{RED}matplotlib is required for figure generation.{RESET}\n"
            f"  pip install -e \".[analysis]\"\n"
            f"It is optional: the simulation and tests run with numpy and\n"
            f"pyyaml alone.",
            file=sys.stderr,
        )
        raise SystemExit(2)


def _style(plt) -> None:
    """One place for figure styling, so every figure matches the others."""
    plt.rcParams.update({
        "figure.figsize": (7.0, 4.0),
        "figure.dpi": 150,
        "savefig.dpi": 150,
        "savefig.bbox": "tight",
        "font.size": 9,
        "axes.grid": True,
        "grid.alpha": 0.3,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "legend.frameon": False,
    })


def _run(argv: Sequence[str], timeout: int = 3600) -> int:
    result = subprocess.run(
        [sys.executable] + list(argv), cwd=str(_ROOT),
        capture_output=True, text=True, timeout=timeout,
    )
    if result.returncode != 0:
        print(f"{YELLOW}  command exited {result.returncode}: "
              f"{' '.join(argv)}{RESET}")
    return result.returncode


def _read_telemetry(run_dir: Path) -> List[dict]:
    with (run_dir / "telemetry.csv").open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _series(rows: Sequence[dict], index: str, column: str) -> Tuple[List[float], List[float]]:
    times, values = [], []
    for row in rows:
        if row["platoon_index"] != index or not row.get(column):
            continue
        try:
            values.append(float(row[column]))
            times.append(float(row["sim_time"]))
        except ValueError:
            continue
    return times, values


# Figures
def figure_acc_vs_cacc(plt, out: Path, force: bool) -> Optional[Path]:
    """Spacing-error traces down the platoon, with and without feedforward."""
    figure, axes = plt.subplots(1, 2, figsize=(10.0, 4.0), sharey=True)

    for axis, (kff, title) in zip(axes, ((0.0, "ACC ($k_{ff}=0$)"),
                                        (0.58, "CACC ($k_{ff}=0.58$)"))):
        # The sweep does not tag its run directories by kff, so the excitation
        # is run directly here with the gain set explicitly.
        tag = f"cacc_trace_{kff}"
        data_dir = _CACHE / tag
        if force or not data_dir.exists():
            _run([
                "scripts/run_safety_scenarios.py", "--offline", "--quiet",
                "--config", "configs/scenarios/acc_cacc_string_stability.yaml",
                "--set", f"control.longitudinal.kff={kff}",
                "--set", "simulation.max_ticks=3000",
                "--set", f"logging.output_root={data_dir}",
            ])
        runs = sorted(data_dir.glob("*")) if data_dir.exists() else []
        if not runs:
            continue
        rows = _read_telemetry(runs[-1])
        for index in ("1", "2", "3", "4"):
            times, values = _series(rows, index, "gap_error")
            if not times:
                continue
            # A follower with no tracked target reports gap_error as infinite
            # -- a real state (analysis/string_stability.py's _finite()),
            # not a measurement -- and plotting it against an autoscaled axis
            # made the line appear to break off entirely partway through the
            # window instead of showing a dropout. Dropping those samples
            # draws a straight segment across the gap rather than a value
            # that was never actually measured.
            window = [
                (t, v) for t, v in zip(times, values)
                if 40.0 <= t <= 100.0 and math.isfinite(v)
            ]
            if window:
                axis.plot([t for t, _ in window], [v for _, v in window],
                          linewidth=0.9, label=f"follower {index}")
        axis.set_title(title)
        axis.set_xlabel("simulation time (s)")
    axes[0].set_ylabel("spacing error (m)")
    axes[0].legend(fontsize=8)
    figure.suptitle("Disturbance propagation along the platoon", y=1.0)
    path = out / "fig2_acc_vs_cacc.png"
    figure.savefig(path)
    plt.close(figure)
    return path


def figure_cutin(plt, out: Path, force: bool) -> Optional[Path]:
    """Gap and behaviour mode through a cut-in."""
    data_dir = _CACHE / "cutin"
    if force or not data_dir.exists():
        _run([
            "scripts/run_safety_scenarios.py", "--offline", "--quiet",
            "--config", "configs/scenarios/cutin.yaml",
            "--set", f"logging.output_root={data_dir}",
        ])
    runs = sorted(data_dir.glob("*")) if data_dir.exists() else []
    if not runs:
        return None
    rows = _read_telemetry(runs[-1])

    figure, (top, bottom) = plt.subplots(
        2, 1, figsize=(8.0, 5.0), sharex=True,
        gridspec_kw={"height_ratios": [2, 1]},
    )
    times, gaps = _series(rows, "1", "gap")
    _t, targets = _series(rows, "1", "target_gap")
    top.plot(times, gaps, label="measured gap", linewidth=1.1)
    if targets:
        top.plot(times[: len(targets)], targets, "--",
                 label="target gap", linewidth=1.0)
    top.set_ylabel("gap (m)")
    top.set_title("Cut-in: follower 1 re-targets and opens its gap")
    top.legend(fontsize=8)

    modes = [(float(r["sim_time"]), r["mode"])
             for r in rows if r["platoon_index"] == "1" and r.get("mode")]
    unique = sorted({m for _t, m in modes})
    index_of = {m: i for i, m in enumerate(unique)}
    bottom.step([t for t, _ in modes], [index_of[m] for _, m in modes],
                where="post", linewidth=1.1, color="#C44E52")
    bottom.set_yticks(range(len(unique)))
    bottom.set_yticklabels(unique, fontsize=7)
    bottom.set_xlabel("simulation time (s)")
    bottom.set_ylabel("FSM state")
    path = out / "fig4_cutin.png"
    figure.savefig(path)
    plt.close(figure)
    return path


def figure_degradation(plt, out: Path, force: bool) -> Optional[Path]:
    """Headway widening through a V2V outage."""
    data_dir = _CACHE / "v2v_loss"
    if force or not data_dir.exists():
        _run([
            "scripts/run_v2v_experiments.py", "--offline", "--quiet",
            "--config", "configs/scenarios/v2v_outage.yaml",
            "--outage", "40", "55",
            "--set", f"logging.output_root={data_dir}",
        ])
    runs = sorted(data_dir.glob("*")) if data_dir.exists() else []
    if not runs:
        return None
    rows = _read_telemetry(runs[-1])

    figure, axis = plt.subplots()
    times, gaps = _series(rows, "1", "gap")
    _t, targets = _series(rows, "1", "target_gap")
    axis.plot(times, gaps, label="measured gap", linewidth=1.1)
    if targets:
        axis.plot(times[: len(targets)], targets, "--",
                  label="target gap", linewidth=1.0)
    axis.axvspan(40.0, 70.0, color="crimson", alpha=0.12)
    axis.text(55.0, axis.get_ylim()[1] * 0.97, "V2V outage", color="crimson",
              fontsize=8, ha="center", va="top")
    axis.set_xlabel("simulation time (s)")
    axis.set_ylabel("gap (m)")
    axis.set_title("Degraded mode: the platoon widens its headway on link loss")
    axis.legend(fontsize=8)
    path = out / "fig5_v2v_degradation.png"
    figure.savefig(path)
    plt.close(figure)
    return path


_FIGURES = (
    ("ACC vs CACC disturbance propagation", figure_acc_vs_cacc),
    ("cut-in response", figure_cutin),
    ("V2V degradation", figure_degradation),
)


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Regenerate report figures")
    parser.add_argument("--out", default=str(_ROOT / "docs" / "figures"))
    parser.add_argument("--offline", action="store_true",
                        help="accepted for symmetry; figures are always offline")
    parser.add_argument("--force", action="store_true",
                        help="re-run the experiments instead of reusing artefacts")
    args = parser.parse_args(argv)

    plt = _require_matplotlib()
    _style(plt)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    _CACHE.mkdir(parents=True, exist_ok=True)

    print(f"\n{BOLD}Regenerating report figures{RESET}")
    print(f"{DIM}{'=' * 70}{RESET}\n")

    produced: List[Path] = []
    for label, builder in _FIGURES:
        print(f"{DIM}  building: {label}{RESET}", flush=True)
        try:
            path = builder(plt, out, args.force)
        except Exception as exc:  # noqa: BLE001 - one bad figure must not stop the set
            print(f"  [{RED}FAIL{RESET}] {label}: {type(exc).__name__}: {exc}")
            continue
        if path is None:
            print(f"  [{YELLOW}SKIP{RESET}] {label}: source data unavailable")
            continue
        produced.append(path)
        print(f"  [{GREEN} OK {RESET}] {path.relative_to(_ROOT)}")

    print(f"\n{DIM}{'=' * 70}{RESET}")
    print(f"{GREEN}{BOLD}{len(produced)}/{len(_FIGURES)} figures written to "
          f"{out.relative_to(_ROOT)}{RESET}")
    print(f"{DIM}Every figure is produced from a run's telemetry or a sweep's "
          f"JSON output;\nnone is drawn by hand. Use --force to re-run the "
          f"underlying experiments.{RESET}\n")
    return 0 if len(produced) == len(_FIGURES) else 1


if __name__ == "__main__":
    sys.exit(main())
