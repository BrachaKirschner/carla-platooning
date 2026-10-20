#!/usr/bin/env python3
"""Regenerate every figure in the reports from archived run artefacts.

No figure in this project is drawn by hand or exported from a notebook. Each is
produced here from a run's telemetry CSV or a sweep's JSON output, so a figure
can always be traced back to the data that produced it and regenerated after a
code change.

The script runs the experiments it needs if their artefacts are absent, so a
clean checkout can produce the full figure set with one command. Existing
artefacts are reused, so regenerating after an edit is fast.

matplotlib is an **optional** dependency (``pip install -e ".[analysis]"``). The
project's core rule — that everything imports and tests with numpy and pyyaml
alone — is preserved: this is the only module that needs it, it is a script
rather than library code, and it fails with an actionable message rather than
an ImportError traceback.

Usage:
    python scripts/make_figures.py --offline
    python scripts/make_figures.py --offline --out docs/figures
    python scripts/make_figures.py --offline --force     # ignore cached artefacts
"""

from __future__ import annotations

import argparse
import csv
import json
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
            f"It is deliberately optional: the simulation, tests and\n"
            f"verify_all.py all run with numpy and pyyaml alone.",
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


# --------------------------------------------------------------------------- #
# Figures
# --------------------------------------------------------------------------- #
def figure_string_stability(plt, out: Path, force: bool) -> Optional[Path]:
    """Error gain against feedforward, across the excitation band.

    The project's headline result: where the gain crosses 1.
    """
    data_path = _CACHE / "string_stability.json"
    if force or not data_path.exists():
        data_path.parent.mkdir(parents=True, exist_ok=True)
        _run([
            "scripts/sweep_string_stability.py", "--offline",
            "--kff", "0.0", "0.2", "0.4", "0.55",
            "--frequencies", "0.0667", "0.125",
            "--set", "simulation.max_ticks=3000",
            "--out", str(data_path),
        ])
    if not data_path.exists():
        return None

    results = json.loads(data_path.read_text())["results"]
    frequencies = sorted({r["frequency_hz"] for r in results})

    # Both metrics are plotted, not just the worst-case one, because on the
    # offline fixture's closed test loop they tell different stories: the
    # ≥8-period window this measurement needs is longer than one lap, so
    # whichever single follower is crossing the lap join when a run happens to
    # sample it absorbs a real, curvature-driven transient the gains were
    # never re-tuned for (docs/REPORT.md §7.1). That inflates exactly one
    # pairwise ratio and dominates `peak_gain`, the worst-case metric, without
    # reflecting the platoon's overall propagation behaviour -- which is what
    # `mean_gain` (the geometric mean across the string) is for. Plotting only
    # `peak_gain` here previously produced a figure whose title asserted a
    # crossing the plotted line never actually shows.
    figure, axis = plt.subplots()
    colours = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    for colour, frequency in zip(colours, frequencies):
        rows = sorted(
            (r for r in results if r["frequency_hz"] == frequency),
            key=lambda r: r["kff"],
        )
        kffs = [r["kff"] for r in rows]
        axis.plot(kffs, [r["peak_gain"] for r in rows],
                  marker="o", linestyle="--", color=colour, alpha=0.5,
                  label=f"{frequency:.4f} Hz, worst pairwise gain")
        axis.plot(kffs, [r["mean_gain"] for r in rows],
                  marker="s", color=colour,
                  label=f"{frequency:.4f} Hz, string-wide gain")

    # The stability boundary is the point of the figure, so it is drawn, not
    # left to the reader to infer from the axis.
    axis.axhline(1.0, color="crimson", linestyle="--", linewidth=1.0)
    axis.text(0.01, 1.002, "string stability boundary", color="crimson",
              fontsize=8, va="bottom")
    axis.set_xlabel("feedforward gain $k_{ff}$")
    axis.set_ylabel(r"error gain $|\Gamma|$")
    axis.set_title("String stability: string-wide gain falls below 1, worst pairwise gain does not")
    axis.legend(title="excitation", fontsize=8)
    path = out / "fig1_string_stability.png"
    figure.savefig(path)
    plt.close(figure)
    return path


def figure_acc_vs_cacc(plt, out: Path, force: bool) -> Optional[Path]:
    """Spacing-error traces down the platoon, with and without feedforward."""
    figure, axes = plt.subplots(1, 2, figsize=(10.0, 4.0), sharey=True)

    for axis, (kff, title) in zip(axes, ((0.0, "ACC ($k_{ff}=0$)"),
                                        (0.55, "CACC ($k_{ff}=0.55$)"))):
        # The sweep does not tag its run directories by kff, so the excitation
        # is run directly here with the gain set explicitly.
        tag = f"cacc_trace_{kff}"
        data_dir = _CACHE / tag
        if force or not data_dir.exists():
            _run([
                "scripts/run_phase5.py", "--offline", "--quiet",
                "--config", "configs/scenarios/phase4_string_stability.yaml",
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


def figure_ablations(plt, out: Path, force: bool) -> Optional[Path]:
    """Ablation summary with confidence intervals.

    Log scale: the constant-distance arm is three orders of magnitude worse
    than the others, and a linear axis would render every other comparison as
    a flat line at zero.
    """
    data_path = _CACHE / "ablations.json"
    if force or not data_path.exists():
        data_path.parent.mkdir(parents=True, exist_ok=True)
        _run(["scripts/run_ablations.py", "--offline", "--repetitions", "5",
              "--out", str(data_path)], timeout=5400)
    if not data_path.exists():
        return None

    studies = json.loads(data_path.read_text())
    metric = "peak_abs_gap_error"
    labels, means, errors, colours = [], [], [], []
    palette = {"perception": "#4C72B0", "feedforward": "#55A868",
               "spacing": "#C44E52", "planner": "#8172B2", "governor": "#CCB974"}

    for study in ("perception", "feedforward", "spacing", "planner", "governor"):
        entry = studies.get(study)
        if not entry or metric not in entry["summaries"]:
            continue
        for arm, stats in entry["summaries"][metric].items():
            labels.append(f"{study}\n{arm}")
            means.append(stats["mean"])
            errors.append((stats["ci95_high"] - stats["ci95_low"]) / 2.0)
            colours.append(palette.get(study, "grey"))

    figure, axis = plt.subplots(figsize=(11.0, 4.2))
    positions = range(len(labels))
    axis.bar(positions, means, yerr=errors, capsize=3, color=colours, alpha=0.85)
    axis.set_yscale("log")
    axis.set_xticks(list(positions))
    axis.set_xticklabels(labels, fontsize=7, rotation=45, ha="right")
    axis.set_ylabel("peak |spacing error| (m, log scale)")
    axis.set_title("Ablation study: peak spacing error, mean with 95% CI (n=5)")
    path = out / "fig3_ablations.png"
    figure.savefig(path)
    plt.close(figure)
    return path


def figure_cutin(plt, out: Path, force: bool) -> Optional[Path]:
    """Gap and behaviour mode through a cut-in."""
    data_dir = _CACHE / "cutin"
    if force or not data_dir.exists():
        _run([
            "scripts/run_phase5.py", "--offline", "--quiet",
            "--config", "configs/scenarios/phase5_cutin.yaml",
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
            "scripts/run_phase3.py", "--offline", "--quiet",
            "--config", "configs/scenarios/phase3_v2v_loss.yaml",
            "--outage", "40", "70",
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
    ("string stability (headline result)", figure_string_stability),
    ("ACC vs CACC disturbance propagation", figure_acc_vs_cacc),
    ("ablation summary", figure_ablations),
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
