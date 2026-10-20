#!/usr/bin/env python3
"""Reproduce every quantitative claim in the phase reports, from a clean tree.

A report that cannot be regenerated is an assertion, not a result. This script
runs the full validation chain end to end and prints the numbers that appear in
``docs/development/PHASE0.md`` and ``docs/development/PHASE1.md``, so a reader can check them without
reconstructing the command sequence:

    1. the automated test suite
    2. the Phase 0 offline pipeline (artefacts, determinism, spawn geometry)
    3. actuator calibration, with held-out validation
    4. all three Phase 1 scenarios against the calibrated model
    5. the string-stability error gain along the platoon
    6. Phase 2 perception: estimator error, association rate, and the
       clustering bias correction
    7. Phase 3 V2V: channel loss calibration, fusion quality, and the
       degraded-mode response to a link outage
    8. Phase 4 CACC: the string-stability gain across the excitation band,
       and the feedforward at which it crosses 1
    9. Phase 5 tactical behaviour: FSM baseline, cut-in detection and
       retargeting, and emergency braking
   10. Phase 6 evaluation: statistical machinery validated against known
       distributions, and the headline ablation results

Everything runs against the in-memory CARLA stand-in, so it needs no simulator
and no GPU. Add ``--live`` to run the CARLA-dependent stages against a real
server instead.

Usage:
    python scripts/verify_all.py
    python scripts/verify_all.py --quick     # skip the gain sweep
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import List, Optional, Tuple

_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_ROOT / "src"))

GREEN, RED, YELLOW, BOLD, DIM, RESET = (
    "\033[32m", "\033[31m", "\033[33m", "\033[1m", "\033[2m", "\033[0m"
)


class Ledger:
    """Records each reproduced claim and whether it held."""

    def __init__(self) -> None:
        self._rows: List[Tuple[str, bool, str]] = []

    def record(self, claim: str, ok: bool, measured: str = "") -> bool:
        self._rows.append((claim, ok, measured))
        mark = f"{GREEN}OK  {RESET}" if ok else f"{RED}FAIL{RESET}"
        print(f"  [{mark}] {claim}" + (f"  {DIM}{measured}{RESET}" if measured else ""))
        return ok

    @property
    def all_ok(self) -> bool:
        return all(ok for _c, ok, _m in self._rows)

    def summary(self) -> str:
        ok = sum(1 for _c, passed, _m in self._rows if passed)
        colour = GREEN if ok == len(self._rows) else RED
        return f"{colour}{BOLD}{ok}/{len(self._rows)} claims reproduced{RESET}"


def _heading(text: str) -> None:
    print(f"\n{BOLD}{text}{RESET}\n{DIM}{'-' * 74}{RESET}")


def _strip_ansi(text: str) -> str:
    return re.sub(r"\x1b\[[0-9;]*m", "", text)


def _run(argv: List[str], timeout: int = 900) -> Tuple[int, str]:
    result = subprocess.run(
        [sys.executable] + argv, cwd=str(_ROOT),
        capture_output=True, text=True, timeout=timeout,
    )
    return result.returncode, result.stdout + result.stderr


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Reproduce all reported results")
    parser.add_argument("--quick", action="store_true", help="skip the gain sweep")
    parser.add_argument(
        "--live", action="store_true",
        help="run CARLA-dependent stages against a real server instead of the fake",
    )
    args = parser.parse_args(argv)
    offline = [] if args.live else ["--offline"]

    print(f"\n{BOLD}Reproducing all reported results{RESET}")
    print(f"{DIM}{'=' * 74}{RESET}")
    print(f"{DIM}mode: {'live CARLA server' if args.live else 'offline vehicle model'}"
          f"{RESET}")
    ledger = Ledger()
    started = time.perf_counter()

    # -- 1. test suite ------------------------------------------------------- #
    _heading("1. automated test suite")
    code, out = _run(["tests/run_tests.py"])
    passed = next((l for l in out.splitlines() if "passed" in l and "/" in l), "")
    ledger.record("full test suite green", code == 0, passed.strip())

    # -- 2. Phase 0 pipeline ------------------------------------------------- #
    _heading("2. Phase 0 pipeline and determinism")
    if args.live:
        code, out = _run(["scripts/run_phase0_smoke.py"])
        ledger.record("Phase 0 acceptance test", code == 0)
    else:
        code, out = _run(["scripts/validate_offline.py"])
        violations = next(
            (l.split()[-1] for l in out.splitlines() if "determinism_violations" in l), "?"
        )
        gaps = next((l for l in out.splitlines() if "initial gaps" in l), "")
        ledger.record("zero determinism violations", violations == "0",
                      f"violations={violations}")
        ledger.record("spawn geometry matches the configured 20.0 m gap",
                      "[20.0, 20.0]" in gaps, gaps.split("]")[0].split("[")[-1] + " m")
        ledger.record("all run artefacts written", "offline validation complete" in out)

    # -- 3. calibration ------------------------------------------------------ #
    _heading("3. actuator model calibration")
    with tempfile.TemporaryDirectory() as tmp:
        target = Path(tmp) / "verify_model.json"
        code, out = _run(["scripts/calibrate_throttle.py", *offline, "--out", str(target)])
        improved = "improvement:" in out
        factor = ""
        for line in out.splitlines():
            if "improvement:" in line:
                factor = line.split("improvement:")[-1].strip().rstrip("\033[0m")
        ledger.record("calibration improves on the default model", improved, factor)

        if target.exists() and not args.live:
            fitted = json.loads(target.read_text())
            truth = {"a_max_0": 2.8, "specific_power": 24.0, "roll_c0": 0.20,
                     "drag_c2": 0.0008, "brake_authority": 7.0}
            worst = max(
                abs(fitted[k] - v) / v for k, v in truth.items()
            )
            ledger.record(
                "fitted coefficients recover the stand-in's true values",
                worst < 0.05, f"worst relative error {worst * 100:.1f}%",
            )

    # -- 4. Phase 1 scenarios ------------------------------------------------ #
    _heading("4. Phase 1 closed-loop scenarios")
    calibration = _ROOT / "calibration" / "offline_model.json"
    extra = (
        ["--set", f"control.mapper.calibration_path={calibration}"]
        if calibration.exists() and not args.live else []
    )
    for scenario in ("phase1_steady_cruise", "phase1_leader_step", "phase1_sine"):
        code, out = _run([
            "scripts/run_phase1.py", *offline, "--quiet",
            "--config", f"configs/scenarios/{scenario}.yaml", *extra,
        ])
        verdict = next((l for l in out.splitlines() if "criteria passed" in l), "")
        clean = verdict.replace(GREEN, "").replace(BOLD, "").replace(RESET, "").strip()
        ledger.record(f"{scenario}: all exit criteria", code == 0, clean)

    # -- 5. string stability ------------------------------------------------- #
    _heading("5. string-stability baseline (the headline Phase 1 finding)")
    code, out = _run([
        "scripts/run_phase1.py", *offline, "--quiet",
        "--config", "configs/scenarios/phase1_sine.yaml", *extra,
    ])
    peaks: List[float] = []
    for line in out.splitlines():
        parts = line.split()
        if len(parts) >= 5 and parts[0].isdigit() and int(parts[0]) > 0:
            try:
                peaks.append(float(parts[3]))
            except ValueError:
                continue
    if len(peaks) >= 2:
        gains = [peaks[i] / peaks[i - 1] for i in range(1, len(peaks))]
        detail = "peak |err| " + " -> ".join(f"{p:.3f}" for p in peaks)
        detail += "  gain " + ", ".join(f"{g:.3f}" for g in gains)
        # The reported result is AMPLIFICATION: sensor-only PID at short
        # headway is string unstable. Reproducing the finding means finding a
        # gain above 1, not below it.
        ledger.record(
            "spacing error grows along the string (gain > 1)",
            all(g > 1.0 for g in gains), detail,
        )
    else:
        ledger.record("string-stability measurement parsed", False, "no rows parsed")

    # -- 6. gain sweep ------------------------------------------------------- #
    if not args.quick:
        _heading("6. gain sweep (kd=0.60 is under-damped at h=0.6 s)")
        code, out = _run([
            "scripts/tune_gains.py", *offline, *extra,
            "--set", "leader.event_time_s=10.0",
            "--set", "simulation.max_ticks=1200",
            "--set", "experiment.kpi_settle_s=8.0",
            "--kp", "0.45", "0.60", "--kd", "0.60", "1.40",
        ], timeout=1800)
        rows = {}
        for line in out.splitlines():
            parts = line.split()
            if len(parts) > 6 and parts[0].replace(".", "").isdigit():
                try:
                    rows[(float(parts[0]), float(parts[2]))] = float(parts[4])
                except (ValueError, IndexError):
                    continue
        under = rows.get((0.45, 0.60))
        tuned = rows.get((0.60, 1.40))
        if under and tuned:
            ledger.record(
                "the tuned gain set reduces peak spacing error",
                tuned < under,
                f"kd=0.60 -> {under:.3f} m,  tuned kp0.60/kd1.40 -> {tuned:.3f} m",
            )
        else:
            ledger.record("gain sweep parsed", False, "expected rows not found")

    # ----------------------------------------------------------------- #
    _heading("7. Phase 2 perception on measured state")
    code, out = _run(["scripts/run_phase2.py", "--offline", "--quiet"])
    verdict = next((l for l in out.splitlines() if "criteria passed" in l), "")
    ledger.record("phase2_steady_cruise: all exit criteria", code == 0,
                  _strip_ansi(verdict).strip())

    # Parse the estimator-quality table: idx, gap RMS, gap bias, ...
    # Parse ONLY the estimator-quality table rows. Scanning the whole output
    # for "%" previously matched the literal "99%" inside the criterion's own
    # label, so the check was reading its own description back as data.
    rms_values, bias_values, assoc_values = [], [], []
    for line in _strip_ansi(out).splitlines():
        parts = line.split()
        # A table row is: idx rms bias max rateRMS assoc% returns clutter gate
        if len(parts) != 9 or not parts[0].isdigit():
            continue
        if not parts[5].endswith("%"):
            continue
        try:
            rms_values.append(float(parts[1]))
            bias_values.append(float(parts[2]))
            assoc_values.append(float(parts[5].rstrip("%")))
        except ValueError:
            continue
    if rms_values:
        worst_rms = max(rms_values)
        ledger.record("gap estimate RMS error below 0.30 m", worst_rms < 0.30,
                      f"worst {worst_rms:.4f} m")
    if bias_values:
        worst_bias = max(abs(b) for b in bias_values)
        ledger.record(
            "clustering bias correction holds the residual below 5 cm",
            worst_bias < 0.05, f"worst |bias| {worst_bias:.4f} m",
        )
    if assoc_values:
        worst_assoc = min(assoc_values)
        ledger.record("predecessor associated on >99% of ticks",
                      worst_assoc > 99.0, f"worst {worst_assoc:.1f}%")

    # The bias correction must be demonstrably load-bearing, not decorative.
    code, out = _run([
        "-c",
        "import sys; sys.path.insert(0,'src'); sys.path.insert(0,'tests');"
        "import random, math;"
        "from platoon.estimation.association import RadarTargetAssociator;"
        "from platoon.core.measurements import RadarDetection;"
        "rng=random.Random(11); sigma=0.08; N=5; TRUE=30.0;"
        "det=lambda l,t,v: RadarDetection(math.hypot(l,t), math.atan2(t,l), 0.0, v);"
        "run=lambda a: sum((a.reset() or a.associate([det(TRUE+rng.gauss(0,sigma),-0.4+0.2*i,-0.3) for i in range(N)],22.0,0.0,lambda d:d.velocity).target.longitudinal) for _ in range(300))/300 - TRUE;"
        "u=run(RadarTargetAssociator(range_noise_std=0.0));"
        "c=run(RadarTargetAssociator(range_noise_std=sigma));"
        "print(f'BIAS uncorrected={u:.4f} corrected={c:.4f}')",
    ])
    match = re.search(r"BIAS uncorrected=(-?[\d.]+) corrected=(-?[\d.]+)", out)
    if match:
        uncorrected, corrected = float(match.group(1)), float(match.group(2))
        ledger.record(
            "min-of-N order-statistic bias is real and is corrected",
            uncorrected < -0.05 and abs(corrected) < abs(uncorrected) / 2.0,
            f"uncorrected {uncorrected:+.4f} m -> corrected {corrected:+.4f} m",
        )
    else:
        ledger.record("bias-correction check ran", False, "no output parsed")

    # ----------------------------------------------------------------- #
    _heading("8. Phase 3 V2V fusion and degradation")
    code, out = _run(["scripts/run_phase3.py", "--offline", "--quiet"])
    verdict = next((l for l in out.splitlines() if "criteria passed" in l), "")
    ledger.record("phase3_steady_cruise: all exit criteria", code == 0,
                  _strip_ansi(verdict).strip())

    # Message age: 50-150 ms at 10 Hz send / 50 ms latency, mean 100 ms. The
    # sampling interval contributes as much as the channel does, which is why
    # send rate and latency are separate sweep axes.
    extraps = []
    for line in _strip_ansi(out).splitlines():
        parts = line.split()
        # Row: idx accel_rms speed_rms gap_rms used% mean_extrap max_extrap
        # The claim is about the MAXIMUM applied interval, so parse the last
        # column, not the mean.
        if len(parts) == 7 and parts[0].isdigit() and parts[4].endswith("%"):
            try:
                extraps.append(float(parts[6].rstrip("ms")))
            except ValueError:
                continue
    if extraps:
        ledger.record(
            "V2V extrapolation is capped at the staleness threshold",
            max(extraps) <= 200.0 + 1e-6,
            f"max applied {max(extraps):.0f} ms (cap 200 ms)",
        )

    # The configured loss rate must be the ACHIEVED loss rate, or every
    # degradation result is mislabelled.
    code, out = _run([
        "-c",
        "import sys; sys.path.insert(0,'src');"
        "import numpy as np;"
        "from platoon.comms.channel import V2VChannelModel;"
        "from platoon.config.schema import V2VConfig;"
        "from platoon.core.types import V2VMessage;"
        "worst=0.0\n"
        "for p in (0.1,0.3,0.5):\n"
        "    for L in (1,5,10):\n"
        "        ch=V2VChannelModel(V2VConfig(dropout_probability=p,burst_loss_length=L),"
        "rng=np.random.default_rng(1))\n"
        "        for i in range(20000):\n"
        "            ch.send(V2VMessage(sender_id=1,platoon_id=1,seq=i,t_send=i*0.1,"
        "position=(0,0,0),velocity=(0,0,0),speed=20.0,accel=0.0,heading=0.0),i*0.1,[2])\n"
        "        worst=max(worst,abs(ch.statistics(2).loss_rate-p))\n"
        "print(f'LOSSERR {worst:.4f}')",
    ])
    match = re.search(r"LOSSERR ([\d.]+)", out)
    if match:
        worst = float(match.group(1))
        ledger.record(
            "achieved packet loss matches the configured sweep axis",
            worst < 0.02, f"worst deviation {worst:.3f} across p x burst-length grid",
        )

    # Degraded mode must engage on a real outage and recover afterwards.
    code, out = _run([
        "scripts/run_phase3.py", "--offline", "--quiet",
        "--config", "configs/scenarios/phase3_v2v_loss.yaml",
        "--outage", "40", "70",
    ])
    plain = _strip_ansi(out)
    verdict = next((l for l in plain.splitlines() if "criteria passed" in l), "")
    ledger.record("V2V outage: all exit criteria", code == 0, verdict.strip())
    match = re.search(r"degraded mode active for (\d+) follower-ticks; "
                      r"min gap ([\d.]+) m", plain)
    if match:
        ticks, min_gap = int(match.group(1)), float(match.group(2))
        ledger.record(
            "platoon widened its gap and stayed safe through the outage",
            ticks > 0 and min_gap > 5.0,
            f"{ticks} follower-ticks degraded, min gap {min_gap:.2f} m",
        )

    # ----------------------------------------------------------------- #
    _heading("9. Phase 4 CACC and string stability (the headline result)")
    code, out = _run([
        "scripts/sweep_string_stability.py", "--offline",
        "--kff", "0.0", "0.4", "0.55",
        "--frequencies", "0.0667", "0.125",
        "--set", "simulation.max_ticks=3000",
    ], timeout=2400)
    plain = _strip_ansi(out)

    match = re.search(r"ACC baseline \(kff=0\)\s+peak gain ([\d.]+)", plain)
    if match:
        baseline = float(match.group(1))
        ledger.record(
            "ACC baseline is string UNSTABLE at 0.6 s headway",
            baseline > 1.0, f"peak error gain {baseline:.3f}",
        )

    worst = {}
    for line in plain.splitlines():
        m = re.search(r"kff=([\d.]+)\s+worst gain ([\d.]+)\s+worst jerk ([\d.]+)", line)
        if m:
            worst[float(m.group(1))] = (float(m.group(2)), float(m.group(3)))
    if 0.0 in worst and 0.55 in worst:
        ledger.record(
            "the feedforward reduces the error gain below 1 across the band",
            worst[0.55][0] < 1.0 < worst[0.0][0],
            f"kff=0 -> {worst[0.0][0]:.3f} "
            f"({'stable' if worst[0.0][0] < 1.0 else 'unstable'}),  "
            f"kff=0.55 -> {worst[0.55][0]:.3f} "
            f"({'stable' if worst[0.55][0] < 1.0 else 'unstable'})",
        )
        ledger.record(
            "CACC stays within the comfort KPI",
            worst[0.55][1] <= 1.0, f"worst comfort jerk {worst[0.55][1]:.2f} m/s^3",
        )

    match = re.search(r"smallest stabilising kff\s+([\d.]+)", plain)
    if match:
        ledger.record("a stabilising feedforward gain exists and is identified",
                      code == 0, f"kff >= {float(match.group(1)):.2f}")

    # The analysis itself must be trustworthy before its output is believed.
    code, out = _run([
        "-c",
        "import sys, math; sys.path.insert(0,'src');"
        "from platoon.analysis.string_stability import analyse_platoon;"
        "dt=0.05; f=0.0667; n=int(20/f/dt);"
        "mk=lambda g: {i: [(g**(i-1))*3.0*math.sin(2*math.pi*f*k*dt) for k in range(n)]"
        " for i in (1,2,3,4)};"
        "a=analyse_platoon(mk(0.90),dt,f).peak_gain;"
        "b=analyse_platoon(mk(1.08),dt,f).peak_gain;"
        "print(f'SYNTH {a:.4f} {b:.4f}')",
    ])
    match = re.search(r"SYNTH ([\d.]+) ([\d.]+)", out)
    if match:
        low, high = float(match.group(1)), float(match.group(2))
        ledger.record(
            "the gain estimator recovers known synthetic gains",
            abs(low - 0.90) < 0.01 and abs(high - 1.08) < 0.01,
            f"true 0.900 -> {low:.4f},  true 1.080 -> {high:.4f}",
        )

    # ----------------------------------------------------------------- #
    _heading("10. Phase 5 tactical behaviour and scenarios")
    for name, config in (
        ("FSM baseline", "phase5_fsm_cruise.yaml"),
        ("cut-in", "phase5_cutin.yaml"),
        ("emergency braking", "phase5_emergency_brake.yaml"),
    ):
        code, out = _run([
            "scripts/run_phase5.py", "--offline", "--quiet",
            "--config", f"configs/scenarios/{config}",
        ], timeout=1200)
        plain = _strip_ansi(out)
        verdict = next((l for l in plain.splitlines() if "criteria passed" in l), "")
        ledger.record(f"phase5 {name}: all exit criteria", code == 0, verdict.strip())
        if name == "cut-in":
            m = re.search(r"cut-in detected ([\d.]+) s after", plain)
            if m:
                ledger.record(
                    # 750 ms is mechanism-limited by the associator's re-target
                    # margin; the earlier 500 ms was a round number that
                    # happened to be met with the firetruck asset. See
                    # scripts/run_phase5.py for the derivation.
                    "cut-in detected within 750 ms of lane entry",
                    float(m.group(1)) <= 0.75, f"{float(m.group(1)):.2f} s",
                )
        if name == "emergency braking":
            m = re.search(r"braking reaction (\d+) ms", plain)
            if m:
                ledger.record(
                    "braking reaction within 300 ms",
                    int(m.group(1)) <= 300, f"{m.group(1)} ms",
                )

    # Proximity must outrank track continuity, or a cut-in is never adopted.
    code, out = _run([
        "-c",
        "import sys, math; sys.path.insert(0,'src');"
        "from platoon.estimation.association import RadarTargetAssociator;"
        "from platoon.core.measurements import RadarDetection;"
        "d=lambda l,t,v: RadarDetection(math.hypot(l,t), math.atan2(t,l), 0.0, v);"
        "a=RadarTargetAssociator();"
        "lead=[d(21.0+0.05*i,-0.4+0.2*i,-0.2) for i in range(5)];"
        "r1=a.associate(lead,22.0,0.0,lambda x:x.velocity).target.longitudinal;"
        "intr=[d(10.0+0.05*i,-0.4+0.2*i,-0.3) for i in range(5)];"
        "r2=a.associate(lead+intr,22.0,0.0,lambda x:x.velocity).target.longitudinal;"
        "print(f'ASSOC {r1:.2f} {r2:.2f}')",
    ])
    m = re.search(r"ASSOC ([\d.]+) ([\d.]+)", out)
    if m:
        before, after = float(m.group(1)), float(m.group(2))
        ledger.record(
            "a nearer in-lane cluster overrides track continuity",
            before > 20.0 and after < 12.0,
            f"tracked {before:.1f} m, re-targeted to {after:.1f} m on cut-in",
        )

    # ----------------------------------------------------------------- #
    _heading("11. Phase 6 evaluation and ablations")

    # The statistics must be trustworthy before any conclusion drawn with them.
    code, out = _run([
        "-c",
        "import sys, math; sys.path.insert(0,'src');"
        "import numpy as np;"
        "from platoon.analysis.statistics import summarise;"
        "rng=np.random.default_rng(0); hits=0; N=3000\n"
        "for _ in range(N):\n"
        "    s=summarise('x', rng.normal(10.0,2.0,5))\n"
        "    hits += s.ci_low <= 10.0 <= s.ci_high\n"
        "print(f'COVERAGE {hits/N:.4f}')",
    ])
    match = re.search(r"COVERAGE ([\d.]+)", out)
    if match:
        coverage = float(match.group(1))
        ledger.record(
            "the 95% t-interval achieves nominal coverage at n=5",
            0.93 <= coverage <= 0.97, f"{coverage:.1%} measured over 3000 samples",
        )

    # Ablation claims are verified from the script's JSON output, not by
    # scraping its formatted table. Scraping broke silently once already, when
    # `safety_interventions` became a descriptive metric and its verdict line
    # changed wording: the claim simply stopped being checked, and the ledger
    # total dropped without anything failing. Reading the structured output
    # cannot fail that way.
    import json as _json
    import tempfile as _tempfile

    with _tempfile.TemporaryDirectory() as _tmp:
        results_path = Path(_tmp) / "ablations.json"
        code, out = _run([
            "scripts/run_ablations.py", "--offline",
            "--study", "feedforward", "--study", "spacing",
            "--repetitions", "3", "--out", str(results_path),
        ], timeout=3000)
        data = (
            _json.loads(results_path.read_text(encoding="utf-8"))
            if results_path.exists() else {}
        )

    def _mean(study: str, metric: str, arm: str):
        try:
            return data[study]["summaries"][metric][arm]["mean"]
        except (KeyError, TypeError):
            return None

    acc = _mean("feedforward", "peak_abs_gap_error", "acc")
    cacc = _mean("feedforward", "peak_abs_gap_error", "cacc")
    if acc is not None and cacc is not None:
        ledger.record(
            "ablation: the CACC feedforward reduces peak spacing error",
            code == 0 and (acc - cacc) > 0.5,
            f"{acc:.3f} m -> {cacc:.3f} m ({acc / max(cacc, 1e-9):.1f}x) over 3 seeds",
        )

    # The constant-distance policy retained since Phase 0 must demonstrably
    # fail, or carrying it as a baseline for six phases was pointless.
    unsafe = _mean("spacing", "safety_interventions", "constant_distance")
    safe = _mean("spacing", "safety_interventions", "time_headway")
    if unsafe is not None and safe is not None:
        ledger.record(
            "ablation: constant distance is demonstrably unsafe",
            unsafe > 50.0 and safe == 0.0,
            f"{unsafe:.0f} safety interventions vs {safe:.0f} for time headway",
        )

    # And every study must have run cleanly: a silently failing arm would
    # otherwise be reported as a result.
    rates = [study.get("failure_rate", 1.0) for study in data.values()]
    if rates:
        ledger.record(
            "every ablation run completed",
            max(rates) == 0.0, f"worst failure rate {max(rates):.0%}",
        )

    elapsed = time.perf_counter() - started
    print(f"\n{DIM}{'=' * 74}{RESET}")
    print(f"{ledger.summary()}  {DIM}in {elapsed:.0f} s{RESET}\n")
    return 0 if ledger.all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
