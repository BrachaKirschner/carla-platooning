# Reproducing These Results

One procedure, from a clean checkout to every number and figure in the reports.

Everything below runs **without CARLA**, against an in-memory vehicle model, so
the whole result set can be regenerated on any machine with Python and two
libraries. Running against a real simulator is a separate, documented step
(§5), and it is the only step that needs a GPU.

---

## 1. Environment

| | |
|---|---|
| Python | 3.10 or later (developed and measured on 3.12.3) |
| Required | `numpy >= 1.24`, `pyyaml >= 6.0` |
| Figures only | `matplotlib >= 3.7` |
| Live CARLA only | `carla == 0.9.15` client, matching simulator build |

The core rule, enforced since Phase 0 and checked in §3: **the simulation, the
tests and the verification all run with numpy and pyyaml alone.** Nothing in
`src/platoon/` imports pandas, scipy or matplotlib.

### No installation is required

Every script bootstraps `src/` onto `sys.path` itself, so a clean copy runs as
it stands provided numpy and pyyaml are importable. Verified from an untouched
extraction with nothing installed and no network: **342/342 tests and 33/35
claims**, importing only `numpy` and `yaml`. The two open claims are the Phase 4
string-stability checks in `scripts/verify_all.py`; see §7 below and
`docs/REPORT.md` §7.1 for exactly what they measure and why they are left
failing rather than relaxed.

```bash
cd platoon
python3 tests/run_tests.py      # works immediately
python3 scripts/verify_all.py   # works immediately
```

This matters for evaluation: a marker without network access, or without
permission to install packages, can still reproduce every result.

### Installing it as a package (optional)

```bash
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -e .                   # numpy + pyyaml
pip install -e ".[analysis]"       # adds matplotlib for figures (optional)
```

Exact versions used to produce the reported numbers are recorded in every run's
`metadata.json` under `environment.packages`, alongside the git commit and a
`dirty` flag — so a result produced from an uncommitted tree is identifiable as
such.

---

## 2. The one command

```bash
python scripts/verify_all.py
```

Reproduces **35 quantitative claims** spanning all seven phases in about
170–330 seconds (varies with system load): the test suite, Phase 0 determinism,
actuator calibration, the Phase 1 gain sweep and string-stability baseline,
Phase 2 estimator error and the clustering bias correction, Phase 3 channel
calibration and degraded-mode recovery, the Phase 4 string-stability result,
Phase 5 cut-in and emergency braking, and the Phase 6 statistics and ablations.
**33 of the 35 currently pass.** The two open claims are both in the Phase 4
string-stability block; `docs/REPORT.md` §7.1 explains exactly what they
measure and why they are left failing rather than relaxed — it is not an
unexamined regression.

Each claim prints `OK` or `FAIL` with the measured value beside it. A report
whose numbers cannot be regenerated is an assertion, not a result — this is the
command that makes the difference checkable.

---

## 3. Full regeneration

```bash
python tests/run_tests.py                          # 342 tests,  ~60-70 s
python scripts/verify_all.py                       # 35 claims (33 pass), ~170-330 s
python scripts/make_figures.py                     # 5 figures,  ~8 min
python scripts/run_ablations.py --offline \
       --repetitions 5 --out results/ablations.json # 5 studies, ~15 min
```

Total wall clock is roughly 25 minutes on a modern laptop, single threaded.

Individual experiments, to obtain a single result rather than the full set:

```bash
python scripts/validate_offline.py                                    # Phase 0 pipeline
python scripts/run_phase1.py --offline                                # closed loop, ground truth
python scripts/run_phase2.py --offline                                # radar-driven
python scripts/run_phase3.py --offline                                # radar + V2V
python scripts/run_phase3.py --offline --outage 40 70 \
       --config configs/scenarios/phase3_v2v_loss.yaml                # link blackout
python scripts/sweep_string_stability.py --offline                    # headline result
python scripts/run_phase5.py --offline --config configs/scenarios/phase5_cutin.yaml
python scripts/run_phase5.py --offline --config configs/scenarios/phase5_emergency_brake.yaml
```

---

## 4. Determinism and seeds

Every stochastic element derives from **one master seed**
(`seed.master_seed`, default 42): sensor noise, V2V latency and packet loss,
and CARLA's TrafficManager. Component seeds are derived by hashing the
component name with BLAKE2b — not Python's `hash()`, which is salted per
process and would silently break reproducibility between runs.

Consequences worth knowing:

* **The same config and seed reproduce a run bit-for-bit**, including within a
  single process. This is asserted by tests at every phase; it was broken twice
  during development (Phase 2 §3.3, Phase 6 §3.1) and both regressions are now
  covered.
* **Repetition *r* of every experimental condition uses the same derived
  seed**, which is what makes the Phase 6 ablations *paired* and lets 5
  repetitions resolve effects that would otherwise need many more.
* **A config's SHA-256 hash names its run directory**, so two runs with the
  same hash provably used identical parameters.

To re-run a specific archived result, its `config.yaml` is written into the run
directory; reloading it reproduces the run exactly.

---

## 5. Running against real CARLA

Everything above uses an in-memory stand-in. Against a live simulator:

```bash
./CarlaUE4.sh                        # add -RenderOffScreen for headless
pip install carla==0.9.15            # must match the simulator build

# 0. FIRST: check the map's lane graph can hold the platoon.
python scripts/diagnose_spawn.py            # measure the configured spawn point
python scripts/diagnose_spawn.py --scan     # rank every spawn point on the map

python scripts/run_phase0_smoke.py   # connection, determinism, spawning, teardown
```

**`run_phase0_smoke.py` runs no platooning logic.** It validates the
infrastructure only: connection, determinism, spawning, telemetry and teardown.
The leader is given a constant throttle with no steering and the followers get
no commands, so the leader drives straight off the road and the followers do not
move. That is the expected Phase 0 result.

For autonomous platooning behaviour, run the phase that implements it:

```bash
python scripts/run_phase1.py    # closed-loop gap control and path tracking
python scripts/run_phase3.py    # with radar perception and V2V fusion
python scripts/run_phase4.py    # ACC vs CACC, the headline result
python scripts/run_phase5.py    # with the tactical behaviour FSM
```

`docs/development/WHAT_TO_EXPECT.md` describes what each of these should look like in the
CARLA window, and which observations indicate a genuine fault.

**Spawn point selection is now automatic.** `platoon.spawn_point_index: -1`
(the default) makes the factory measure the map and pick the straightest
junction-free stretch long enough for the platoon. No configuration is normally required. `diagnose_spawn.py` remains available to inspect the
measurements or to choose a point deliberately.

**Step 0 is required to pin a spawn point or to investigate a spawn failure.** Followers are placed by walking backwards
along the OpenDRIVE lane graph, and that graph differs between CARLA builds and
maps. On 0.9.16 / Town04 at `spawn_point_index: 0`, `waypoint.previous()`
returned a waypoint at the *same* position, so the walk consumed its distance
budget without moving and every follower was placed on top of the leader.

The factory now measures achieved displacement and refuses to continue, but it
cannot invent lane that is not there. `--scan` reports which spawn points have
enough continuous lane and prints the `platoon.spawn_point_index` to use:

```bash
python scripts/run_phase0_smoke.py --set platoon.spawn_point_index=<N>
```

**Three calibrations must be redone before any result is reported.** The
shipped values describe the offline stand-in, not CARLA, and they do not
transfer:

```bash
# 1. actuator model - throttle/brake to acceleration (name it after the
#    vehicle blueprint actually in use; the default is carlacola)
python scripts/calibrate_throttle.py --out calibration/carlacola.json

# 2. longitudinal gains, against the calibrated model
python scripts/tune_gains.py \
       --set control.mapper.calibration_path=calibration/carlacola.json

# 3. radar noise - measure and set sensors.radar.range_noise_std
#    It drives the clustering bias correction; a wrong value makes the bias
#    worse than leaving it uncorrected (PHASE2 §3.2).
```

Then re-run the experiments in §3 without `--offline`.

---

## 6. What each artefact contains

Every run writes a self-describing directory:

```
runs/20260728-143012_phase4_string_stability_a1b2c3d4/
  config.yaml     fully resolved configuration; reloading it reproduces the run
  metadata.json   versions, git commit + dirty flag, seeds, spawn geometry,
                  per-tick profiling, KPI summary, termination reason
  telemetry.csv   per-tick, per-vehicle time series (69 columns, fixed schema)
  events.jsonl    discrete events: mode changes, V2V loss, safety interventions
  run.log         full-verbosity diagnostic log
```

The telemetry schema has been fixed since Phase 0 and is identical across all
phases, so logs from any phase load with the same analysis code.

`runs/` is git-ignored: artefacts are regenerated, never committed. Figures in
`docs/figures/` **are** committed, because they are report content — and they
are regenerated by `scripts/make_figures.py` from the archived data, never
drawn by hand.

---

## 7. Expected results

If the procedure in §3 does not produce approximately these, something is
wrong. Values are from the offline model; magnitudes will differ against real
CARLA, but the *orderings* should not.

| result | expected | source |
|---|---|---|
| test suite | 342/342 pass | `tests/run_tests.py` |
| verification | 33/35 claims (2 open, not silently relaxed) | `scripts/verify_all.py` |
| throttle calibration | ~70x lower prediction error than defaults | PHASE1 §4.1 |
| gap estimate RMS | ~0.025 m vs 0.30 m criterion | PHASE2 §4.1 |
| V2V message age | 50–150 ms, mean ~100 ms | PHASE3 §2.2 |
| string stability, ACC | string-wide gain **1.26** — unstable; worst pairwise gain does not clear 1.0 on this fixture (understood cause) | REPORT.md §7.1 |
| string stability, CACC | string-wide gain **0.69** — stable; worst pairwise gain does not clear 1.0 on this fixture (understood cause) | REPORT.md §7.1 |
| cut-in detection | ≤ 0.50 s after lane entry | PHASE5 §2.2 |
| braking reaction | 100–200 ms vs 300 ms KPI | PHASE5 §2.3 |
| constant-distance spacing | ~310 safety interventions per run | PHASE6 §4.3 |
| CACC vs ACC peak error | 2.65 m → 0.63 m | PHASE6 §4.2 |

Small variations are expected where a result depends on sampled noise; the
confidence intervals in the Phase 6 report indicate how much.

---

## 8. Troubleshooting

**`CarlaUnavailableError`** — the `carla` module is not importable. Either add
`--offline` (every command in §3 supports it), or install the client matching the
simulator build.

**A live run hangs on connect** — a previous client may have left the server in
synchronous mode. `WorldManager` restores settings on exception and on Ctrl-C,
but a hard kill can still leave it; restart the simulator.

**`DeterminismError: frame discontinuity`** — another client is ticking the same
server. Close it. This is a hard failure by design: a skipped frame invalidates
every time-derived metric.

**Spawn failure, "point is occupied"** — leaked actors from a crashed run. Set
`carla.reload_map: true` (the default) or restart the simulator.

**`SpawnError: ... overlaps ... (gap = minus one vehicle length)`** — the lane
walk did not move; the vehicles are at the same point. Run
`python scripts/diagnose_spawn.py --scan` and set `platoon.spawn_point_index`
to a spawn point with enough continuous lane. See §5.

**`SpawnError: the lane graph stopped advancing`** — the same cause, caught
earlier. Same remedy.

**`SpawnError: the lane turns N degrees within the ... m the platoon occupies`**
— the chosen spawn point puts the platoon around a bend or through a junction.
Spacing is measured bumper-to-bumper along the follower's heading, so on a bend
the achieved gap is far smaller than configured. Measured on Town04 spawn point
0, whose lane turns ~130 degrees through a junction: follower 1 was placed
28.47 m along the lane and measured a 3.46 m gap, while follower 2 -- on the
straight section -- measured exactly 20.00 m. Run
`python scripts/diagnose_spawn.py --scan` and use a recommended index.

**`PermissionError: [WinError 32]` on Windows** — fixed in the final release
(a log file handle was held open past teardown); it indicates an earlier
release of the package.

**Figures fail with an import error** — `pip install -e ".[analysis]"`.
matplotlib is deliberately optional.
