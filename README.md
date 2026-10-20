# Safe and Stable Cooperative Truck Platooning in CARLA

Real-time follower control for a highway truck platoon in CARLA. One leader and
one to four followers maintain a safe longitudinal gap using radar perception,
simulated vehicle-to-vehicle (V2V) communication, PID distance control and Pure
Pursuit path tracking, with an independent safety layer.

The subject of the project is the **follower** logic: gap regulation, state
estimation, disturbance response, and the conditions under which the platoon
degrades or aborts.

---

## 1. Implemented features

| Capability | Module |
|---|---|
| Synchronous CARLA session, deterministic ticking, teardown on error | `simulation/` |
| Platoon spawning with lane-following geometry and physics matching | `simulation/vehicle_factory.py` |
| PID longitudinal distance control (desired acceleration output) | `control/longitudinal.py` |
| CACC: PID plus predecessor-acceleration feedforward | `control/cacc.py` |
| Pure Pursuit lateral control on a predecessor breadcrumb path | `control/lateral.py`, `control/path.py` |
| Acceleration-to-pedal inverse model with online correction | `control/mapper.py` |
| Radar perception: clutter rejection, target association, Kalman gap filter | `sensors/`, `estimation/` |
| Simulated V2V: latency, jitter, bursty loss, scripted outage | `comms/` |
| Radar and V2V fusion with explicit time alignment | `estimation/fusion.py` |
| Degraded-mode fallback and recovery on communication loss | `control/planner.py` |
| Tactical behaviour state machine | `control/fsm.py` |
| Independent safety layer with constant-deceleration TTC | `control/safety.py` |
| Per-tick telemetry, run metadata, event log | `telemetry/` |
| String-stability measurement and statistical analysis | `analysis/` |

## 2. Architecture

Data flows in one direction through each simulation tick:

```
CARLA world tick
  → sensor polling            (radar, IMU, GNSS)
  → V2V transmit and receive  (latency, loss, staleness)
  → state estimation          (association, filtering, fusion)
  → behaviour planning        (target gap, target speed, mode)
  → longitudinal control      (PID or CACC → desired acceleration)
  → lateral control           (Pure Pursuit → steering)
  → actuator mapping          (acceleration → throttle and brake)
  → safety layer              (may override)
  → CARLA vehicle command
  → telemetry
```

Each stage is defined by a `typing.Protocol` in `core/interfaces.py`, so the
estimator, planner, controller and safety layer are selected by configuration
rather than by code changes. This is what makes the comparative studies in §7
possible: each arm differs by exactly one configuration value.

## 3. Requirements

| | |
|---|---|
| Python | 3.10 or later |
| Required packages | `numpy >= 1.24`, `pyyaml >= 6.0` |
| Analysis and figures | `matplotlib >= 3.7` (optional) |
| CARLA | 0.9.15 client and matching simulator; also exercised against 0.9.16 |

The simulation, test suite and verification run with numpy and pyyaml alone. No
module under `src/platoon/` imports pandas, scipy or matplotlib.

## 4. Installation

```bash
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -e .                   # numpy and pyyaml
pip install -e ".[analysis]"       # optional, for figures
```

Installation is not required: the scripts add `src/` to the path themselves, so
a clean copy runs given numpy and pyyaml.

## 5. Running

Start the simulator:

```bash
./CarlaUE4.sh                      # add -RenderOffScreen for headless
```

Verify connection, spawning and teardown before running a scenario:

```bash
python scripts/run_phase0_smoke.py
```

Scenarios:

```bash
python scripts/run_phase1.py                                              # steady cruise
python scripts/run_phase1.py --config configs/scenarios/phase1_leader_step.yaml
python scripts/run_phase1.py --config configs/scenarios/brief_constant_distance_30m.yaml  # required 30 m policy
python scripts/run_phase3.py --config configs/scenarios/phase3_v2v_loss.yaml --outage 40 70
python scripts/run_phase4.py                                              # ACC compared with CACC
python scripts/run_phase5.py --config configs/scenarios/phase5_cutin.yaml
python scripts/run_phase5.py --config configs/scenarios/phase5_emergency_brake.yaml
```

Every script accepts `--offline`, which substitutes an in-memory vehicle model
for CARLA. Offline runs support development and unit testing; results obtained
that way are not CARLA results and are labelled as such wherever they appear.

Diagnostics:

```bash
python scripts/diagnose_spawn.py --scan     # spawn points with sufficient lane
python scripts/diagnose_full.py             # instrument every stage of one run
python scripts/diagnose_run.py              # analyse an archived run
```

## 6. Configuration

`configs/default.yaml` holds every parameter with its units and rationale.
Scenarios in `configs/scenarios/` inherit from it through an `includes:` chain
and override only what they change. Any value can also be overridden per run:

```bash
python scripts/run_phase1.py --set spacing.time_headway_s=0.8
```

Configuration is validated before a run starts: unknown keys are rejected with a
suggestion, physical quantities are range-checked, and cross-section consistency
is enforced — for example, an estimator requiring V2V will not start with
communication disabled. Each run directory is named after a SHA-256 hash of its
resolved configuration.

## 7. Experiments

| Scenario | Configuration | Measures |
|---|---|---|
| Steady cruise | `phase1_steady_cruise` | gap regulation at constant speed |
| Leader speed step | `phase1_leader_step` | disturbance tracking |
| **Required 30 m spacing policy** | `brief_constant_distance_30m` | the project brief's nominal policy under a leader speed step; a required experiment, retained as the control condition §10 compares against |
| Sinusoidal excitation | `phase1_sine`, `phase4_string_stability` | disturbance propagation along the platoon |
| V2V outage | `phase3_v2v_loss` | fallback to sensor-only operation and recovery |
| Cut-in | `phase5_cutin` | re-association and gap opening |
| Emergency braking | `phase5_emergency_brake` | reaction time, minimum gap, time to collision |

Comparative studies (`scripts/run_ablations.py`) isolate each component's
contribution by reverting exactly one configuration axis: perception source,
feedforward gain, spacing policy, tactical planner, and safety layer. Conditions
share random seeds, so comparisons are paired; results are reported as means
with 95% confidence intervals.

## 8. Output

Each run writes a self-describing directory:

```
runs/<timestamp>_<scenario>_<config-hash>/
  config.yaml     fully resolved configuration
  metadata.json   versions, git commit, seeds, spawn geometry, KPI summary
  telemetry.csv   per-tick, per-vehicle time series (fixed schema)
  events.jsonl    mode changes, communication loss, safety interventions
  run.log         diagnostic log
```

The telemetry schema is identical across scenarios, so any run loads with the
same analysis code. Ground-truth quantities are logged in separate columns from
estimated quantities and are used only for scoring, never for control.

## 9. Testing

```bash
python tests/run_tests.py          # unit and integration tests
python scripts/verify_all.py       # regenerates the reported quantitative claims
```

The test suite runs against an in-memory CARLA substitute and needs no
simulator. It covers the control laws, estimator, communication model, safety
layer and configuration validation, and includes regression tests for defects
found during development.

## 10. Limitations

- Controller gains, the actuator model and the radar noise figure were fitted
  against the offline vehicle model. They must be re-derived for the target
  simulator with `scripts/calibrate_throttle.py` and `scripts/tune_gains.py`
  before results are reported as CARLA measurements.
- The brief specifies LiDAR for follower perception; this implementation uses
  radar. GNSS is acquired and logged but does not contribute to the state
  estimate. `docs/REPORT.md` §3 gives the reasoning and its consequences.
- The 30 m constant-distance policy named in the brief is implemented and run
  as a required experiment (`configs/scenarios/brief_constant_distance_30m.yaml`).
  It is not the *default* for the project's own controller-design work: measured
  under an identical disturbance (`docs/REPORT.md` §3), it is string-unstable
  for a multi-follower platoon, so constant time headway is used instead for
  every scenario beyond the required experiment. Both policies remain selectable
  and are compared directly in `docs/REPORT.md` §3.
- String stability is measured at a single operating point (80 km/h, 0.6 s
  headway, four followers). The headway and feedforward trade-off surface is not
  mapped.
- The offline test fixture's road is a closed loop (~3.36 km circumference), and
  the string-stability measurement needs a window (≥8 excitation periods,
  130–150 s) longer than one lap at cruise speed. The worst single pairwise
  gain is therefore not currently clean on this fixture; `docs/REPORT.md` §7.1
  has the full account, including the string-wide (geometric-mean) measure that
  is unaffected and still shows the expected ACC-unstable, CACC-stable result.
- The communication model is first order: Gaussian latency and a two-state burst
  loss process. Distance-dependent path loss, interference and congestion are
  not represented.
- Comparative studies vary one factor at a time; interactions are not measured.
- V2V messages are not authenticated. A spoofed message would be accepted,
  although a grossly inconsistent position is detected by the fusion
  cross-check.
- CARLA's vehicle physics has been observed, on this development machine, to be
  substantially degraded on some server sessions and not others under
  identical code and settings -- a truck under constant throttle accelerated
  normally in one session and plateaued at under 0.1 m/s in the next. The
  cause was not isolated to a specific setting, map, or launch flag; it is
  suspected to be a GPU/driver-level rendering fallback rather than a defect
  in this project. `scripts/run_phase0_smoke.py` now aborts within seconds
  with an explicit diagnosis (`RunAbortedError`) if the leader cannot reach
  1 m/s under sustained throttle, rather than letting a degraded session run
  to completion and report misleading telemetry. If a run aborts this way,
  restart the CARLA server before retrying.

## 11. Project structure

```
├── configs/            base configuration and scenario overlays
├── docs/
│   ├── REPORT.md       project report: design, methodology, results
│   ├── REPRODUCE.md    environment, seeds and reproduction procedure
│   ├── figures/        figures, regenerated by scripts/make_figures.py
│   └── development/    engineering records kept during implementation
├── scripts/            scenario runners, calibration, analysis, diagnostics
├── src/platoon/
│   ├── core/           data contracts and interfaces
│   ├── config/         typed schema and loader
│   ├── simulation/     CARLA lifecycle, spawning, clock
│   ├── sensors/        radar, IMU, GNSS, collision
│   ├── comms/          simulated V2V channel and transmission
│   ├── estimation/     association, filtering, fusion
│   ├── control/        spacing, longitudinal, lateral, mapper, FSM, safety
│   ├── agents/         leader and follower agents, platoon pipeline
│   ├── analysis/       KPIs, string stability, statistics
│   └── telemetry/      logging and run artefacts
└── tests/              unit and integration tests with a CARLA substitute
```
