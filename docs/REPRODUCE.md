# Reproducing the Results

This guide separates offline experiments from live CARLA runs. The complete
verification command uses the offline model and does not require CARLA.

## Environment

| Component | Requirement |
|---|---|
| Python | 3.10 or later |
| required packages | `numpy >= 1.24`, `pyyaml >= 6.0` |
| figures | `matplotlib >= 3.7` |
| live simulation | CARLA client matching the server |

Create an environment and install the project:

```bash
python -m venv .venv
```

```bash
# Windows
.venv\Scripts\activate

# Linux
source .venv/bin/activate
```

```bash
pip install -e .
pip install -e ".[analysis]"   # optional
```

Installation is optional if NumPy and PyYAML are already available because the
scripts add `src/` to `sys.path`.

## Complete offline verification

Run:

```bash
python scripts/verify_all.py
```

This runs the test suite and reproduces 35 quantitative claims from Phases 0-6.
On the current baseline the expected totals are:

| Check | Expected |
|---|---:|
| automated tests | 391/391 |
| verification claims | 35/35 |

Runtime depends on the machine and is normally several minutes.

The main individual commands are:

```bash
python tests/run_tests.py
python scripts/run_phase0_smoke.py --offline
python scripts/calibrate_throttle.py --offline
python scripts/run_phase1.py --offline
python scripts/run_phase2.py --offline
python scripts/run_phase2.py --offline --config configs/scenarios/phase2_lidar_steady_cruise.yaml
python scripts/run_phase3.py --offline
python scripts/run_phase4.py --offline
python scripts/run_phase5.py --offline
python scripts/run_fuel_proxy.py --offline
python scripts/run_ablations.py --offline --repetitions 5
python scripts/make_figures.py
```

Scenario examples:

```bash
python scripts/run_phase1.py --offline --config configs/scenarios/phase1_leader_step.yaml
python scripts/run_phase1.py --offline --config configs/scenarios/brief_constant_distance_30m.yaml
python scripts/run_phase3.py --offline --config configs/scenarios/phase3_v2v_loss.yaml --outage 40 55
python scripts/run_phase5.py --offline --config configs/scenarios/phase5_cutin.yaml
python scripts/run_phase5.py --offline --config configs/scenarios/phase5_emergency_brake.yaml
python scripts/run_fuel_proxy.py --offline --set simulation.max_ticks=620
```

## Expected offline measurements

Small differences are possible for sampled quantities, but the current baseline
is approximately:

| Measurement | Expected result |
|---|---:|
| actuator calibration improvement | 129.4 times lower prediction error |
| worst radar gap RMSE | 0.0115 m |
| V2V message age | 50-150 ms, mean about 100 ms |
| ACC worst pairwise string gain | 1.074 |
| CACC worst pairwise string gain | 0.993 |
| CACC worst comfort jerk | 0.71 m/s³ |
| radar perception cost in steady cruise | mean absolute gap error 0.0072 m to 0.0495 m |
| constant-distance to time-headway interventions | 274.4 to 3.8 per run |
| ACC to CACC peak gap error | 65.90 m to 13.04 m |

The Phase 4 result applies to the controlled offline experiment described in
[REPORT.md](REPORT.md), not to the invalid Town04 live frequency-response run.

## Seeds and saved output

All random components use seeds derived from `seeds.master` and a stable
component name. Repetition `r` uses the same derived seed for every condition
in a paired comparison.

Each run directory contains:

```text
config.yaml     resolved configuration
metadata.json   versions, commit, seeds, termination, and KPI summary
telemetry.csv   per-tick vehicle data
events.jsonl    mode changes, outages, and safety events
run.log         diagnostic log
```

The configuration hash in the directory name identifies the resolved parameter
set. Use the saved `config.yaml` when reproducing one archived run.

## Live CARLA runs

Start CARLA first. Use a Python client with the same major and minor version as
the server.

The complete live acceptance campaign is one command:

```bash
python scripts/run_live_acceptance.py
```

It checks the client/server connection, runs all unit and component tests, then
runs every scenario file through its owning phase script. It also runs the fuel
proxy and all five ablation studies. Each command has its own log and the final
summary is written to `runs/live_acceptance_<timestamp>/REPORT.md` and
`report.json`. The suite forces Town04, uses the validated spawn points, enables
CARLA no-rendering mode, and reloads the map between simulations.

Some retained experiments are labelled `evidence`. A normal exit code 1 from
one of these becomes `FINDING`, not a pass: this preserves failed baselines and
invalid experiments such as the Town04 string-stability run without making a
known research limitation look like an infrastructure failure. Configuration
errors, crashes and timeouts always fail the campaign. Required acceptance
cases must pass.

Useful variants are:

```bash
python scripts/run_live_acceptance.py --list
python scripts/run_live_acceptance.py --only phase0
python scripts/run_live_acceptance.py --ablation-repetitions 5
python scripts/run_live_acceptance.py --start-at p3_fusion
```

The default ablation repetition count is one so every component and condition
is exercised once. Five repetitions are needed before treating the ablation
confidence intervals as report-quality evidence. The full campaign is long on
a CPU-only laptop; the per-case progress messages and logs distinguish normal
runtime from a stalled server.

Check the map and infrastructure before running a scenario:

```bash
python scripts/diagnose_spawn.py --scan
python scripts/run_phase0_smoke.py
```

The default `platoon.spawn_point_index: -1` searches for a lane section with
enough space behind the leader for spawning and enough usable road ahead for the
scenario. A manually selected spawn point may be suitable for placement but too
short for a full run.

Run the live acceptance scenarios:

```bash
python scripts/diagnose_full.py
python scripts/run_phase2.py --config configs/scenarios/phase2_lidar_steady_cruise.yaml
python scripts/run_phase3.py
python scripts/run_phase3.py --outage 18 25 --set simulation.max_ticks=650
python scripts/run_phase5.py
python scripts/run_phase5.py --config configs/scenarios/phase5_cutin.yaml
python scripts/run_phase5.py --config configs/scenarios/phase5_emergency_brake.yaml
python scripts/run_fuel_proxy.py --set simulation.max_ticks=620
```

Run the ACC/CACC comparison with:

```bash
python scripts/run_phase4.py
```

A Phase 4 result is reportable only when every frequency passes the input-gain
and saturation checks printed by the script. Town04 did not meet those
conditions in the recorded live run.

For another CARLA build or vehicle, repeat the actuator calibration:

```bash
python scripts/calibrate_throttle.py --out calibration/carlacola.json
python scripts/tune_gains.py --set control.mapper.calibration_path=calibration/carlacola.json
```

Set `control.mapper.calibration_path` only if the calibration reports improved
held-out error. The radar noise parameters should also be measured again because
they affect the cluster bias correction and Kalman filter.

## Diagnosing a failed live run

Use:

```bash
python scripts/diagnose_run.py
python scripts/diagnose_full.py
```

`diagnose_run.py` examines saved telemetry. `diagnose_full.py` checks world
stepping, leader motion, gap measurement, setpoint, control output, actuation,
lateral tracking, and safety intervention in causal order.

Common problems:

- **CARLA cannot be imported:** install the client matching the server, or add
  `--offline`.
- **Connection hangs or frames skip:** close other CARLA clients and restart the
  server. Only one client should tick a synchronous world.
- **Spawn is occupied:** restart CARLA or keep `carla.reload_map: true`.
- **Lane walk or bend error:** use `diagnose_spawn.py --scan` or return to
  automatic spawn selection.
- **Phase 0 reports a low-throttle stall:** restart CARLA. This hardware-specific
  server state was observed during testing, and continuing would invalidate the
  experiment.
- **Figures cannot import Matplotlib:** install `.[analysis]`.

## Recorded live baseline

The current live acceptance artifacts are listed in
[REPORT.md](REPORT.md#56-live-carla-acceptance-results). They were produced with
CARLA 0.9.16 on Town04. Phase 0, Phase 1 steady cruise, Phase 3 steady cruise,
cut-in, emergency braking, and the normal Phase 5 FSM scenario pass their
criteria.

The archived live Phase 4 runs fail the experiment's validity checks because of
route disturbances and actuator saturation. They should not be quoted as valid
string-stability measurements.

The fuel script uses the leader as an identically modelled, non-following
reference and compares it with all followers over the same dynamic run. Its
throttle variance, speed variance, and positive tractive-effort values are
relative control-effort proxies. They are not litres of fuel and do not model
aerodynamic drafting.
