# Cooperative Truck Platooning in CARLA

This project implements a platoon with one leader and up to four follower
vehicles. Each follower controls its distance and steering relative to the
vehicle ahead. The system includes radar and LiDAR perception, simulated vehicle-to-vehicle
(V2V) communication, Cooperative Adaptive Cruise Control (CACC), Pure Pursuit
steering, tactical behaviour, and an independent safety controller.

The project can run against CARLA or against the included offline vehicle model.
Offline results and live CARLA results are reported separately.

## Main features

- constant-distance and constant-time-headway spacing policies
- PID longitudinal control with anti-windup and jerk limiting
- CACC predecessor-acceleration feedforward
- Pure Pursuit path tracking
- selectable radar or LiDAR target association and Kalman filtering
- latency, jitter, burst loss, and outages in the V2V channel
- radar/V2V state fusion
- cut-in, communication-loss, and emergency-braking behaviour
- TTC-based safety overrides
- CSV telemetry, event logs, and reproducible configuration files

The processing order for each simulation tick is:

```text
sensors -> V2V -> estimation -> planning -> control
        -> actuator mapping -> safety check -> telemetry
```

See [docs/REPORT.md](docs/REPORT.md) for the design and results.

## Requirements

- Python 3.10 or later
- `numpy >= 1.24`
- `pyyaml >= 6.0`
- `matplotlib >= 3.7` for figures
- CARLA with a matching Python client for live runs

Live acceptance testing was performed with CARLA 0.9.16 on Town04. The code was
also designed for CARLA 0.9.15.

## Setup

```bash
python -m venv .venv
```

Activate the environment:

```bash
# Windows
.venv\Scripts\activate

# Linux
source .venv/bin/activate
```

Install the project:

```bash
pip install -e .
pip install -e ".[analysis]"   # optional: figures
```

The scripts also add `src/` to the Python path, so installation is not required
if NumPy and PyYAML are already available.

## Running the project

Start CARLA before a live run. Then check the connection and spawn geometry:

```bash
python scripts/run_phase0_smoke.py
```

Common scenarios:

```bash
python scripts/run_phase1.py
python scripts/run_phase1.py --config configs/scenarios/phase1_leader_step.yaml
python scripts/run_phase2.py
python scripts/run_phase2.py --config configs/scenarios/phase2_lidar_steady_cruise.yaml
python scripts/run_phase3.py --config configs/scenarios/phase3_v2v_loss.yaml --outage 40 55
python scripts/run_phase4.py
python scripts/run_phase5.py --config configs/scenarios/phase5_cutin.yaml
python scripts/run_phase5.py --config configs/scenarios/phase5_emergency_brake.yaml
python scripts/run_fuel_proxy.py
```

Add `--offline` to run with the in-memory model instead of CARLA. For example:

```bash
python scripts/run_phase1.py --offline
```

Useful diagnostics:

```bash
python scripts/diagnose_spawn.py --scan
python scripts/diagnose_full.py
python scripts/diagnose_run.py
```

Configuration starts in `configs/default.yaml`. Scenario files override only
the values they need. A command-line override uses a dotted key:

```bash
python scripts/run_phase1.py --set spacing.time_headway_s=0.8
```

## Tests and reproduction

```bash
python tests/run_tests.py
python scripts/verify_all.py
python scripts/run_live_acceptance.py   # CARLA must already be running
```

`run_live_acceptance.py` is the complete live campaign. It runs the component
suite, every scenario configuration, the fuel proxy and every Phase 6 ablation,
then writes one Markdown report, one JSON report and a separate log for each
case under `runs/live_acceptance_<timestamp>/`. Its default one repetition per
ablation is functional coverage; use `--ablation-repetitions 5` when collecting
report-quality confidence intervals. Use `--list` to inspect the campaign or
`--only phase0` to validate a newly started server quickly.

The current offline baseline is 391 passing tests and 35 reproduced verification
claims. Full commands, expected output, seeds, and live-CARLA notes are in
[docs/REPRODUCE.md](docs/REPRODUCE.md).

The compact-gap follow-up is documented in
[docs/COMPACT_GAP_STUDY.md](docs/COMPACT_GAP_STUDY.md). A 15.2 m candidate
passed nominal following and V2V loss but failed the live cut-in safety case,
so the validated 21.3 m default was retained.

Each run writes:

```text
runs/<timestamp>_<scenario>_<config-hash>/
  config.yaml
  metadata.json
  telemetry.csv
  events.jsonl
  run.log
```

The saved configuration and metadata record the seed, software versions, and
resolved parameters used for the run.

## Result summary

The controlled offline Phase 4 experiment covers 80 km/h, a 0.6 s headway, four
followers, and 0.0667-0.25 Hz leader excitation.

| Measurement | Result |
|---|---:|
| ACC worst adjacent-pair spacing-error gain | 1.074 |
| CACC worst adjacent-pair spacing-error gain | 0.993 |
| CACC worst comfort jerk | 0.71 m/s³ |
| CACC feedforward gain | 0.58 |

A gain above 1 means a disturbance grows between adjacent vehicles. The offline
experiment therefore finds ACC string-unstable and CACC string-stable over the
tested band.

Live CARLA acceptance runs pass for infrastructure, steady cruise, fused
radar/V2V, V2V loss, cut-in, and emergency braking. Both radar and LiDAR maintain
100% target association in the recorded steady-cruise runs, although each misses
the 1.0 m/s³ comfort-jerk target. The live Phase 4 frequency-response run is not a
valid string-stability measurement: Town04 introduces a large interchange
disturbance and the vehicles spend too much time at actuator saturation. Its
measured gains (1.241 for ACC and 1.480 for CACC) are retained as failed
experimental-validity results, not presented as proof of controller stability.

## Assignment choices and limitations

The assignment's 30 m constant-distance policy is implemented in
`configs/scenarios/brief_constant_distance_30m.yaml`. It performed poorly under
a leader speed change, so the main controller uses constant time headway. Both
results are reported.

The assignment requested LiDAR perception. A selectable LiDAR follower path is
implemented in `phase2_lidar_steady_cruise.yaml`; radar remains the main fused
configuration because it measures range rate directly. The live comparison and
its limitations are reported rather than treating the two sensors as equivalent.

Other limitations are:

- the valid Phase 4 frequency sweep is an offline result at one speed and headway;
- a valid live sweep needs a long, straight route and less than 1% actuator
  saturation;
- the stored actuator coefficients were fitted to the offline model; live runs
  use online adaptation, and a CARLA-specific fit is still needed;
- ego pose and the lateral breadcrumb path use simulator state;
- the V2V model does not include radio interference, congestion, or security;
- only a scripted cut-in vehicle is used; general surrounding traffic is not
  evaluated;
- CARLA has no validated drafting or fuel-flow model, so fuel efficiency is
  evaluated only as the proposal's throttle/speed-variation proxy.

## Repository layout

```text
configs/             default and scenario configuration
docs/REPORT.md       design, experiments, results, and limitations
docs/REPRODUCE.md    reproduction instructions
docs/development/    short notes from each implementation phase
scripts/             scenario, analysis, calibration, and diagnostic tools
src/platoon/         project source code
tests/               unit and integration tests
```
