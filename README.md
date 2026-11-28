# Cooperative Truck Platooning in CARLA

**Author:** Bracha Kirschner

**Repository:** [github.com/BrachaKirschner/carla-platooning](https://github.com/BrachaKirschner/carla-platooning)

This project simulates a platoon of trucks in CARLA. One truck leads and up
to four followers use radar measurements and simulated vehicle-to-vehicle (V2V) messages.
LiDAR is also implemented as an alternative sensor.

The main goal is to compare Adaptive Cruise Control (ACC) with Cooperative
Adaptive Cruise Control (CACC). The project also tests V2V loss, emergency
braking, a cut-in vehicle, and platoon formation and disengagement.

## Main parts

- PID and CACC speed and gap control
- radar and LiDAR sensing
- simulated V2V delay, packet loss, and outages
- Pure Pursuit steering
- safety braking based on time to collision
- CSV telemetry for reviewing each run

The normal spacing rule is:

```text
desired gap = 8 m + 0.60 s * speed
```

At 80 km/h this gives a gap of about 21.3 m.

## Setup

Requirements:

- Python 3.10 or later
- NumPy and PyYAML
- Matplotlib for figures
- CARLA 0.9.16 with a matching Python client for live simulation

Create an environment:

```text
python -m venv .venv
```

Activate it on Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

Or on Linux and macOS:

```bash
source .venv/bin/activate
```

Then install the project with its analysis and test dependencies:

```text
python -m pip install -e ".[analysis,dev]"
```

For live simulation, install the CARLA Python wheel supplied with the CARLA
distribution. The wheel must match both the simulator version and the active
Python version:

```text
python -m pip install <path-to-carla-wheel>
```

## Running the experiments and reproducing results

The three main commands are:

```powershell
python tests/run_tests.py
python scripts/demo_platoon.py --quick
python scripts/reproduce_results.py
```

The first command runs the offline test suite.
The other two require a running CARLA server.

### Live CARLA experiments

Start CARLA in Town04 before running the live experiments. From the CARLA
installation directory, use one of the following commands.

Windows:

```bat
CarlaUE4.exe /Game/Carla/Maps/Town04
```

Linux:

```bash
./CarlaUE4.sh /Game/Carla/Maps/Town04
```

For better performance on computers with limited graphics capabilities,
the following launch options can be added:

```text
-quality-level=Low -resX=640 -resY=480 -windowed -nosound
```

Check the connection, then run the short demonstration:

```powershell
python scripts/check_carla_setup.py
python scripts/demo_platoon.py --quick
```

The demonstration shows normal following, a leader speed change, and a V2V
blackout. Individual scenarios can be run with:

```powershell
python scripts/run_gap_control.py
python scripts/run_sensor_experiments.py
python scripts/run_v2v_experiments.py --config configs/scenarios/v2v_outage.yaml
python scripts/run_acc_cacc_comparison.py
python scripts/run_safety_scenarios.py --config configs/scenarios/cutin.yaml
python scripts/run_safety_scenarios.py --config configs/scenarios/emergency_braking.yaml
```

To run the full live experiment suite:

```powershell
python scripts/reproduce_results.py
```

This runs the existing experiment scripts in sequence and prints a summary. It
stops if the initial connection check fails, but otherwise continues so that
all failures appear in the final results. The CARLA client and server versions
must match, and only one client should control the synchronous world.

The setup check reports timing performance against the 50 ms real-time budget.
Timing overruns produce a warning by default. Use `--strict-realtime` with either
`check_carla_setup.py` or `reproduce_results.py` to enforce the budget.

### Offline experiments

The offline model does not require CARLA. Run the automated tests with:

```powershell
python tests/run_tests.py
```

The test suite contains 208 unit and offline integration tests covering the main components of the system.
Run the main experiments offline with:

```powershell
python scripts/run_gap_control.py --offline
python scripts/run_sensor_experiments.py --offline
python scripts/run_v2v_experiments.py --offline
python scripts/run_acc_cacc_comparison.py --offline
python scripts/run_safety_scenarios.py --offline
```

### Additional experiments

The following commands run additional experiments using the offline model:

```powershell
python scripts/compare_gaps.py --offline --quick
python scripts/run_fuel_proxy.py --offline
python scripts/run_ablations.py --offline
python scripts/sweep_string_stability.py --offline
```

The string-stability sweep evaluates the effect of different feedforward gains.

To compare the normal and compact gaps in CARLA:

```powershell
python scripts/compare_gaps.py --quick
```

To calibrate the vehicle's actuator model:

```powershell
python scripts/calibrate_throttle.py
```

To regenerate the report figures:

```powershell
python scripts/make_figures.py
```

### Generated output

Each experiment creates a folder under `runs/` containing:

```text
config.yaml
metadata.json
telemetry.csv
events.jsonl
run.log
```

These files are generated automatically. The saved configuration
can be used to repeat a particular experiment.

### Common problems

- If CARLA cannot be imported, install the matching client wheel or use
  `--offline`.
- If spawning fails, stop other CARLA clients and restart the simulator.
- If a run hangs or skips frames, make sure only one client is connected.
- If figure generation fails, install the optional packages with
  `pip install -e ".[analysis]"`.

## Results

In the tested disturbance case, CACC reduced spacing-error oscillations compared
with ACC. The V2V-loss, cut-in, and emergency braking scenarios completed without
a collision under the normal spacing policy.

An optional compact gap was also compared during steady driving, a gentle speed
disturbance, and a V2V blackout. It is not treated as validated for cut-in or
emergency-braking safety, so the project keeps the normal spacing policy. The
comparison is described in the main report.

These results apply only to the tested CARLA map, vehicle, speeds, and
controller settings.

## Documentation

The design, experiments, results, and limitations are described in
[docs/REPORT.md](docs/REPORT.md).

## Project structure

```text
configs/       controller and scenario settings
docs/          report and figures
scripts/       demos and experiment runners
src/platoon/   project source code
tests/         unit and integration tests
calibration/   Vehicle calibration data
```
