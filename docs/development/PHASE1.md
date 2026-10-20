# Phase 1 — Closed-Loop Longitudinal and Lateral Control

**Status: complete and validated.** 162 automated tests pass. All three Phase 1
scenarios meet every exit criterion. Control runs on ground-truth state; sensing
and V2V arrive in Phases 2–3.

> **Note on figures in this report.** Counts and measurements are as of the
> completion of this phase. Later phases add tests and can shift measured
> values; `README.md` and `scripts/verify_all.py` carry the current totals,
> and every claim here remains reproducible by the scripts it cites.

---

## 1. Scope

| Deliverable | Module |
|---|---|
| Spacing policy | `control/spacing.py` — constant time headway + constant distance |
| Longitudinal control | `control/longitudinal.py` — PID with speed governor, anti-windup, jerk limiting |
| Actuator inversion | `control/mapper.py` — calibrated nonlinear model + residual inner loop |
| Path sources | `control/path.py` — predecessor trail, map lane centreline |
| Lateral control | `control/lateral.py` — Pure Pursuit, rear-axle referenced |
| Decision | `control/planner.py` — fixed-mode planner (Phase 6 control condition) |
| Safety | `control/safety.py` — TTC governor + passthrough baseline |
| Estimation | `estimation/ground_truth.py` — behind the `StateEstimator` interface |
| Leader behaviour | `scenarios/leader_profile.py` — constant/step/sine/brake/ramp |
| Composition | `agents/` — per-vehicle agents and the platoon pipeline |
| Tooling | `scripts/run_phase1.py`, `calibrate_throttle.py`, `tune_gains.py` |

---

## 2. Decisions and rationale

### 2.1 Controllers return acceleration, not pedal positions

The control law is expressed in m/s², so it is comparable across vehicles,
analysable for string stability, and independent of CARLA's actuator
nonlinearity. All of that nonlinearity is confined to `ControlMapper`.

### 2.2 The exact constant-time-headway error derivative

With `e = d − (d₀ + h·v_ego)` the true derivative is
`ė = range_rate − h·a_ego`. The second term is what the headway policy
contributes as damping; dropping it — as most tutorial implementations do —
produces a controller that hunts. Measured directly in
`test_headway_correction_uses_the_exact_error_derivative`.

### 2.3 The speed governor is not optional

An ACC takes `min(gap-control, speed-control)`. Without it the follower
accelerates without limit whenever the gap is large.

### 2.4 Range rate is computed analytically, not by differencing

Differencing successive gap measurements would inject a one-tick delay and
quantisation noise into the damping term — the term that would then need
de-tuning to hide it. The ground-truth estimator projects the relative velocity
onto the ego heading instead.

### 2.5 No V2V feedforward in Phase 1

`kff = 0`. Ground-truth predecessor acceleration is *available*, and is
deliberately not used: a baseline built on information the real system will not
have would be unachievable in practice and would understate what the CACC
feedforward contributes in Phase 4.

### 2.6 Ground truth flows through the estimator interface

Phase 1 could have read vehicle state directly. Routing it through
`StateEstimator` means Phase 2 swaps in real sensing without touching a single
controller, and ground truth remains available afterwards as the reference for
measuring estimator error.

### 2.7 The leader is scripted, not autopiloted

Reproducible experiments need a leader whose velocity trajectory is identical
across repetitions and conditions. CARLA's TrafficManager offers no such
guarantee.

---

## 3. Defects found and fixed

Each was found by inspecting telemetry, not by guessing.

**1. Circular import (latent since Phase 0).** Phase 1's import order exposed a
cycle created by eager `__init__.py` re-exports: importing the dependency-free
`carla_api` leaf forced the whole simulation package to load, which imported
`vehicles`, which imported `carla_api` again. The module-level graph was already
a DAG — the cycle existed only in the package initialisers. Fixed by converting
all ten to PEP 562 lazy re-exports, which removes the class of problem entirely
and makes single-module imports cheap.

**2. `RelativeState` rejected an infinite gap.** The leader has no predecessor.
Rather than weaken the validation, `+inf` is now explicitly meaningful ("no
target", and from Phase 2 "beyond sensor range"), while NaN and `−inf` remain
rejected. `RelativeState.no_target()` and `.has_target` make the intent
explicit.

**3. The speed governor saturated at the leader's own speed.** With the
follower's set speed equal to the platoon cruise speed, gap control had zero
authority in the closing direction, leaving a permanent **0.279 m** offset that
looked exactly like integrator failure. A follower's set speed is a *road*
limit, not the leader's speed. Adding `platoon.follower_speed_margin_kmh`
(default 10) took steady-state error to **−0.010 m**.

**4. KPIs were contaminated by the spawn transient.** Peak jerk read 14.40 m/s³
at t = 1.2 s versus 0.045 m/s³ once settled. KPIs are now accumulated over an
analysis window (`experiment.kpi_settle_s`); telemetry still records every tick,
and safety interventions are still counted over the whole run.

**5. The leader stepped its own acceleration discontinuously.** A 20 km/h speed
step became a 3.3 m/s² step in acceleration — **110.8 m/s³** of jerk and a
5.54 m/s² overshoot. The follower error that resulted measured an unrealisable
input, not the controller. `leader.max_jerk` now rate-limits the leader's
demand; the `brake` profile is exempt by design.

**6. Peak acceleration and deceleration were conflated.** They answer to
different limits (comfort versus braking authority). A single `|a|` criterion
failed a follower that was braking perfectly legally. Now tracked separately,
with the project KPI (`|a| < 2 m/s²`) checked independently of the controller's
own configured limits.

**7. The mapper injected jerk at the throttle/brake crossover.** Two causes,
both mine. The dead-band pinned realised acceleration at the coast value and
produced a step on exit; and the inner-loop correction was applied in *pedal*
units, so the throttle jumped to the correction value just above the crossover
while the brake was still zero. Fixed by moving the correction into
**acceleration units** — it now adjusts the demand, which the inverse map
converts — and by defaulting the dead-band to **zero**, since the inverse map is
already continuous there (both pedals pass through exactly 0). Peak jerk fell
from **6.31 to 0.72 m/s³**.

**8. Nested `includes:` were not resolved recursively.** A scenario hierarchy
(`leader_step` → `steady_cruise` → `default`) needs it. Now recursive, with
paths relative to the including file and circular-include detection
(verified: `a.yaml -> b.yaml -> a.yaml`).

**9. The longitudinal model was physically wrong.** `a_open` was defined as
*net* full-throttle acceleration, so resistance was never subtracted: full
throttle accelerated the vehicle at every speed and it had **no top speed**,
reaching 53 m/s during calibration. Corrected to
`a(u,v) = a_coast(v) + u·tractive_max(v)`, which gives a real top speed
(28.1 m/s = 101 km/h for the default coefficients) and — critically — makes the
coefficients identifiable from a sweep.

**10. The calibration fit was fragile.** Time-sampled data over-weights high
speeds (only 5.1 % of samples fell below the true torque/power crossover), and
the heuristic split search was defeated by the objective's non-smoothness at the
crossover. Fixed with uniform speed binning and a coarse-to-fine 2-D grid search.

**11. The string-stability excitation was over-driven.** An 8 km/h / 10 s
sinusoid demands 1.40 m/s² of peak acceleration — 93 % of the comfort budget —
leaving nothing to correct spacing error with. Followers saturated and fell
progressively behind, producing a 108 m spacing error that *looked* like violent
string instability but was actuator saturation. The schema now rejects any
excitation demanding more than 60 % of `max_accel`, with a message explaining
what would otherwise be measured.

---

## 4. Calibration and tuning

### 4.1 `scripts/calibrate_throttle.py`

Sweeps coast-down, full throttle across the speed range, and several brake
levels; fits the five coefficients; validates on held-out intermediate throttle
levels.

| coefficient | default | fitted | true (offline model) |
|---|---|---|---|
| `a_max_0` | 2.2000 | **2.8010** | 2.80 |
| `specific_power` | 17.6000 | **24.1839** | 24.00 |
| `roll_c0` | 0.1500 | **0.2000** | 0.20 |
| `drag_c2` | 0.000600 | **0.000800** | 0.00080 |
| `brake_authority` | 6.0000 | **7.0075** | 7.00 |

Held-out RMS prediction error: **0.0029 m/s²** fitted versus 0.2066 m/s² with
the defaults — a **71.7×** improvement.

### 4.2 `scripts/tune_gains.py`

Sweeps gains and screens each set against every KPI, reporting the trade-off
rather than a single trace. Selected rows (leader step, calibrated model):

| kp | kd | peak err (m) | peak jerk | peak decel | attenuation |
|---|---|---|---|---|---|
| 0.45 | 0.60 | 2.732 | 0.64 | 1.57 | 1.002 |
| 0.45 | 1.40 | 1.979 | 0.64 | 1.63 | 0.915 |
| **0.60** | **1.40** | **1.791** | **0.64** | **1.69** | **0.886** |
| 0.80 | 1.40 | 1.630 | 1.02 ✗ | 1.79 | 0.839 |

The shipped default `kd = 0.60` was measurably under-damped at h = 0.6 s.
Defaults updated to **kp 0.60, ki 0.02, kd 1.40**.

> **These gains were fitted against the offline vehicle model.** They must be
> re-derived with the same script against the CARLA build used for reported
> results. Gains do not transfer between vehicle models.

---

## 5. Validation

### 5.1 Test suite — 162 tests

| File | Tests | Covers |
|---|---|---|
| `test_types.py` | 19 | Types, TTC, no-target sentinel, NaN rejection |
| `test_geometry.py` | 10 | Gap definition, CARLA handedness |
| `test_config.py` | 27 | Typing, physical constraints, includes, hashing |
| `test_infrastructure.py` | 14 | Seeding, determinism guards, profiling |
| `test_telemetry.py` | 16 | Schema, streaming writes, crash recovery |
| `test_simulation_integration.py` | 19 | Phase 0 lifecycle |
| `test_control.py` | 43 | Spacing, PID, mapper, path, Pure Pursuit, governor |
| `test_phase1_integration.py` | 14 | Closed-loop convergence, KPIs, determinism |

Notable: the model inverse round-trips exactly; the pedal map is verified
continuous at the crossover; Pure Pursuit is checked against the analytic
steering angle on a rear-axle-referenced geometry; anti-windup is verified to
bound the integral under 200 ticks of saturation; and closed-loop runs are
verified bit-reproducible — a stronger check than Phase 0's, because feedback
amplifies any non-determinism.

### 5.2 Reproducing these numbers

```bash
python scripts/verify_all.py        # ~20 s, no simulator required
```

Regenerates every quantitative claim below and prints it next to the value it
just measured. A report that cannot be regenerated is an assertion, not a
result. Current status: **10/10 claims reproduced**.

### 5.3 Scenario results (offline model, calibrated, tuned gains)

**Steady cruise — 8/8 criteria**

| follower | mean err | \|err\| mean | \|err\| peak | min gap | peak jerk |
|---|---|---|---|---|---|
| 1 | −0.011 | 0.011 | 0.027 | 21.31 | 0.00 |
| 2 | −0.011 | 0.011 | 0.033 | 21.30 | 0.00 |

**Leader step 80 → 60 km/h — 8/8 criteria**

| follower | mean err | \|err\| peak | min gap | min TTC | peak decel | peak jerk |
|---|---|---|---|---|---|---|
| 1 | −0.099 | 1.784 | 16.71 | 11.18 | 1.69 | 0.64 |
| 2 | −0.090 | 1.571 | 16.61 | 13.97 | 1.42 | 0.62 |

**Sinusoidal excitation, 4 vehicles — 8/8 criteria**

| follower | \|err\| mean | \|err\| peak | error gain vs. predecessor |
|---|---|---|---|
| 1 | 0.305 | 0.517 | — |
| 2 | 0.322 | 0.541 | 1.046 |
| 3 | 0.339 | 0.575 | 1.063 |

### 5.4 The headline Phase 1 finding

**The spacing error grows monotonically down the string under sinusoidal
excitation — an error gain of ≈ 1.05 per vehicle.** The platoon is mildly
string *unstable*.

This is the expected and correct result, not a failure. At h = 0.6 s with no
communication, a follower can only react to a disturbance after it has already
appeared in its own gap measurement, and that lag is what amplifies the
disturbance along the string. It is precisely the deficiency the CACC
acceleration feedforward exists to remove, and it establishes the quantitative
baseline that Phase 4 will be measured against.

Note also that the *step* scenario showed attenuation of 0.886 — below 1 — while
the sinusoid shows amplification. String stability is frequency dependent, and a
step's peak-error ratio is not the error gain. This is exactly why the
sinusoidal frequency sweep, not a step, is the authoritative measurement in
Phase 6.

---

## 6. Known limitations

- **Real CARLA remains untested.** All validation is against the in-memory fake.
  `scripts/run_phase1.py` without `--offline` closes that gap on your machine.
- **Gains and calibration coefficients are offline-model values.** Re-derive
  both before reporting results.
- **The fake's dynamics are a kinematic bicycle model** with a nonlinear
  longitudinal response, deliberately mismatched from the mapper defaults so the
  calibration test is not tautological. It is not a substitute for CARLA physics.
- **Lateral control is only exercised on a straight lane offline.** Pure Pursuit
  is unit-tested against analytic geometry, but curve tracking needs a real map.
- **The safety governor's TTC uses the first-order (constant closing rate) form.**
  The constant-deceleration variant lands with the full monitor in Phase 4.

---

## 7. Phase 2 plan

**Goal:** replace ground truth with real perception, and measure the error that
introduces.

| Component | Module |
|---|---|
| Radar wrapper | `sensors/radar.py` — primary gap and range-rate source |
| LiDAR wrapper | `sensors/lidar.py` — secondary, cut-in detection |
| GNSS / IMU | `sensors/gnss.py`, `sensors/imu.py` |
| Target association | `estimation/association.py` — which return is the predecessor |
| Sensor estimator | `estimation/sensor_estimator.py` — behind `StateEstimator` |

The hard part is **association**: radar returns include guard rails, overhead
signs and adjacent-lane vehicles, and picking the wrong one puts the controller
in a closed loop around the wrong target. Ground truth stays available purely as
the reference for scoring the estimate — the `gap_truth` and
`gap_estimate_error` telemetry columns already exist for exactly this.

**Exit criteria:** gap estimate RMS error < 0.3 m against ground truth in steady
cruise; correct predecessor association > 99 % of ticks; and the Phase 1 KPIs
retained when the controller is driven by the estimate instead of truth.
