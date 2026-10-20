# Phase 2 — Perception and State Estimation

**Status: complete and validated.** 186 automated tests pass; `verify_all.py`
reproduces 15/15 quantitative claims. The controller now runs on **measured**
state. Ground truth is retained solely as the reference against which the
estimate is scored, and as the Phase 6 control condition.

> **Note on figures in this report.** Counts and measurements are as of the
> completion of this phase. Later phases add tests and can shift measured
> values; `README.md` and `scripts/verify_all.py` carry the current totals,
> and every claim here remains reproducible by the scripts it cites.

---

## 1. Scope

| Deliverable | Module |
|---|---|
| Measurement types | `core/measurements.py` — plain-Python mirrors of the CARLA payloads |
| Sensor wrappers | `sensors/base.py`, `radar.py`, `imu.py`, `gnss.py`, `collision.py` |
| Sensor lifecycle | `sensors/factory.py` — attach, poll, report, destroy |
| Target association | `estimation/association.py` — four-stage filter chain |
| Sensor estimation | `estimation/sensor_estimator.py` — Kalman gap filter |
| Tooling | `scripts/run_phase2.py` — estimator error + control KPIs |

Two scenarios, `phase2_steady_cruise` and `phase2_leader_step`, are the Phase 1
scenarios with one line changed (`estimation.estimator: sensor`). Holding
everything else fixed is what makes the difference between the runs
attributable to perception alone.

---

## 2. Decisions and rationale

### 2.1 The estimator is a config switch, not a code change

`FollowerAgent` selects its estimator from `estimation.estimator`. No
controller, planner, mapper or safety module changed in this phase — the entire
Phase 1 control stack is byte-identical. That is the return on having routed
Phase 1's ground truth through the `StateEstimator` protocol instead of reading
vehicle state directly.

### 2.2 Association is a four-stage filter, in a specific order

A highway radar scan is roughly **89% clutter** in the offline model (measured:
~45 returns, ~5 from the predecessor). The stages are ordered cheapest-and-most-
discriminating first:

1. **Ground-speed clutter rejection.** A static object's radial velocity equals
   the ego's own speed; adding the ego speed back recovers each return's ground
   speed, and anything near zero is infrastructure. This uses the one quantity
   radar measures directly and precisely, and is far more robust than a range
   or intensity threshold.
2. **Curvature-aware lateral gating**, about the *predicted lane arc*
   reconstructed from yaw rate and speed — not about the sensor boresight.
3. **Clustering**, with an order-statistic bias correction (§3.1).
4. **Track continuity**, which stops the estimate flickering between the
   predecessor and an overtaking vehicle, and makes a cut-in detectable in
   Phase 5 as a *new track* rather than as a discontinuity in the old one.

### 2.3 The radar sign convention is measured, never configured

`carla.RadarDetection.velocity` is documented as velocity "towards the sensor",
which does not fix a sign, and the answer has differed between CARLA releases.
Range rate feeds the controller's derivative term, so a sign error turns damping
into positive feedback — presenting as "the controller is badly tuned" rather
than as a sign bug.

`RadarSignConvention` resolves it from data: while the ego is moving, most
returns are static infrastructure whose radial velocity magnitude must equal the
ego's own speed, so the sign of the median return reveals the convention
directly. No ground-truth access, no manual setting. The offline radar
deliberately uses the *counter-intuitive* sign so the mechanism is genuinely
exercised.

### 2.4 Radar cannot supply predecessor acceleration, and does not pretend to

The CACC feedforward needs `a_predecessor`. Radar could only produce it by
double differentiation, which would be noise. The estimator reports
`predecessor_accel = 0.0` with `valid_v2v` clear rather than manufacturing a
number. This is precisely the gap V2V fills in Phase 3.

### 2.5 Sensors are polled centrally, once per tick

`PlatoonPipeline.tick` drains every queue before any agent runs. If each agent
polled independently, two could disagree about what the sensors reported for the
same frame — a race that would be near-impossible to diagnose from telemetry.

### 2.6 Ego state remains simulator-derived, deliberately

Full ego-state estimation from GNSS+IMU is a dead-reckoning problem whose drift
would confound the *spacing* measurement this phase exists to characterise. The
IMU supplies the ego acceleration and yaw rate that the controller and
associator consume, so the noisy path is exercised where it matters. This is a
stated scope boundary, not an oversight.

---

## 3. Defects and findings

### 3.1 The clustering minimum was biased by 9 cm, every tick

A cluster's range is the **minimum** over its returns — correct, because
bumper-to-bumper spacing is defined on the nearest point of the vehicle. But the
minimum of *N noisy* measurements is biased low. For N = 5 and σ = 0.08 m the
expected offset is −1.16 σ ≈ **−9 cm**.

Measured bias before correction: **−0.0940 m**. Predicted by order statistics
for N = 5: **−0.0929 m**. The agreement confirmed the mechanism.

This is the kind of defect that survives everything: it is a *bias*, so no
amount of temporal filtering removes it; it is small enough to look like
plausible sensor error; it is invisible to an RMS-only validation; and it points
in the dangerous direction — every follower sits 9 cm closer than it believes.

The correction is **analytic, not tuned**: Blom's approximation to the expected
minimum of N standard normals, scaled by the sensor's measured noise and the
observed cluster size.

| | bias | RMS |
|---|---|---|
| uncorrected | −0.0940 m | 0.0944 m |
| corrected | **+0.0230 m** | **0.0245 m** |

A **3.9× reduction in RMS error** from a correction with no free parameters.

### 3.2 Filter noise and sensor noise are different quantities

The first correction attempt used `estimation.range_std` (0.20, the filter's
assumed noise) as the sensor's noise (0.08). The bias flipped from −0.094 m to
**+0.197 m** — worse than uncorrected, and in a way that would have been easy to
"fix" by detuning the constant.

The two are now separate by construction: `sensors.radar.range_noise_std` is a
**measured hardware property** used for the bias correction;
`estimation.range_std` is a **tuning choice** the filter assumes. A cross-section
validator rejects configurations where they differ by more than 5×, since below
~0.2× the filter treats noise as signal and above ~5× it ignores good
measurements and lags.

### 3.3 A determinism defect that only appeared in batch runs

Identical configurations produced different results *within a single process*.
Cause: the offline server issued actor IDs from a **process-global counter**, and
the radar seeded its noise from the actor ID. Two runs in one process therefore
drew different noise streams.

This is exactly the Phase 6 batch-sweep case, and it would have silently
corrupted every sweep while single runs looked perfectly reproducible. Fixed by
issuing IDs per world, and by seeding sensor noise from the vehicle's **role
name** (`platoon_follower_1`) via BLAKE2b — stable across runs and processes,
unlike Python's per-process-salted `hash()`.

Verified: two identical runs in one process now produce bit-identical
trajectories over 277 samples.

### 3.4 A noiseless sensor makes the whole estimation stack untestable

The first Phase 2 run passed 6/6 with gap RMS error of **0.0000 m** — a
tautological pass. The Kalman filter, the dropout handling and the RMS criterion
would all have passed while contributing nothing.

The offline radar now models range, azimuth and Doppler noise plus a 2% per-frame
dropout, with magnitudes representative of automotive FMCW radar: range measured
precisely, radial velocity more precisely still, and **azimuth as the weak axis**
— which is why lateral gating, not ranging, is the fragile stage.

> Like the throttle map, these noise magnitudes describe the stand-in. They must
> be measured against the real CARLA radar before results are reported.

### 3.5 Perception noise reaches comfort through the derivative gain

With radar-driven estimation, 21% of ticks exceeded the 1 m/s³ jerk KPI while the
gap error was only 0.05 m. The mechanism is arithmetic:

```
Kalman range-rate RMS error   0.016 m/s
controller kd                 1.40
-> command ripple             0.022 m/s^2
one-tick jerk at 20 Hz        0.05 m/s^2 / 0.05 s = 1.0 m/s^3
```

An acceleration ripple of 5 cm/s² — imperceptible, far inside every actuator
limit — *saturates* a 1 m/s³ KPI when jerk is a one-tick backward difference.

Two things were entangled: a **real control effect** (sensor noise entering
through `kd`) and a **measurement artefact** (a one-tick difference at 20 Hz is a
high-pass filter with gain 1/dt = 20, reporting content far above the band humans
perceive as jerk; ISO 2631 weights whole-body vibration below roughly 8 Hz).

Both are now reported. `jerk` remains the raw one-tick difference, unchanged, so
Phase 1 results stay comparable. `jerk_comfort` is the same difference on
acceleration low-passed at 4 Hz — below the ISO band edge, well above the
platoon's ~0.5 Hz closed-loop bandwidth. The comfort KPI is evaluated on the
band-limited signal **and the raw peak is printed alongside every verdict**.

Reporting only the filtered value would hide the noise; reporting only the raw
value would attribute a sensor artefact to the ride quality.

### 3.6 The default estimator was wrong

Defaulting `estimation.estimator` to `sensor` broke every scenario that does not
attach a sensor suite — 9 test failures. The runtime error was loud and specific,
which was correct, but the default was not. It is now `ground_truth`: the
condition that needs no sensors, so everything inherits something that works, and
each phase's scenarios opt in to the estimator they are testing.

---

## 4. Results

Offline model, calibrated actuator map, Phase 1 gains unchanged.

### 4.1 Estimator quality (vs. ground truth, after settling)

| scenario | follower | gap RMS | gap bias | gap max | rate RMS | associated |
|---|---|---|---|---|---|---|
| steady cruise | 1 | 0.0245 m | +0.0230 m | 0.0481 m | 0.0154 m/s | 100.0% |
| steady cruise | 2 | 0.0236 m | +0.0222 m | 0.0456 m | 0.0163 m/s | 100.0% |
| leader step | 1 | 0.0254 m | +0.0224 m | 0.0508 m | 0.0158 m/s | 100.0% |
| leader step | 2 | 0.0254 m | +0.0235 m | 0.0515 m | 0.0158 m/s | 100.0% |

Against an exit criterion of RMS < 0.30 m, the achieved figure is **12× better**.
Association held at 100% including the two-vehicle case, where follower 2's radar
sees both the leader and follower 1.

### 4.2 The cost of perception

| metric | Phase 1 (truth) | Phase 2 (radar) | cost |
|---|---|---|---|
| steady \|gap error\| | 0.011 m | 0.015 m | +36% |
| step peak \|gap error\| | 1.784 m | 1.695 m | −5% |
| steady peak comfort jerk | 0.00 m/s³ | 0.75 m/s³ | +0.75 |
| steady peak raw jerk | 0.00 m/s³ | 1.38 m/s³ | +1.38 |

The honest summary: **spacing accuracy barely degrades; ride smoothness does.**
Perception costs comfort, not tracking — because the Kalman filter removes noise
from the *position* estimate effectively, but residual velocity noise passes
straight through the derivative gain. The step-response peak error is essentially
unchanged (marginally better, within run-to-run variation).

### 4.3 Exit criteria — 6/6 on both scenarios

| criterion | target | achieved |
|---|---|---|
| gap estimate RMS | < 0.30 m | 0.025 m |
| predecessor associated | > 99% | 100% |
| steady \|gap error\| on the estimate | < 0.5 m | 0.015 m |
| comfort KPIs retained | \|a\| < 2, jerk ≤ 1 | 0.07, 0.75 |
| collisions | zero | zero |
| safety interventions | zero | zero |

### 4.4 Test suite — 186 tests

`test_phase2_perception.py` adds 24, including the association failure modes the
module exists to prevent:

- **`test_nearest_return_is_not_the_predecessor_on_a_curve`** — on a bend the
  barrier is nearer *and* closer to boresight than the predecessor. A naive
  heuristic locks onto it; the curvature-aware gate does not.
- **`test_static_clutter_is_rejected_by_ground_speed`**
- **`test_adjacent_lane_vehicle_is_gated_out`**
- **`test_minimum_range_bias_is_corrected`** — the §3.1 defect, as a regression test
- **`test_sign_convention_is_measured_from_static_returns`** — for both sign conventions
- **`test_filter_coasts_through_a_dropout_and_covariance_grows`** — a stale
  estimate must be visibly stale
- **`test_phase2_runs_are_reproducible`** — the §3.3 defect, as a regression test

---

## 5. Known limitations

- **Real CARLA remains untested.** All validation is against the in-memory fake.
- **Radar noise magnitudes describe the stand-in** and must be measured against
  the real sensor, exactly as the throttle map was.
- **Ego pose is simulator-derived** (§2.6). GNSS is wired and logged but not yet
  fused; that is Phase 3 work.
- **LiDAR is implemented in config only.** It is enabled in Phase 5 for cut-in
  detection, where a second modality earns its compute cost.
- **Association is validated on a straight lane plus synthetic curved scans.**
  Real curve performance needs a live map.
- **No occlusion model.** The offline radar sees every vehicle in its FOV. A
  cut-in occluding the predecessor is a Phase 5 scenario.

---

## 6. Phase 3 plan

**Goal:** add the V2V link and fuse it with radar, then characterise degradation.

| Component | Module |
|---|---|
| Channel model | `comms/channel.py` — seeded latency, jitter, bursty loss |
| Message transmission | `comms/transmitter.py` — CAM/BSM at the configured rate |
| Fusion | `estimation/fusion.py` — radar + V2V behind `StateEstimator` |
| Link health | `comms/monitor.py` — NOMINAL / DEGRADED / LOST classification |

The hard part is **time alignment**. A V2V message describes the sender at
`t_send`, arrives at `t_recv`, and must be fused with a radar return from a third
instant. Fusing them as if simultaneous introduces an error proportional to
latency times relative acceleration — which is largest exactly during the
braking events that matter most. The `V2VMessage` type has carried both
timestamps since Phase 0 for this reason.

Phase 3 also finally supplies `predecessor_accel`, closing the gap identified in
§2.4 and enabling the CACC feedforward that Phase 4 will show is what makes the
platoon string stable.

**Exit criteria:** fused gap RMS below the radar-only figure; graceful DEGRADED
transition within one `timeout_s` of link loss; no collision at 30% burst packet
loss; and a measured latency/loss surface showing where cooperative control stops
paying for itself.
