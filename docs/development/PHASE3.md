# Phase 3 — V2V Communication and Sensor Fusion

**Status: complete and validated.** 217 automated tests pass; `verify_all.py`
reproduces 20/20 quantitative claims. The controller now runs on a **fused**
estimate: radar for spacing, V2V for the predecessor's acceleration — the
quantity radar cannot measure and the CACC feedforward requires.

> **Note on figures in this report.** Counts and measurements are as of the
> completion of this phase. Later phases add tests and can shift measured
> values; `README.md` and `scripts/verify_all.py` carry the current totals,
> and every claim here remains reproducible by the scripts it cites.

---

## 1. Scope

| Deliverable | Module |
|---|---|
| Channel model | `comms/channel.py` — seeded latency, jitter, bursty loss, outages |
| Transmission | `comms/transmitter.py` — CAM/BSM emission, topology construction |
| Fusion | `estimation/fusion.py` — radar + V2V with explicit time alignment |
| Degraded behaviour | `control/planner.py` — `CommAwarePlanner` |
| Tooling | `scripts/run_phase3.py` — link, fusion and degradation reporting |

Three scenarios: `phase3_steady_cruise` (baseline), `phase3_v2v_loss` (total
outage), `phase3_burst_loss` (30% loss in bursts of 5).

---

## 2. Decisions and rationale

### 2.1 The gap stays radar-derived

V2V carries position, so the gap *could* be computed by differencing two
reported positions. It is not. Differencing two GNSS fixes compounds both
errors into the spacing estimate, producing metre-level noise on a quantity
radar measures to centimetres. V2V position is used only as a **cross-check**
to detect mis-association — a job it is easily good enough for.

Verified by `test_gap_still_comes_from_radar_not_from_v2v_positions`: fused gap
RMS is 0.024 m, which is radar-grade, not GNSS-grade.

### 2.2 Every message is extrapolated to the current time

A message describes `t_send`, arrives at `t_recv`, and is consumed at `now`.
Fusing as if simultaneous introduces `a_rel · dt` of velocity error — at 100 ms
age and 4 m/s² of relative deceleration, 0.4 m/s. Critically, it appears
*exactly* during hard braking and vanishes during cruise, so a naive
implementation is wrong when it matters and right when it does not.

Measured information age, and why it is larger than it looks:

```
message sent at t, arrives t+50 ms
successor arrives t+150 ms
-> receiver acts on information aged 50-150 ms, mean 100 ms
```

Measured over a 60 s run: **mean 99.1 ms, max 150.0 ms** — exactly the
analysis. The sampling interval contributes as much as the channel latency
does, which is why send rate and latency must be **separate sweep axes** in
Phase 6 rather than collapsed into one "link quality" number.

### 2.3 Extrapolation is capped at the staleness threshold

Propagating a constant acceleration for a full second compounds an increasingly
wrong assumption — a predecessor braking at 4 m/s² does not continue
indefinitely. Beyond `staleness_threshold_s` the estimate is held rather than
extrapolated: a confident-but-wrong estimate is more dangerous than an
admittedly stale one.

### 2.4 Loss is bursty, and the loss axis is calibrated

Real DSRC/C-V2X loss is correlated: shadowing removes a *run* of messages. Ten
isolated losses in a hundred are nearly invisible to an estimator that predicts
through gaps; one burst of ten at 10 Hz is a 1 s blackout, and that is what
forces the fallback. Modelling loss as i.i.d. would make the degradation
experiments look far more benign than reality.

### 2.5 Fusion composes rather than replaces

`FusedStateEstimator` wraps `SensorStateEstimator`. The radar path is unchanged
and independently tested, so a fusion regression cannot be mistaken for a
perception regression, and disabling V2V yields *exactly* the Phase 2 behaviour
rather than an approximation of it.

### 2.6 The feedforward is only enabled when a link supplies it

`kff` is zero for the `ground_truth` and `sensor` estimators and non-zero only
for `fused`. Feeding the feedforward from simulator state would produce a
baseline no real system could achieve, and would understate what V2V buys —
which is precisely the measurement Phase 4 exists to make.

### 2.7 Transmission precedes all agent updates

The pipeline transmits for the whole platoon *before* any agent ticks.
Interleaving send and receive per agent would let a message sent this tick be
delivered to a vehicle later in the update order within the same tick, bypassing
the channel's latency entirely — an ordering artefact that would flatter the
fused results.

---

## 3. Defects and findings

### 3.1 The telemetry lied about the extrapolation cap

`_extrapolate` correctly capped the interval at `staleness_threshold_s`, but
`FusionDiagnostics` recorded the *raw* message age. During the outage scenario
this reported a 500 ms extrapolation that never happened, and the exit criterion
failed on a reporting bug rather than a behaviour bug.

This is worse than it sounds. The behaviour was right, so a reader trusting the
audit trail would have concluded the safety cap was not applied and "fixed" a
working system. The extrapolation function now returns the interval it actually
used, and telemetry records that.

### 3.2 The headway transition was specified in the wrong units

The degraded-mode ramp was configured as a **headway** rate (s/s). That is
speed-dependent in the wrong way: 0.2 s/s opens the gap at 4.4 m/s at 22 m/s but
only 2.0 m/s at 10 m/s. What actually constrains the manoeuvre is the follower's
ability to hold a speed *deficit*, which is a gap rate.

Measured consequence: a 0.2 s/s ramp demanded a 4.4 m/s gap-opening rate,
requiring a sustained 4.4 m/s speed deficit the comfort-limited controller could
not establish.

| | peak gap error | peak comfort jerk |
|---|---|---|
| headway-rate limit (0.2 s/s) | 13.79 m | 1.43 m/s³ ✗ |
| **gap-rate limit (1.0 m/s)** | **2.33 m** | **0.76 m/s³** ✓ |

A **5.9× reduction in transient error** purely from expressing the limit in the
units the physics constrains. The parameter is now `gap_transition_rate_ms`.

The 1.0 m/s default takes ~18 s to open the 17.6 m between the nominal and
degraded gaps. That is slow by design: the platoon is *already* at a safe
distance when the transition begins, so there is nothing to gain from rushing it
and a comfort violation to lose.

### 3.3 The burst-loss normalisation was wrong by 6 percentage points

Bursts were started with probability `p / L`, which seemed the obvious way to
keep the mean loss at `p` regardless of burst length. It is not. Loss is a
renewal process: `1/q` trials elapse before a burst begins, of which `1/q − 1`
are delivered, then `L` are dropped. Steady-state loss is therefore

```
loss = L / (L + 1/q − 1)
```

Setting that equal to `p` gives `q = p / (L(1−p) + p)`, not `p / L`. At p = 0.3,
L = 5 the naive form yields **24%**, not 30% — confirmed by measurement before
the fix (23.1% and 26.1%).

`dropout_probability` is a **sweep axis**. A 6-point discrepancy would mislabel
every degradation result and confound comparisons across burst lengths — which
is exactly the comparison the parameter exists to enable. Verified after the
fix: worst deviation **0.006** across a 3×3 grid of loss rates and burst lengths.

### 3.4 The loss statistic reported 100% for any undrained channel

`loss_rate` was `dropped / (delivered + dropped)`, but `delivered` only
increments when a receiver calls `receive`. Any caller that had not yet drained
saw 100% loss, and any run ending with messages in flight under-reported. Now
measured against `sent`, which is exact at every instant.

Found while writing the calibration check above — a good argument for verifying
a statistic before trusting it to verify something else.

### 3.5 Jitter genuinely reorders messages

Not a defect, but a confirmation worth recording: the burst-loss scenario logged
**8 and 16 reordered messages**. The sequence-number filter rejected them. Had
they been adopted, the estimate would have regressed to older information —
producing a transient in the direction the vehicle was already moving, which is
the hardest kind of glitch to attribute.

---

## 4. Results

### 4.1 Steady cruise (perfect link) — 5/5 criteria

| follower | accel RMS | speed RMS | gap RMS | V2V used | mean extrap | max extrap |
|---|---|---|---|---|---|---|
| 1 | 0.000 | 0.000 | 0.024 m | 100% | 99.1 ms | 150 ms |
| 2 | 0.033 | 0.003 | 0.025 m | 100% | 100.6 ms | 150 ms |

Follower 1's zero acceleration RMS is not a strong result — at steady cruise the
true acceleration is zero, so any estimator scores well. Under a leader step,
where the acceleration is genuinely non-zero, the RMS is **0.023 and 0.036 m/s²**
against a 0.5 m/s² criterion.

### 4.2 Total link outage, 40–70 s — 6/6 criteria

| follower | mean err | \|err\| peak | min gap | peak comfort jerk |
|---|---|---|---|---|
| 1 | 0.038 m | 2.33 m | 21.22 m | 0.75 m/s³ |
| 2 | 0.074 m | 2.50 m | 21.16 m | 0.76 m/s³ |

Degraded mode engaged for 1288 follower-ticks, 4 transitions (2 per follower:
degrade and recover), minimum gap **21.33 m** — the platoon widened rather than
closed up, which is the entire point. Measured link loss during the run: 30.5%
of all transmissions, matching the 30 s outage in a 100 s run.

### 4.3 Heavy bursty loss (30%, bursts of 5) — 6/6 criteria

Achieved loss 23.1% and 26.1% at the receivers (below the configured 30% because
in-flight messages still arrive as a burst begins). V2V was usable on 90.9% and
93.4% of ticks; the platoon entered degraded mode twice and never came close to a
collision. Latency rose to 80 ms mean / 185 ms max with jitter, and 24 messages
were reordered and correctly rejected.

### 4.4 Test suite — 217 tests

`test_phase3_v2v.py` adds 31, including:

- **`test_configured_loss_rate_is_achieved_at_every_burst_length`** — the §3.3
  defect as a regression test, across a 2×3 parameter grid
- **`test_loss_is_bursty_not_independent`** — measures the longest run of
  consecutive missing sequence numbers
- **`test_reordered_messages_are_rejected`**
- **`test_gap_setpoint_rate_is_bounded_and_speed_aware`** — the §3.2 defect,
  checked at two speeds
- **`test_transient_loss_does_not_trigger_degradation`** and
  **`test_recovery_is_slower_than_degradation`** — the hysteresis asymmetry
- **`test_extrapolation_never_exceeds_the_staleness_cap`** — the §3.1 defect
- **`test_fused_runs_are_reproducible`** — channel randomness must be seeded

---

## 5. Known limitations

- **Real CARLA remains untested.** All validation is against the in-memory fake.
- **The channel model is a first-order abstraction.** Latency is Gaussian and
  loss is a two-state burst process. Neither models distance-dependent path
  loss, interference, or channel congestion under high vehicle density — all of
  which matter for a real deployment and none of which change the *control*
  question this project asks.
- **Only the predecessor's messages are fused.** The `leader_predecessor`
  topology delivers leader broadcasts, and they are received and counted, but
  the fusion layer currently uses only the predecessor. Using the leader's
  acceleration as an additional feedforward is a known string-stability
  improvement and belongs with the Phase 4 CACC work.
- **No message authentication or misbehaviour detection.** A spoofed CAM would
  be trusted. Real V2V security (ETSI TS 103 097) is out of scope, but the
  cross-check residual in §2.1 would catch a grossly inconsistent position.
- **DEGRADED quality does not yet change behaviour** — only LOST does. A
  finer-grained response (partial headway widening on sustained staleness) is
  deferred to the Phase 5 FSM.

---

## 6. Phase 4 plan

**Goal:** the CACC control law, and the string-stability measurement that is
this project's headline result.

| Component | Module |
|---|---|
| CACC law | `control/cacc.py` — the feedforward term as a first-class controller |
| String stability | `analysis/string_stability.py` — frequency-response measurement |
| Safety governor | `control/safety.py` — constant-deceleration TTC, full authority |
| Sweep runner | `scripts/sweep_string_stability.py` |

Phase 1 established the baseline: sensor-only PID at 0.6 s headway has an error
gain of **≈1.05 per vehicle** — the platoon is mildly string *unstable*. Phase 3
has now supplied the predecessor acceleration that the feedforward needs. Phase 4
closes the loop on that: measure the error gain with `kff` swept from 0 to its
design value, and demonstrate the transition below 1.

The measurement must be a **frequency response**, not a step. Phase 1 already
showed why: the step scenario reported attenuation of 0.886 while the sinusoid
showed amplification of 1.05 at the same gains. String stability is
frequency-dependent, and a single step's peak-error ratio is not the error gain.

**Exit criteria:** error gain < 1 across the excitation band with V2V nominal;
the gain-versus-`kff` curve showing where stability is achieved; graceful
degradation to the Phase 1 baseline when the link is lost; and the whole result
reproduced by `verify_all.py`.
