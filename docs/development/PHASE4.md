# Phase 4 — CACC and String Stability

**Status: complete and validated.** 238 automated tests pass; `verify_all.py`
reproduces 25/25 quantitative claims.

> **Note on figures in this report.** Counts and measurements are as of the
> completion of this phase. Later phases add tests and can shift measured
> values; `README.md` and `scripts/verify_all.py` carry the current totals,
> and every claim here remains reproducible by the scripts it cites.

**The headline result of the project.** At 0.6 s headway the sensor-only ACC
baseline is string **unstable** — a disturbance grows by 4.9% at every platoon
position. Adding the V2V acceleration feedforward reduces the error gain below
1 across the tested band, converting an unstable platoon into a stable one
while staying inside every comfort limit.

---

## 1. Scope

| Deliverable | Module |
|---|---|
| CACC law | `control/cacc.py` — feedforward as a first-class, gated, filtered term |
| Controller factory | `control/cacc.py` — makes `controller:` actually take effect |
| String stability | `analysis/string_stability.py` — single-bin DFT gain measurement |
| Sweep | `scripts/sweep_string_stability.py` — gain vs. `kff` vs. frequency |

---

## 2. Decisions and rationale

### 2.1 What string stability is, and what it is not

A platoon is string stable when the spacing-error propagation gain

```
|Gamma(jw)| = |E_i(jw)| / |E_(i-1)(jw)|
```

is below 1 at every frequency of interest. Above 1, a disturbance grows at each
position, and a platoon long enough will eventually collide *regardless of how
well any individual vehicle tracks its own target*. It is a property of the
string, not of any one controller's tracking error — which is why the Phase 1–3
KPIs, all of which looked excellent, could not detect it.

### 2.2 Measured, not derived

`Gamma` could be written analytically for a linear model of this system. It is
deliberately measured instead, because the real loop contains a saturating
actuator, a nonlinear pedal map, a jerk limiter, a Kalman filter, a quantised
10 Hz communication link and a discrete-time controller. An analytic result
would describe a system that is not the one under test.

### 2.3 A sinusoid, not a step

Phase 1 demonstrated why: at identical gains a leader *step* gave a peak-error
ratio of 0.886 — apparently stable — while a *sinusoid* gave 1.05 — actually
unstable. A step excites all frequencies at once and its peak-error ratio is
not `|Gamma|`.

Amplitude is extracted by projecting onto the excitation frequency (single-bin
DFT) rather than peak-to-peak, which rejects the constant spacing offset every
follower carries, plus drift and broadband noise. Validated against synthetic
signals before being trusted: a 3.000 m tone is recovered as 3.0000 with a DC
offset of 12.5, and as 2.989 under σ=1.5 noise.

### 2.4 CACC composes the PID rather than reimplementing it

`kff = 0` therefore reproduces the ACC baseline **exactly**, not approximately.
That makes the ablation a controlled comparison rather than a comparison of two
codebases — asserted by `test_zero_feedforward_reproduces_the_pid_exactly` to
1e-12.

### 2.5 The feedforward gates on data provenance

It is applied only when `rel.valid_v2v` is set. Radar cannot supply predecessor
acceleration, and using ground-truth acceleration would produce a result no
real system could achieve. On link loss the term drops out automatically and
the controller reverts to the Phase 1 PID — no mode switch, no discontinuity in
the control law.

The gain is *ramped*, not switched: dropping `kff · a_pred` instantly would
step the command by 2.2 m/s² at kff=0.55 behind a 4 m/s² predecessor, a jerk
violation on its own.

---

## 3. Defects and findings

### 3.1 `controller:` was validated but never read

`control.longitudinal.controller` has accepted `"cacc"` since Phase 1, and the
default config has said `cacc` throughout — while `FollowerAgent` constructed
`PIDLongitudinalController` unconditionally. **Every run labelled CACC since
Phase 1 was actually running PID.**

This is exactly the failure the typed config system was built to prevent — a
run whose parameters do not match its label — and it survived three phases
because *validation checks that a value is legal, not that anything consumes
it*. Fixed with `build_longitudinal_controller`, and guarded by
`test_controller_setting_selects_the_implementation`.

The lesson generalises: a config key with no consumer is dead weight at best
and a false label at worst. Worth auditing the remaining schema for others.

### 3.2 The feedforward amplified acceleration noise down the string

The first working sweep showed the gain falling correctly (1.044 → 0.973) while
peak jerk rose from 0.75 to **4.99 m/s³** — five times the KPI.

The mechanism is not the obvious one. The transmitted acceleration is not the
leader's smooth sinusoid; it is the *predecessor's own* acceleration, which
carries the perception-noise ripple documented in PHASE2 §3.5. Each follower
multiplies that ripple by `kff`, adds it straight to its pedal command, and then
transmits its own now-noisier acceleration to the next vehicle.

Measured ripple (std of tick-to-tick acceleration change) at kff = 0.7:

| position | 0 (leader) | 1 | 2 | 3 | 4 |
|---|---|---|---|---|---|
| ripple (m/s²/tick) | 0.0055 | 0.0405 | 0.0539 | 0.0644 | 0.0810 |

**The spacing error attenuates down the string while the acceleration ripple
amplifies.** String stability in one variable was being bought with string
instability in another — and only the first was being measured.

The fix is a low-pass on the feedforward term. The separation of scales makes
it cheap: the excitation is at 0.067 Hz and the noise is broadband.

### 3.3 The filter corner is not free, and was chosen by measurement

The obvious move — a very low corner — is wrong. At 0.0667 Hz a 0.6 Hz corner
costs 6.3° of phase, which is **264 ms of delay against a feedforward whose
entire purpose is to remove ~100 ms of information age**.

Measured at kff = 0.55:

| corner | gain @0.067 Hz | jerk | gain @0.125 Hz | jerk |
|---|---|---|---|---|
| 1.5 Hz | 0.989 | 1.07 ✗ | 0.816 | 1.02 ✗ |
| **1.0 Hz** | **0.983** | **0.98** ✓ | **0.826** | **1.01** |
| 0.6 Hz | 0.975 | 0.88 ✓ | 0.829 | 1.08 ✗ |

1.0 Hz dominates: lower phase cost than 0.6 Hz *and* better comfort at the
harder excitation frequency than either neighbour. Adopted from the measurement,
not from a rule of thumb.

### 3.4 The sweep confounded frequency with excitation severity

A sinusoid of amplitude *A* at frequency *ω* demands *A·ω* of peak
acceleration, so sweeping frequency at fixed amplitude also sweeps how hard the
platoon is driven. This surfaced when the config validator **refused** a 0.25 Hz
point for demanding 1.75 m/s² against a 0.90 m/s² budget — the Phase 1 guard
doing exactly its job three phases later. The sweep now scales amplitude as 1/ω
to hold peak acceleration constant, which is what makes the frequency axis
clean.

### 3.5 The verdict aggregated across frequencies instead of requiring all of them

The summary reported "smallest stabilising kff 0.00" — because kff = 0 happens
to be stable at 0.25 Hz, while being unstable at 0.0667 Hz, which is the binding
case. String stability is a property of the whole band, not of its most
favourable point. The verdict now requires stability at *every* tested frequency.

### 3.6 Two defects in the analysis code itself

**Spawn-transient contamination, reintroduced.** The sweep collected comfort
metrics by hand over the whole run, reporting a peak jerk of 10.51 m/s³ at
t = 1.25 s — the spawn — *identical for every `kff`*, and therefore measuring
nothing about the controller. This is the Phase 1 §3.4 defect, recreated in a
new script because I hand-rolled a metric that `PlatoonSummary` already windows
correctly. Fixed by reusing the summary, which makes the mistake unavailable
rather than merely corrected.

**A floating-point off-by-one in period truncation.** `1/(0.1·0.05)` evaluates
to 199.99999999999997, so `int()` returned 199 samples per period instead of
200. The deficit accumulates across periods until it reintroduces exactly the
spectral leakage `whole_periods` exists to remove. Found because a test asserted
the wrong number — and the test contained the *same* truncation bug, so both
were corrected.

---

## 4. Results

Five vehicles (leader + 4 followers), 0.6 s headway, fused estimator, 10 Hz link
at 50 ms latency. Amplitude scaled to hold peak acceleration constant.

### 4.1 Error gain across the band

| kff | 0.0667 Hz | 0.125 Hz | 0.25 Hz | worst | worst jerk | verdict |
|---|---|---|---|---|---|---|
| 0.00 | **1.049** | 0.855 | 0.624 | 1.049 | 0.77 | **string unstable** |
| 0.40 | 0.997 | 0.808 | 0.816 | 0.997 | 0.85 | stable |
| 0.55 | **0.984** | 0.876 | 0.726 | 0.984 | 0.98 | **stable** |

Spacing-error amplitudes at 0.0667 Hz, follower 1 → 4:

| kff | amplitudes (m) |
|---|---|
| 0.00 | 0.431 → 0.452 → 0.472 → 0.494 (growing) |
| 0.55 | 0.185 → 0.180 → 0.169 → 0.166 (shrinking) |

The feedforward does two things at once: it **shrinks the errors** (0.494 →
0.166 m at the tail, a 3.0× reduction) and **reverses their direction of
growth**.

### 4.2 The binding constraint is low frequency

Stability improves monotonically with frequency (0.984 → 0.876 → 0.726 at
kff=0.55). This is the expected behaviour for a constant-time-headway policy:
the `h·v` term supplies phase lead that grows with frequency, so the
low-frequency end is where the headway must be earned by the feedforward. It
also means a sweep that tested only fast disturbances would have declared the
ACC baseline stable — as indeed it does at 0.125 Hz and above.

### 4.3 Smallest stabilising feedforward

**kff ≥ 0.40** achieves string stability across the whole tested band within the
comfort KPIs. The shipped default of 0.55 sits above that threshold with margin
and gives the better worst-case gain (0.984 vs 0.997).

### 4.4 Test suite — 238 tests

`test_phase4_cacc.py` adds 21, including the analysis validated against known
signals *before* its output is believed, and the headline result as a regression
test (`test_feedforward_reduces_the_string_stability_gain`).

---

## 5. Known limitations

- **Real CARLA remains untested.** All validation is against the in-memory fake.
- **One operating point.** The gain is measured at 80 km/h, 0.6 s headway, four
  followers. The `h > 2·tau·(1 − kff)` relation predicts the headway/`kff`
  trade-off, and testing that surface is Phase 6 work.
- **kff = 0.55 sits close to the jerk KPI** (0.98 of 1.0) at the binding
  frequency. That margin is thin, and it is the reason kff is not pushed higher
  despite the better gains available at 0.7.
- **The leader's own acceleration is not fed forward.** The
  `leader_predecessor` topology delivers it and Phase 3 counts it, but only the
  predecessor's is used. Leader feedforward is a known further improvement.
- **Comfort is judged on band-limited jerk** (PHASE2 §3.5). Raw one-tick jerk is
  logged alongside and remains higher; both are reported.
- **No formal stability proof.** The result is empirical across three
  frequencies. A Nyquist or small-gain argument on the identified model would
  strengthen it and is not attempted here.

---

## 6. Phase 5 plan

**Goal:** the tactical behaviour FSM and the full scenario suite.

| Component | Module |
|---|---|
| Behaviour FSM | `control/fsm.py` — the nine `BehaviorMode` states declared in Phase 0 |
| Cut-in handling | `scenarios/cutin.py` + LiDAR-assisted re-association |
| Manoeuvres | `scenarios/` — join, split, abort, traffic lights, merge |
| Safety governor | constant-deceleration TTC with full authority |

The hard part is **cut-in**: a foreign vehicle entering the gap breaks the
"predecessor" assumption that every phase so far has relied on. The associator's
track-continuity stage will see it as a *new* track rather than a discontinuity
in the old one — which is exactly why continuity was built in Phase 2 — but the
planner must then re-target, the spacing policy must open a gap it did not plan
for, and the V2V predecessor id will no longer match the radar target. The
cross-check residual added in Phase 3 §2.1 is the detector for precisely this.

**Exit criteria:** correct mode transitions in every scenario; cut-in detected
and re-targeted within 500 ms; zero collisions across the suite; and the Phase 4
string-stability result retained under the FSM.
