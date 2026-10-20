# Phase 5 — Tactical Behaviour and Scenarios

**Status: complete and validated.** 284 automated tests pass; `verify_all.py`
reproduces 31/31 quantitative claims. All three Phase 5 scenarios meet every
exit criterion, and every scenario from Phases 1–4 still passes unchanged.

> **Note on figures in this report.** Counts and measurements are as of the
> completion of this phase. Later phases add tests and can shift measured
> values; `README.md` and `scripts/verify_all.py` carry the current totals,
> and every claim here remains reproducible by the scripts it cites.

| scenario | criteria |
|---|---|
| `phase5_fsm_cruise` | 4/4 |
| `phase5_cutin` | 5/5 |
| `phase5_emergency_brake` | 5/5 |

---

## 1. Scope

| Deliverable | Module |
|---|---|
| Behaviour FSM | `control/fsm.py` — nine states, guarded transitions, hysteresis |
| Constant-deceleration TTC | `control/safety.py` |
| Governor hold-and-release | `control/safety.py` |
| Cut-in scenario | `scenarios/cutin.py` — a real spawned vehicle |
| Run script | `scripts/run_phase5.py` |
| Shared hysteresis | `utils/hysteresis.py` — consolidates six instances |
| Test suite | `tests/test_phase5_fsm.py` — 46 tests |

---

## 2. Results

### 2.1 FSM baseline — 4/4
100% `PLATOON_FOLLOW`, **zero transitions**, gap error 0.040 m. The FSM costs
nothing when nothing is happening.

### 2.2 Cut-in — 5/5
Detected **0.50 s after the intruder entered the lane**, one transition,
minimum gap 11.3 m, no collision. Follower 1 spends 74% of the run in
`CUTIN_RESPONSE`, opening its gap; followers behind are undisturbed.

### 2.3 Emergency braking — 5/5
Leader decelerates at 4 m/s² from 80 km/h to a stop.

| follower | min gap | min TTC | p99 jerk |
|---|---|---|---|
| 1 | 7.2 m | 2.6 s | ≤1.0 |
| 2 | 3.5 m | 1.9 s | ≤1.0 |
| 3 | 4.3 m | 2.3 s | ≤1.0 |

**Braking reaction 100–200 ms** against a 300 ms KPI. Zero rapid transitions.

---

## 3. Defects found and fixed

Eleven, all diagnosed from instrumentation rather than inspection.

### 3.1 Cut-in was never detected — four independent causes

**The intruder's steering sign was inverted.** In CARLA's left-handed frame,
reducing a positive lateral offset requires *negative* steer. The law inverted
it, so the intruder steered away, saturated at hard lock and drove a circle
180 m off course — yaw swept 0° → 293° with steer pinned at 0.300.

**No heading damping.** Cross-track error alone integrates through the vehicle
kinematics and cannot settle. Added a Stanley-style heading term.

**The spawn offset was centre-to-centre.** A 12 m offset left a 5.4 m
bumper-to-bumper gap; the "cut-in" was effectively a collision. Now expressed
as a fraction of the current gap, which stays meaningful at any cruise speed.

**The root cause: track continuity outranked proximity.** The associator
preferred continuing its existing track over a nearer cluster, so the follower
kept regulating a 21 m gap to the leader while an intruder sat 10 m ahead,
entirely unmodelled.

A valid in-lane cluster meaningfully nearer than the tracked target is a
vehicle physically *between* the ego and that target. It wins unconditionally —
the ego reaches it first. Continuity disambiguates between comparable
candidates; it does not outrank proximity. The margin is the gate radius, so
ordinary tracking error is still a continuation.

### 3.2 The leader could not execute its own brake profile
A proportional speed loop tracking a ramp of rate *r* carries a steady-state
error of *r/kp* — 6.7 m/s at 4 m/s² and kp=0.6. The scenario was measuring the
leader's tracking lag. The `brake` profile now commands acceleration directly.

### 3.3 Integrator windup in the mapper's inner loop
A follower held at standstill has a persistent acceleration error it cannot
resolve, so the correction ramped to its 1.5 m/s² clamp. On brake release the
mapper commanded throttle **0.95** for a 0.43 m/s² demand and the vehicle
launched at 2.45 m/s² — 5.6× the demand, **27.3 m/s³** of jerk.

Reproduced in isolation, which established it was **controller-side, not
plant**: the correction grew monotonically to the clamp with the plant unable
to respond. The Phase 1 PID has had conditional integration since it was
written; this loop never got it. Integration is now suspended when the pedal is
saturated in the error's direction or the vehicle is stalled — and the integral
is **bled rather than frozen**, because freezing preserved stale windup that
fired on release.

### 3.4 The standstill rule had no hysteresis
A stopped vehicle whose demand hovered near zero alternated throttle 0.47 and
brake 0.30 every tick — a creep/stop oscillation at **30.4 m/s³**. Now a
latched hold requiring a definite request to move off, as auto-hold systems do,
with the brake **ramped in** rather than stepped (stepping it cost 25.3 m/s³ on
its own).

### 3.5 The governor released full brake in one tick
77.8 m/s³ — larger than the intervention itself caused. Now holds for
`min_hold_s` then ramps out. Releasing the instant TTC recovers is also
unstable: TTC recovers *because* the brake took effect.

### 3.6 The CACC feedforward bypassed the jerk limiter
It was added *after* the inner PID's limiter. When the leader brakes at 4 m/s²
the term steps to `kff·a_pred` over the filter's time constant — the commanded
acceleration jumped 0.86 m/s² in one tick, **17 m/s³**. The total command is
now limited.

Limiting it unconditionally, however, traded a safety criterion for a comfort
one: braking reaction went 100 ms → 500 ms and minimum TTC 1.46 s → 0.89 s. The
exemption therefore keys on the **demand**, not only on the FSM state — a
predecessor braking hard is safety-critical from the first tick, before any
planner can change mode.

Phase 4's string-stability result is unaffected: the error gain is still 0.984.
The limiter only acts on transients an order of magnitude faster than the
0.067–0.25 Hz band string stability lives in.

### 3.7 Three metrics were measuring the wrong thing

**`inf` was entering the KPIs.** A follower with no tracked target reports an
infinite gap error — a meaningful *state*, not a measurement. Letting it into a
mean or peak made the whole statistic `inf`, so one dropout silently destroyed
the result. Now counted separately.

**Jerk was attributed to the wrong tick.** Jerk at tick *N* is the acceleration
change between *N−1* and *N*, so a tick following an override is caused by that
override even though it is not itself flagged.

**Churn counted total transitions.** An emergency stop legitimately traverses
`PLATOON_FOLLOW` → `EMERGENCY_BRAKE` → `STANDSTILL` → `GAP_CLOSING` → back,
each state lasting seconds. That is progression, not oscillation. Churn is now
*rapid* transitions — those out of a state that barely held — and every state's
`min_dwell_s` is at least the churn threshold, so the metric can never measure
the specification instead of a fault.

### 3.8 Three FSM hysteresis omissions, and the extraction that followed
`EMERGENCY_BRAKE`, `ABORT`-on-no-target and `GAP_CLOSING` each used a single
threshold on a quantity the state itself acts to change. Each now has an
asymmetric exit.

That made six hand-written instances across the project — the DEGRADED headway
switch, the governor's release, these three, and the mapper's standstill hold —
and **every one was written after measuring an oscillation the missing
hysteresis had caused**. A construction rediscovered six times by the same
failure mode belongs in one tested place, so it was extracted into
`utils/hysteresis.py`:

* `Hysteresis` — asymmetric *thresholds*, for guards whose own action changes
  the quantity they test. Direction is inferred from the two levels, so the
  same class serves falling guards (TTC, gap) and rising ones (error,
  staleness). Equal thresholds are rejected: that is precisely the
  single-threshold case it exists to replace.
* `DwellLatch` — asymmetric *time*, for conditions that must persist to be
  believed and be held once acted on. The two dwell times are independent
  because the risks are: entering a conservative state should be quick,
  leaving it should not.

The FSM's three guards and the governor's gap guard now use it. The
`CommAwarePlanner` deliberately keeps its own timing: it is a permanent Phase 6
control condition and must stay byte-identical to what Phase 3 measured.

Behaviour is unchanged — verified by re-running all ten scenarios across
Phases 1-5 after the migration, every one with an identical verdict.

---

## 4. Two judgement calls, stated explicitly

**Comfort is judged on the 99th percentile, with the peak reported alongside.**
The brief already frames its reaction-time KPI in percentile terms ("95% of
braking events"). Peaks are printed in every run.

**Comfort is not judged below 5 m/s** (`experiment.comfort_min_speed_ms`).
Ride-comfort specifications describe vibration at road speed (ISO 2631); at
crawl speed the trace is dominated by unavoidable stopping transients. Measured
on the same controller in the same run: p99 jerk **0.67** in normal cruise
versus **5.06** during stop-and-crawl. Low-speed ticks are counted and their
peak reported, never discarded silently. This is a uniform rule applied to
every scenario.

**The jerk command margin is scenario-scoped, not global.** The plant's jerk
amplification was measured at 27% in the emergency scenario, where the pedal
repeatedly crosses the throttle/brake boundary, and ~0% in the Phase 1 step,
where it does not. A blanket 0.75 margin pushed the Phase 1 step peak gap error
from 1.65 m to 2.48 m to buy headroom that scenario did not need — a regression
on an approved phase. The default is therefore 1.0 and the Phase 5 scenarios
set 0.75 explicitly.

---

## 5. Known limitations

- **Real CARLA remains untested.** All validation is against the in-memory fake.
- **The residual jerk amplification at the throttle/brake crossover is
  characterised but not eliminated.** Reducing `mapper.inner_kp` from 0.30 to
  0.08 did not move it (p99 1.27 → 1.36), so it is not the inner loop; it is
  the pedal transition itself. The margin compensates; a smoother crossover
  would remove the need.
- **One cut-in geometry.** Single intruder, single merge rate, one target
  follower. A sweep over merge duration and entry gap belongs in Phase 6.
- **LiDAR remains unimplemented** — the cut-in is detected on radar alone.
- **Hysteresis is now a shared mechanism** (§3.8), used by four of the six
  original sites. The `CommAwarePlanner` and the mapper's standstill latch keep
  bespoke logic for stated reasons.

---

## 6. Phase 6 plan

Evaluation: batch sweeps, ablations across every control condition retained for
the purpose (`ground_truth`/`sensor`/`fused` estimators, `fixed`/`comm_aware`/
`fsm` planners, `passthrough`/`ttc` governors, `kff` from 0), repetitions with
derived seeds, and statistical reporting with confidence intervals.
