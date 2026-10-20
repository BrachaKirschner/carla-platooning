# What You Should See

Every phase script prints numbers. This document says what should appear **in
the CARLA window**, which is the thing no report has covered until now.

Read §1 first: it explains why several phases look identical, which is partly by
design and partly a bad choice of defaults on my part.

---

## 1. Why the phases look alike (and how to make them not)

Each `run_phaseN.py` defaults to a **steady-cruise** scenario: the leader holds
80 km/h in a straight line and the followers hold their gap. There is nothing to
see beyond three trucks driving in formation, and that is identical in Phases 1,
2, 3 and 5 **because it is supposed to be**.

What changes between those phases is not the motion. It is **where the gap
measurement comes from**:

| phase | the follower's gap comes from | what is being demonstrated |
|---|---|---|
| 1 | the simulator directly (ground truth) | the control law works at all |
| 2 | its own radar | control survives *measured*, noisy input |
| 3 | radar + V2V messages | the predecessor's acceleration becomes available |
| 4 | as Phase 3, plus the CACC feedforward | disturbances stop growing down the line |
| 5 | as Phase 4, plus a behaviour FSM | it reacts to cut-ins, link loss, emergencies |

At constant speed, all five produce the same picture. **To see a difference you
must disturb the platoon**, and every phase ships a scenario that does:

```bash
# Phase 1: leader steps 80 -> 60 km/h at t=25 s. Watch the concertina.
python scripts/run_phase1.py --config configs/scenarios/phase1_leader_step.yaml

# Phase 1: leader oscillates. Watch the error GROW towards the back.
python scripts/run_phase1.py --config configs/scenarios/phase1_sine.yaml

# Phase 3: V2V blackout from t=40-70 s. Watch the gaps WIDEN, then close.
python scripts/run_phase3.py --config configs/scenarios/phase3_v2v_loss.yaml --outage 40 70

# Phase 4: the headline result. Same excitation, with and without CACC.
python scripts/run_phase4.py

# Phase 5: a car cuts in. Watch follower 1 drop back for it.
python scripts/run_phase5.py --config configs/scenarios/phase5_cutin.yaml

# Phase 5: leader brakes hard at 4 m/s^2 to a stop.
python scripts/run_phase5.py --config configs/scenarios/phase5_emergency_brake.yaml
```

**The camera follows the platoon automatically** (`carla.follow_platoon`). It
sits behind and above the group. Set it false and use right-drag plus
`W`/`A`/`S`/`D` if you would rather move freely.

---

## 2. The first ~16 seconds are always ugly

Every run begins with a **settling transient**, and it is excluded from the
reported KPIs (`experiment.kpi_settle_s`, default 15 s) for good reason:

- All vehicles spawn **stationary** and accelerate to cruise together.
- Until they reach speed, gaps wander, the radar has little to work with, and
  jerk is large because the vehicles are pulling away from rest.
- On the very first ticks you may see a **`gap ... below minimum`** governor
  warning. At standstill the spacing target is the standstill gap, and small
  estimation errors cross it easily.

**Judge nothing before ~t=16 s.** If the platoon looks settled and evenly spaced
after that, it is working. The console tables are all computed after settling.

---

## 3. Phase by phase

### `run_phase0_smoke.py` — infrastructure only, **no platooning**

**Expect:** one truck accelerating in a straight line with **no steering**, and
two followers that **never move**. The leader will leave the road. That is
correct: this script validates connection, determinism, spawning, telemetry and
teardown. It runs no control logic whatsoever.

**Do not** use it to judge platooning behaviour. It is a plumbing test.

### `run_phase1.py` — closed-loop control on ground truth

**Expect:** three trucks pull away together and settle into an evenly spaced
line about **21 m** apart, bumper to bumper, holding formation around gentle
curves. No collisions, no vehicle wandering out of lane.

With `phase1_leader_step.yaml`: at t=25 s the leader slows to 60 km/h. Each
follower closes up slightly in turn, then re-establishes spacing — a visible
wave passing backwards. Gaps shrink because gap = 8 m + 0.6 s × speed, so a
slower platoon *should* sit closer.

With `phase1_sine.yaml` (4 trucks): the leader gently oscillates. Watch the
**last** truck — its gap should swing *more* than the first one's. That growth
is the string instability Phase 4 exists to fix, and seeing it is the point.

**Console:** 8/8 criteria. Mean gap error a few centimetres.

### `run_phase2.py` — the same, but driven by radar

**Expect:** visually indistinguishable from Phase 1. That is the result: the
platoon holds formation on its **own sensor measurements** rather than on
simulator truth. Slightly more restless spacing.

**Console:** the interesting number is `gap RMS` — the radar estimate versus
truth, which should be a few centimetres. `assoc %` should be near 100: if it is
low, the radar is not locking onto the truck ahead and nothing downstream is
meaningful.

### `run_phase3.py` — radar plus V2V

**Expect:** again visually similar at steady cruise. The addition is invisible
by nature — the trucks are exchanging messages.

With `phase3_v2v_loss.yaml --outage 40 70`: **this one is visible.** At t≈40 s
the link drops and the followers **fall back**, opening from ~21 m to ~39 m over
about 18 seconds. At t≈70 s the link returns and they close up again. Slow and
smooth by design — a lurch would be a defect.

**Console:** `v2v used` ~100%, `mean extrap` ~100 ms, degraded-mode transitions
during the outage.

### `run_phase4.py` — CACC and string stability

**Expect:** five trucks with the leader oscillating. Run it and compare the two
halves: with the feedforward **off**, the disturbance grows towards the back;
with it **on**, it shrinks. The last truck is the one to watch.

**Console:** error gain above 1.0 without the feedforward, below 1.0 with it.
That crossing is the project's headline result.

### `run_phase5.py` — tactical behaviour

Steady cruise looks like Phase 3. The scenarios are where it shows:

**Cut-in** (`phase5_cutin.yaml`): at t≈28 s a car appears in the next lane,
draws level, then merges into the gap ahead of follower 1. Follower 1 should
**drop back** to give it room — opening from ~21 m to ~35 m — while followers 2
and 3 barely react. Console: `cutin_response` mode, detection within 750 ms.

**Emergency braking** (`phase5_emergency_brake.yaml`): at t=25 s the leader
brakes hard at 4 m/s² to a full stop. Expect all four trucks to stop **without
touching**, in a compressed but intact line. Console: reaction time 100–200 ms,
minimum gap positive throughout.

---

## 3b. If a run misbehaves, get the facts

```bash
python scripts/diagnose_run.py
```

Reads the newest run's per-tick telemetry and reports where each vehicle
actually went, what steering the leader was commanded, whether its lane query
succeeded, and the **earliest** tick at which anything went wrong. Paste the
whole output when reporting a problem: a console summary cannot distinguish a
failing lane query from a leader being steered off deliberately, and those need
opposite fixes.

For reference, a healthy offline run looks like this -- leader travelling in a
straight line with zero steering and zero cross-track error, followers holding
station:

```
  idx  rows          start x,y            end x,y     dist  max spd max thr
    0  1577     23.0,     0.0   1773.1,     0.0  1750.2m    22.2    0.94
    1  1577     -4.2,     0.0   1745.6,     0.0  1749.8m    22.2    0.85
    2  1577    -31.4,     0.0   1718.1,     0.0  1749.5m    22.3    0.85
```

Note that the offline lane is perfectly straight, so `steer` stays at 0.000 for
the whole run. **Steering is never exercised offline.** That is the single
biggest reason live behaviour has diverged from the reports.

## 3c. If it still misbehaves: the full-stack diagnostic

```bash
python scripts/diagnose_full.py
```

Runs a live simulation and instruments **every stage of the control chain
separately** — world stepping, leader motion, gap measurement versus ground
truth, setpoint, tracking error, controller command, pedal actuation, achieved
acceleration, speed, lateral tracking, governor interventions — then names the
**first** stage that disagrees with its input.

The stages are ordered by causality, so everything after the first failure is
usually a consequence of it. A summary table cannot distinguish "the gap is
measured wrongly" from "the controller responds wrongly to a correct gap"; this
does, and those need opposite fixes.

For reference, the offline model passes **19/19**:

```
follower 1 gap error: mean +0.028 m   (target 21.3 m)
follower 1 throttle : mean  0.551     saturated 0% of ticks
follower 1 cross-track: worst 0.10 m
```

Paste the whole output when reporting a problem.

## 4. Red flags — these mean something is genuinely wrong

| what you see | what it means |
|---|---|
| leader leaves the carriageway or hits a structure | the path or spawn selection is wrong; run `diagnose_spawn.py --scan` |
| followers only become visible when they collide | they are not tracking; check `assoc %` in Phase 2 |
| a peak deceleration above ~8 m/s² | not control output — that is a collision impulse |
| jerk in the hundreds or thousands of m/s³ | the same: an impact, not the controller |
| governor interventions in the hundreds after settling | the platoon is not holding; look at min gap |
| `min gap` negative | vehicles are overlapping, i.e. a collision |
| every phase reporting 0/8 criteria | one upstream failure is cascading; fix the earliest symptom first |

The distinction that matters: **large accelerations and jerks are consequences of
collisions, not causes of them.** Chase the first negative gap, not the biggest
number.

---

## 5. Honest limitations of the live view

- **Calibration is not yet done for your CARLA build.** The throttle map, the
  controller gains and the radar noise figure shipped here were fitted against
  an offline vehicle model. Spacing will be looser and less comfortable than the
  reports state until `calibrate_throttle.py` and `tune_gains.py` are re-run
  against your simulator. See `REPRODUCE.md` §5.
- **The reports' numbers come from the offline model**, not from live CARLA.
  Orderings should transfer; magnitudes will not. `docs/development/PHASE7.md` §4b lists the
  assumptions that turned out to be false on a real simulator.
- **No camera scripting.** Following the platoon is manual. A chase-camera would
  be a genuine improvement and is not implemented.
