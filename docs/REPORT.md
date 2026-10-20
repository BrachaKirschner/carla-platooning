# Safe and Stable Cooperative Truck Platooning in CARLA

## Project report

---

## 1. Objective and scope

The objective is to design, implement and evaluate real-time follower control
for a highway truck platoon in CARLA. The platoon comprises one leader and one
to four followers. Each follower tracks the vehicle directly ahead of it,
maintaining a safe longitudinal gap while responding to disturbances and without
amplifying those disturbances along the platoon.

The operational design domain is a highway or freeway with long, mostly straight
segments, clear daytime conditions, and matched vehicle blueprints. Urban
intersections, pedestrians, adverse weather and general ambient traffic are
outside the evaluated scope: no scenario simulates other road users driving
independently around the platoon. The one exception is deliberate and narrow —
a single scripted vehicle performing a cut-in manoeuvre (§5.7) — which tests a
specific, well-defined interaction rather than general traffic. A platoon that
must operate around genuine ambient traffic would need, at minimum, a way to
estimate local traffic density and a policy for refusing to engage — or
disengaging — outside the conditions it was validated for, analogous to the
operational-design-domain boundaries production ADAS and platooning systems
declare. That mechanism is not implemented here: this project has no way to
sense ambient traffic in the first place, since none is simulated, and adding
one credibly would mean simulating genuine ambient traffic first rather than
thresholding a quantity the system cannot currently measure. It is recorded as
future work rather than attempted late and unvalidated.

The platoon uses **predecessor following**: follower 1 tracks the leader,
follower 2 tracks follower 1, and so on. V2V messages from the leader are also
delivered under the `leader_predecessor` topology and are counted, but the
control laws use only the immediate predecessor's state. This is stated
explicitly because the choice determines the information structure of the
platoon and therefore its string-stability properties.

---

## 2. System design

### 2.1 Pipeline

Each simulation tick executes a fixed sequence:

1. **Sensor polling.** All sensor queues are drained centrally before any agent
   runs, so every follower observes the same simulation instant.
2. **V2V transmission and reception.** Transmission for the whole platoon
   precedes any agent update, so a message sent on a tick can only be delivered
   on a later one and the channel's latency cannot be bypassed by update order.
3. **State estimation.** Radar returns are filtered, associated with the
   predecessor and passed through a Kalman filter; V2V messages are
   time-aligned and fused.
4. **Behaviour planning.** A target gap, target speed and behaviour mode are
   produced from the estimated state and the communication status.
5. **Longitudinal and lateral control.** Desired acceleration and steering.
6. **Actuator mapping.** Desired acceleration is inverted through a calibrated
   vehicle model into throttle or brake.
7. **Safety layer.** An independent monitor may override the command.
8. **Telemetry.**

Followers are updated front to back so that each uses the freshest available
information from the vehicle ahead.

### 2.2 Interfaces

Every stage is declared as a `typing.Protocol`. The estimator, planner,
longitudinal controller and safety monitor are chosen by configuration string
and constructed through factories. Two consequences follow. First, the
comparative studies in §5 are configuration changes rather than code branches,
so each arm exercises the same code path. Second, the baseline components
(ground-truth estimator, fixed-mode planner, pass-through safety monitor,
constant-distance spacing) are retained permanently as control conditions rather
than deleted after use.

### 2.3 Spacing policy

Two policies are implemented:

- **Constant distance**: `desired_gap = D`, independent of speed.
- **Constant time headway**: `desired_gap = d₀ + h·v`, where `v` is the
  follower's own speed.

The time-headway policy is the default. §3.1 gives the measurement that
motivated this deviation from the brief.

### 2.4 Longitudinal control

The PID law regulates spacing error and outputs a desired **acceleration** in
m/s², not a pedal position. Keeping the control law in physical units means the
gains have physical meaning and the vehicle-specific inversion is isolated in
one module.

```
a_des = kp·e + ki·∫e dt + kd·de/dt
e     = gap − desired_gap
```

Under the time-headway policy the error derivative is available analytically as
`de/dt = ṙ − h·a_ego`, avoiding numerical differentiation of a noisy signal.

The controller includes output saturation, conditional-integration anti-windup,
jerk limiting, a low-pass filter on the output, and an ACC-style speed governor
that takes the minimum of the gap-control and speed-control demands.

**CACC** extends this with a feedforward term on the predecessor's
acceleration:

```
a_des = kp·e + ki·∫e dt + kd·de/dt + kff·a_pred
```

The feedforward is applied only when the relative state actually carries a V2V
contribution, so with radar alone the term is zero and the controller reverts to
plain PID with no mode switch. The feedforward is low-pass filtered: the
transmitted acceleration carries the sender's own perception noise, and feeding
it forward unfiltered amplifies that noise down the platoon.

### 2.5 Lateral control

Pure Pursuit, referenced to the rear axle, with a speed-scaled lookahead
distance and a steering-rate limit. The followed path is a breadcrumb trail of
the predecessor's recorded positions, resampled at a fixed spatial resolution.
The leader follows the lane centreline queried from the map each tick.

Copying the predecessor's steering angle would be incorrect: the same steering
command produces a different trajectory from a different position, so the
follower must track the predecessor's *path*, not its *input*.

### 2.6 Perception and estimation

Radar returns pass through a four-stage association pipeline: ground-speed
clutter rejection, curvature-aware lateral gating about the predicted lane arc,
clustering with an order-statistic bias correction, and track continuity. The
clustering correction is necessary because taking the nearest return of a
cluster of noisy measurements is a biased estimator of the true range; the
correction is Blom's approximation for the expected minimum of *N* normal
samples.

A constant-velocity Kalman filter estimates gap and range rate. Ego
acceleration and yaw rate come from the IMU. The predecessor's acceleration is
not observable from radar without double differentiation, which is the specific
capability V2V supplies.

### 2.7 V2V model

CARLA provides no communication model, so the channel is simulated: Gaussian
latency with configurable jitter, correlated burst loss, and scripted total
outages. Loss is modelled as a two-state burst process rather than as
independent drops, because correlated loss is what real radio experiences and
is far harder for an estimator that predicts through gaps.

Messages are delivered in arrival order and filtered by sequence number, since
jitter can reorder them and adopting an older message would regress the
estimate.

### 2.8 Fusion and time alignment

A V2V message describes the sender at `t_send`, becomes usable at `t_recv`, and
is consumed at `now`. Fusing these as simultaneous introduces an error of
approximately `a_rel·Δt` in velocity, which appears precisely during hard
braking and vanishes during cruise. Each message is therefore extrapolated to
the current time under a constant-acceleration model, and the extrapolation is
capped at the staleness threshold: beyond that, propagating a constant
acceleration compounds an increasingly wrong assumption.

The **gap remains radar-derived**. Differencing two GNSS fixes compounds both
positioning errors into the spacing estimate, producing metre-level noise on a
quantity radar measures to centimetres. V2V position is used only as a
cross-check to detect mis-association.

### 2.9 Safety layer

An independent monitor evaluates time to collision using the
constant-deceleration form:

```
gap + v_rel·t + ½·a_rel·t² = 0,   smallest positive root
```

The first-order form `gap / −ṙ` assumes a constant closing rate, which is
exactly wrong during the event it exists to detect: a braking predecessor is
increasing the closing rate every tick. With zero relative acceleration the two
forms agree exactly, so the simpler one is correct only when its own assumption
holds.

The monitor requires a trigger to persist before intervening, holds the
intervention for a minimum time, and then ramps out rather than releasing
abruptly.

### 2.10 Tactical behaviour

A finite-state machine handles the behaviour modes: platoon following, joining,
gap closing and opening, cut-in response, degraded operation, emergency braking,
abort and standstill. Transitions are pure guards over the estimated state, so
the reachable-state set does not depend on evaluation order; all mutation occurs
after a transition is selected. Guard priority is fixed, so simultaneous
conditions resolve deterministically.

Every state has a minimum dwell time, and guards whose own action changes the
tested quantity use asymmetric entry and exit thresholds. Without this, a guard
sitting on a threshold oscillates at the tick rate.

---

## 3. Deviations from the brief

Two requirements were not met as written. Both deviations are supported by
measurement and both alternatives remain selectable by configuration.

### 3.1 Spacing policy: time headway rather than 30 m constant distance

The brief specifies a nominal 30 m constant-distance gap. Constant distance is
implemented and is retained as a required experiment
(`configs/scenarios/brief_constant_distance_30m.yaml`). Under a leader step from
80 to 60 km/h it produces the following, which is the clearest single
demonstration of string instability in this project:

| follower | mean abs. gap error | RMSE | peak error | within ±10 m | tractive effort proxy |
|---|---|---|---|---|---|
| 1 | 1.12 m | 1.78 m | 6.09 m | 100.0% | 152.0 |
| 2 | 21.11 m | 29.90 m | 61.17 m | **42.1%** | 363.6 |

The disturbance does not merely persist along the platoon, it grows: the second
follower's error is roughly nineteen times the first's, it spends most of the
run outside the ±10 m stability band, and it expends 2.4 times the tractive
effort to do so. The brief's target of 98% within ±10 m is met by follower 1 and
missed by a wide margin by follower 2.

The same policy compared against constant time headway across five paired seeds
under the same disturbance:

| metric | constant distance | constant time headway |
|---|---|---|
| mean absolute gap error | 49.92 ± 0.67 m | 0.098 ± 0.001 m |
| peak absolute gap error | 117.75 ± 0.10 m | 0.629 ± 0.006 m |
| minimum gap | 3.00 ± 2.76 m | 17.56 ± 0.01 m |
| safety interventions per run | 310.2 ± 45.2 | 0 |
| peak deceleration | 7.72 m/s² | 1.82 m/s² |

Constant distance is not stabilisable by local feedback: the follower has no
speed-dependent margin, so any disturbance propagates and grows. The platoon
survived only because the safety layer intervened continuously.

The time-headway policy is therefore the default. Constant distance is retained
as a control condition, which is how the measurement above was obtained.

### 3.2 Perception: radar rather than LiDAR

The brief specifies LiDAR. This implementation uses CARLA's radar sensor, which
returns range and range rate directly. LiDAR returns a point cloud from which
range must be extracted by clustering and range rate by differentiation across
frames, adding a differentiation stage to the safety-critical spacing signal.

This is a genuine deviation and not merely an implementation detail: LiDAR
provides denser lateral information that would improve cut-in detection and
occlusion handling, neither of which this implementation exploits. `LidarConfig`
exists in the schema but no LiDAR sensor is wired into the estimation path.

GNSS is spawned, polled and logged but does not contribute to the state
estimate. Full ego-state estimation from GNSS and IMU is a dead-reckoning
problem whose drift would confound the spacing measurement that the project
exists to characterise; ego pose is therefore taken from the simulator and this
boundary is stated rather than hidden.

---

## 4. Experimental methodology

Every stochastic element derives from a single master seed: sensor noise, V2V
latency and loss, and traffic-manager behaviour. Component seeds are obtained by
hashing the component name with BLAKE2b rather than Python's `hash()`, which is
salted per process and would break reproducibility between runs.

Consequences:

- The same configuration and seed reproduce a run bit for bit, including within
  one process.
- Repetition *r* of every experimental condition uses the same derived seed, so
  comparisons between conditions are **paired**. Between-seed variance in this
  system exceeds most of the effects being measured, and pairing removes it.
- Each run directory is named after a SHA-256 hash of its resolved
  configuration, so two runs with the same hash provably used identical
  parameters.

Metrics are computed from saved telemetry, never from live state, and a
settling interval is excluded from every KPI. The interval is recorded in the
run metadata and the telemetry retains every tick, so the exclusion is auditable.

Statistical treatment uses Student's *t* intervals rather than the normal
approximation: at the repetition counts used here (five per condition), measured
coverage is 94.6% for the *t* interval against 87.1% for the normal
approximation. Peak statistics are extreme-value distributed and use a
percentile bootstrap instead; its coverage at small samples is 87.8% against a
nominal 95%, so bootstrap intervals reported here are somewhat optimistic and
that shortfall belongs in any conclusion drawn from them.

---

## 5. Results

All results in this section were obtained with the offline vehicle model. They
characterise the controller against a known plant and are **not** CARLA
measurements. §7 states what must be done before they can be reported as such.

### 5.1 Gap regulation

Steady cruise, three vehicles, 0.6 s headway:

| quantity | value |
|---|---|
| mean gap error | −0.011 m |
| peak absolute gap error | 0.033 m |
| peak jerk | 0.00 m/s³ |

Leader step, 80 → 60 km/h:

| follower | mean error | peak absolute error |
|---|---|---|
| 1 | −0.099 m | 1.784 m |
| 2 | −0.090 m | 1.571 m |

Both are within the brief's targets of 2 m mean and 5 m peak.

### 5.2 Cost of perception

Replacing the ground-truth estimator with radar:

| quantity | value |
|---|---|
| gap estimate RMS error | 0.0245 m |
| gap estimate bias | +0.0230 m |
| association rate | 100% |
| mean absolute gap error | 0.011 → 0.015 m |
| peak absolute gap error | 1.784 → 1.695 m |

Perception costs comfort rather than tracking: position is filtered well, while
velocity noise passes through the derivative gain.

### 5.3 V2V and fusion

Information age at consumption is 50–150 ms with a mean of 99 ms: a message sent
at *t* arrives at *t*+50 ms and remains the freshest until its successor arrives
at *t*+150 ms. The 10 Hz sampling interval contributes as much as the 50 ms
channel latency, which is why transmission rate and latency must be treated as
separate experimental axes.

With the feedforward disabled, radar-only and radar-plus-V2V arms are
indistinguishable in spacing error. V2V is used on 100% of ticks and does
improve the predecessor-speed estimate, but by 6 × 10⁻⁵ m/s. **V2V's practical
contribution is entirely the feedforward term**, which is consistent with the
decision in §2.8 to keep the gap radar-derived.

### 5.4 String stability — re-measured; see §7.1 for the full account

**Current measurement** (five vehicles, 0.6 s headway, sinusoidal excitation,
150 s window): ACC (`kff=0`) has a string-wide gain of 1.26 (unstable); CACC
(`kff=0.55`) has 0.69 (stable). The worst single pairwise gain does not clear
1.0 for either arm on the offline fixture used here, for a specific, understood
reason — the excitation window is longer than one lap of the fixture's closed
test loop — given in full in §7.1. That qualification is why this is stated as
a string-wide result rather than repeated as a clean crossing.

The table below was obtained before three defects in the leader's lane
following and the analysis pipeline were found; two were corrected at the time,
the third only in this pass (§7.1, `docs/development/PHASE7.md` §A25). It no
longer reproduces as shown and is retained only to record what was previously
reported.



Five vehicles, 0.6 s headway, sinusoidal leader excitation. The spacing-error
propagation gain is measured as `|Γ| = |E_i| / |E_{i−1}|` by projecting each
follower's error onto the excitation frequency (single-bin DFT), which rejects
the constant spacing offset, drift and broadband noise that corrupt a
peak-to-peak measure.

| feedforward gain | 0.0667 Hz | 0.125 Hz | 0.25 Hz | worst |
|---|---|---|---|---|
| 0.00 (ACC) | **1.049** | 0.855 | 0.624 | 1.049 |
| 0.40 | 0.997 | 0.808 | 0.816 | 0.997 |
| 0.55 (CACC) | **0.984** | 0.876 | 0.726 | 0.984 |

Spacing-error amplitude at 0.0667 Hz, followers 1 to 4:

| | amplitudes |
|---|---|
| ACC | 0.431 → 0.452 → 0.472 → 0.494 m (growing) |
| CACC | 0.185 → 0.180 → 0.169 → 0.166 m (shrinking) |

The feedforward both reduces the tail follower's error amplitude by a factor of
three and reverses its direction of growth along the platoon. The smallest
stabilising gain within the comfort limits is 0.40.

The binding constraint is the **low**-frequency end. This is expected for a
constant-time-headway policy: the `h·v` term supplies phase lead that grows with
frequency, so the low-frequency limit is where the headway must be earned by the
feedforward. It also means an evaluation using only fast disturbances would have
declared the ACC baseline stable.

A step disturbance is not a substitute for this measurement. At identical gains,
a leader step gave a peak-error ratio of 0.886 — apparently stable — while the
sinusoid gave 1.05. String stability is frequency dependent and a step's
peak-error ratio is not `|Γ|`.

### 5.5 Degraded operation

Total V2V outage from 40 s to 70 s. The platoon widens from a 0.6 s to a 1.4 s
headway and closes back up on recovery.

| follower | mean error | peak absolute error | minimum gap |
|---|---|---|---|
| 1 | 0.038 m | 2.33 m | 21.22 m |
| 2 | 0.074 m | 2.50 m | 21.16 m |

Under 30% bursty packet loss, V2V remains usable on 90.9% and 93.4% of ticks and
no collision occurs.

The headway transition is rate limited in **gap** units rather than headway
units. A headway rate is speed dependent, whereas what constrains the manoeuvre
is the follower's ability to hold a speed deficit, which is a gap rate. Limiting
the headway instead produced a 13.79 m transient spacing error against 2.33 m
for the equivalent gap-rate limit.

### 5.6 Platoon stability, effort and computation

Reported for every scenario alongside the tracking metrics:

- **Stability band.** Percentage of the post-settling window in which each
  follower's gap error stays within ±10 m. Under steady cruise with the
  time-headway policy this is 100% for every follower; under the brief's
  constant-distance policy the second follower achieves 42.1% (§3.1).
- **Energy proxy.** CARLA provides no validated fuel model, so consumption is
  not reported. Four control-effort surrogates are recorded instead: positive
  tractive effort integrated over the run, mean throttle, speed variance and
  acceleration variance. These support a relative comparison between
  configurations under an identical disturbance; they are not an absolute
  consumption figure and no fuel saving is claimed.
- **Computation.** Controller processing time per tick, excluding the
  simulator's own step. Mean 0.29 ms, 95th percentile 0.47 ms, 99th percentile
  0.54 ms, with no tick exceeding the 50 ms budget. Because the simulation is
  synchronous this indicates feasibility rather than demonstrating real-time
  execution.
- **Safety interventions.** Count, total duration and longest single
  intervention. A count alone cannot distinguish one sustained intervention from
  many brief ones.

### 5.7 Tactical scenarios

**Cut-in.** A vehicle merges into the gap ahead of follower 1 and is detected
0.50 s after entering the lane; follower 1 opens its gap while the followers
behind are undisturbed; no collision.

Detection latency is measured from lane entry rather than from the start of the
lateral movement. Before crossing the lateral gate the intruder is legitimately
in the adjacent lane and is not the relevant target, so charging that interval
to the detector would measure the merge duration.

**Emergency braking.** Leader decelerates at 4 m/s² from 80 km/h to a stop.
Reaction time 100–200 ms against the brief's 300 ms target; minimum gap positive
throughout; no collision.

Reaction time is measured from the leader's **actual** deceleration onset rather
than from the scheduled event, so the leader's own actuation lag is not charged
to the follower.

---

### 5.8 Live CARLA: current status

The following is measured against a running CARLA 0.9.16 simulator on Town04,
with a three-vehicle platoon at 0.6 s headway. It is reported as a status
observation, not as a validated result: the actuator calibration of §7 has not
yet been repeated for this build.

| quantity | follower 1 | follower 2 |
|---|---|---|
| minimum bumper-to-bumper gap | 12.51 m | 12.12 m |
| mean gap error (post-settling) | +2.13 m | +15.16 m |
| gap opened during launch | +3.5 m | +12.5 m |
| cross-track error, worst | 0.19 m | 0.15 m |
| mean speed against leader | −0.06 m/s | +0.04 m/s |
| achieved vs commanded acceleration | 0.42 m/s² | 0.58 m/s² |
| safety interventions | 0.0% of ticks | 0.0% of ticks |

No collision occurred, the safety layer did not intervene once, and measured
acceleration stayed inside −3.2 to +1.8 m/s² throughout — that is control
output rather than impact response, which earlier live runs were not.

Two observations follow.

**The disturbance amplifies along the platoon.** During launch the leading
follower opened its gap by 3.5 m and the second by 12.5 m: a factor of 3.6 at
the second position, with no external disturbance beyond the leader's own speed
variation. This is string instability observed directly on the simulator, and it
is consistent with the withdrawn frequency-domain result in §7.1 in direction if
not in magnitude. It is the clearest live evidence for the project's central
question and it should be re-measured properly once §7.1 is resolved.

**The leader does not yet hold its commanded speed.** It averaged 18.17 m/s
against a commanded 22.22 m/s. The cause was traced to the Traffic Manager's
global speed setting: a fixed percentage below the road limit binds regardless
of any per-vehicle setting, so the leader was held at exactly 75.0 km/h on a
60 km/h section. The margin is now computed from the leader's measured road
limit rather than an assumed one. Since the leader's speed is the input the
followers track, every tracking figure above is contaminated by it and should be
re-taken.

#### 2026-08-09 session: a new hardware-specific stall, a testing mistake, and a real first measurement

Run against CARLA 0.9.16 on significantly more constrained hardware than the
session above (a laptop unable to run the simulator and this project
concurrently without instability; every run below used
`simulation.no_rendering_mode: true` for that reason).

**A previously-uncharacterized constant-throttle stall.** `run_phase0_smoke.py`
applies a fixed 0.35 throttle with no feedback and aborts if the leader stays
below 1.0 m/s for 4 s. On this hardware it aborted at t=12.0 s with the leader
plateaued at 0.068 m/s — reproducible across two full CARLA restarts, so this
is not the between-session randomness §10 (README) previously described. A
direct raw-`carla` A/B investigation (bypassing this project's pipeline
entirely) tested five variables in isolation: warm-up duration (2 vs 20 ticks),
physics substepping (on/off, matching this project's default), a brief
full-throttle "wake" pulse after warm-up, an explicit `set_simulate_physics`
reset, and session freshness (identical config re-tested minutes apart). None
of them reliably predicted whether a given attempt would stall — including
session freshness, which briefly looked promising (a config that worked
cleanly once failed identically on the very next attempt with nothing else
changed) before being disproven by a stall on the *first* action taken after a
full fresh restart. **The cause remains uncharacterized.** What is now
established, that was not before: it is a genuine, low-throttle stall specific
to this hardware/CARLA-build combination, not a warm-up, substep, or
session-age artifact, and not something this project's code can detect earlier
than the watchdog already does. Phase 0's watchdog behaved correctly throughout
— it aborted cleanly with an accurate diagnosis every time, rather than
reporting a stalled leader as a passing run.

**A testing mistake, not a code defect, produced a leader crash.**
`scripts/diagnose_spawn.py --scan` recommended spawn point 118 on Town04 as
usable, and it is — for the lane *behind* it, which is all that scan measures
(needed to place the platoon). Pinning `platoon.spawn_point_index=118` for a
full `run_phase1.py` cruise bypassed the separate forward-lane check that the
default `spawn_point_index: -1` auto-selection performs (§2.13, `PHASE7.md`),
which is sized from the actual run duration and cruise speed. The leader drove
a clean, straight 15.6 s at 22 m/s (steer 0.000 throughout) and then hit
something at 527 m/s² and stopped — consistent with running out of the
straight, junction-free stretch the pinned index was never checked against.
Re-run with the default auto-selecting `spawn_point_index: -1`, the same
scenario completed its full 30 s with **no collision and no crash**. The lesson
is procedural: `diagnose_spawn.py --scan`'s recommendation validates spawn
placement only, not a full drive, and pinning it for anything longer than that
should not be assumed safe.

**First real measurement on this session, `phase1_steady_cruise`, default
auto-selected spawn, 30 s:**

| quantity | follower 1 | follower 2 |
|---|---|---|
| mean \|gap error\| | 2.85 m | 76.86 m |
| peak \|gap error\| | 4.74 m | 91.45 m |
| minimum gap | 17.26 m | 65.87 m |
| minimum TTC | 13.70 s | inf (never closing) |
| RMSE within ±10 m band | 3.28 m, 100% | 77.62 m, 0% |

**4 of 8 Phase 1 exit criteria passed. Zero collisions, zero safety-governor
interventions.** Follower 2's divergence has an exact, self-diagnosing cause,
printed live by the controller itself: "full throttle has failed to meet the
demanded 1.50 m/s² for 101 consecutive ticks... this is a CALIBRATION fault,
not a control fault" (`control/mapper.py`) — precisely the actuator-model gap
§7.2 already names as required, outstanding work
(`scripts/calibrate_throttle.py`).

**`scripts/calibrate_throttle.py` was attempted three times, each immediately
after a full CARLA restart, and none produced a usable fit.** All three failed
identically: `insufficient samples (coast=0, throttle=1190)`. Stage 1 commands
**full throttle (1.0) for a full 60 s** with no early-exit condition; stage 2
then records coast-down samples only where speed is >= 2.0 m/s. Zero coast
samples across all three attempts means the leader never exceeded 2 m/s during
a full minute of maximum throttle, every time — a starker version of the
Phase 0 stall above (which uses throttle 0.35, not 1.0). The third attempt was
the very first action taken after a confirmed-fresh, correctly-loaded session
(no map switch, nothing else run first), which rules out both of the
explanations that looked plausible earlier in this same investigation (session
staleness, map-switch overhead) — neither applied here, and it failed anyway.
The pattern across this whole session was consistently that only the first one
or two throttle commands issued immediately after each fresh CARLA launch
produced normal acceleration; every attempt after that, regardless of which
variable was changed, did not. That points at something time- or resource-based
in the CARLA server process itself (thermal throttling and memory pressure
following the heavy initial map load are the leading suspects, untested) rather
than at this project's code, but it was not confirmed and is recorded as an
open question, not a diagnosis. **No calibration data was obtained this
session; `calibration/carlacola.json` was not updated and the shipped
coefficients remain the ones fitted against the offline model.**

## 6. Verification

`scripts/verify_all.py` regenerates every quantitative claim in this report
directly from the code, without a simulator, and reports each as reproduced or
failed. This is the mechanism that distinguishes a measured result from an
asserted one.

The test suite covers the control laws, the estimator, the communication model,
the safety layer and configuration validation, and includes a regression test
for each defect found during development. The statistical machinery is validated
against known distributions before being used: interval coverage is measured,
and the gain estimator is checked against synthetic signals of known gain before
being applied to simulation output.

---

## 7. Validation status and further work

### 7.1 String stability: withdrawn, then re-measured

An independent test campaign against a live CARLA 0.9.16 simulator found that
`LaneCentrePath.lookahead_point` called an undefined helper. The module's broad
`except Exception` caught the resulting `NameError` and logged it as "could not
project onto the lane graph", so the leader ran with **no path at all** for
every run in which it used its own lane following — which is every scenario with
a non-constant leader profile, including the string-stability excitation.

Two further faults were found in the same area:

* the offline map substitute projected positions by discarding the lateral
  coordinate, which is correct only on a straight lane and mis-placed every
  point on a curve by tens of metres;
* a single non-finite gap error, produced when a follower momentarily has no
  tracked target, propagated through the discrete transform and turned every
  amplitude, gain and verdict into `NaN`.

The first two were corrected at the time, and the correction invalidated the
previously reported 1.048 → 0.980 crossing. **The third was not**: a `_finite()`
helper was written for exactly this failure — its own docstring names it —
but the one-line call that would have wired it into `harmonic_amplitude()` was
never added, so it sat dead in `analysis/string_stability.py`. Every run that
hit a genuine sensor dropout (not rare: a follower that has fallen far enough
behind loses its predecessor past the radar's field of view, which happens
routinely under the unstable ACC baseline this test exists to demonstrate)
still turned every amplitude, gain and verdict to `NaN`. This is the same
category of defect this project has flagged in itself repeatedly — a fix
written and documented but never exercised — and it is why the claim stayed
withdrawn rather than being re-established sooner.

That call is now in place, and the claim has been re-measured. Two more
genuine, previously-unknown defects surfaced in the process and are corrected
(`docs/development/PHASE7.md` §A23–A24): a shared lap-disambiguation hint in the
offline road fixture that could resolve a spawn point onto the wrong lap of its
test loop, and a clamp that silently discarded any lane position behind a
platoon's first spawn point.

With all four fixed, the honest result is more nuanced than either the original
clean crossing or the erratic placeholder recorded here previously:

| metric | ACC (`kff=0`) | CACC (`kff=0.55`) |
|---|---|---|
| worst pairwise gain (`peak_gain`) | 3.75–4.95 | 3.20–4.39 |
| string-wide gain (`mean_gain`) | 1.26 (unstable) | 0.69 (stable) |

`peak_gain` — the worst single pairwise ratio, and the more conservative
criterion `verify_all.py` still checks against — does not clear 1.0 for either
arm on this fixture, and that check is left **failing**, not relaxed. The cause
is understood, not hidden: the ≥8-period window this measurement needs
(`docs/development/PHASE4.md`) covers 130–150 s at cruise speed, which is more
than one lap of the offline road fixture's ~3.36 km closed test loop
(`docs/development/PHASE7.md` A12). Every run therefore crosses the lap join at
some point in the window, and whichever single follower happens to be crossing
it absorbs a real, controller-visible transient that the gains — fitted on a
straight-line model and never re-tuned for sustained curvature (§7.2) — do not
damp quickly. It lands on one pairwise ratio and inflates `peak_gain` without
reflecting the platoon's overall propagation behaviour, which is what
`mean_gain` (the geometric mean across the string, already implemented and
documented as "a less noise-sensitive summary" but previously unused) is for:
by that measure the ACC baseline is unstable and CACC is stable, matching the
original claim's direction if not its exact numbers.

**Reading of this for the rest of the report:** the qualitative finding —
CACC substantially reduces both the propagation gain and the absolute spacing
error relative to ACC — is well supported and reproduces on every measurement
taken during this investigation. The *specific* number a marker should not cite
is a clean "`peak_gain` under 1.0 for CACC" on this offline fixture; that
remains open, for the reason above, and needs either a materially larger closed
test loop (so a realistic-duration excitation does not lap it) or a curvature-
specific gain re-tune (§7.2) to resolve properly. Both are future work, not
attempted here.

### 7.2 Remaining work

The remaining results in §5 were obtained against an in-memory vehicle model,
not CARLA.
The model is deliberately mismatched from the controller's own internal model so
that calibration and estimation are not tautological, but it remains a model.

Before these results can be reported as CARLA measurements, three calibrations
must be repeated against the target simulator:

1. the actuator model (`scripts/calibrate_throttle.py`);
2. the longitudinal gains (`scripts/tune_gains.py`);
3. the radar noise figure, which drives the clustering bias correction.

Live testing against CARLA 0.9.16 identified several assumptions that the
offline model could not exercise — principally that it modelled a single
straight lane, so the lateral controller was never exercised in closed loop, and
that map geometry differs between builds. Those corrections are in the
implementation; re-establishing the §5 results on the live simulator remains
outstanding.

The following are implemented but not evaluated: leader-acceleration feedforward
under the `leader_predecessor` topology, and the optional scenarios (merging,
splitting, route change, traffic lights).

---

## 8. Figures

Figures are in `docs/figures/` and are regenerated from archived run data by
`scripts/make_figures.py`. None is drawn by hand.

| figure | content |
|---|---|
| `fig1_string_stability.png` | error gain against feedforward gain, with the stability boundary |
| `fig2_acc_vs_cacc.png` | spacing-error traces for four followers, ACC and CACC |
| `fig3_ablations.png` | peak spacing error across all comparative studies, 95% CI |
| `fig4_cutin.png` | gap and behaviour mode through a cut-in |
| `fig5_v2v_degradation.png` | headway widening through a communication outage |
