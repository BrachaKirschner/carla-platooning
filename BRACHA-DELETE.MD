# Your CARLA Platoon Project — Compact Print Guide

Read this from top to bottom. It assumes you are new to CARLA, control systems, and this codebase. The aim is to help you understand the project well enough to run it, explain it, and reason about unexpected results. File paths are printed so you can find the code later.

## 1. The project in one page

A **platoon** is a line of vehicles that travel together. The first truck is the **leader**. Every other truck is a **follower**. Each follower tries to stay in its lane, keep a safe distance from the vehicle directly ahead, and react smoothly when that vehicle changes speed.

This project builds and evaluates a three-truck platoon in **CARLA**, a driving simulator. It contains:

| Part | Job |
|---|---|
| CARLA | Simulates roads, trucks, motion, collisions, radar, and time |
| Leader controller | Produces constant, step, sine, and braking speed profiles |
| Longitudinal controller | Chooses acceleration and braking to control the gap |
| Lateral controller | Steers along a route or the predecessor's path |
| Radar/LiDAR estimator | Converts noisy detections into range and relative speed |
| V2V channel | Simulates vehicle-to-vehicle messages, delay, loss, and outages |
| CACC | Adds the predecessor's communicated acceleration to normal feedback |
| Tactical state machine | Changes behaviour during cut-ins and communication loss |
| Safety supervisor | Overrides ordinary control when a collision risk is urgent |
| Evaluation code | Records telemetry and checks tracking, safety, comfort, and string stability |

The normal values are three trucks at 80 km/h, a 20 Hz simulation, and a desired gap based on

```text
desired gap = 8 m + 0.6 s × follower speed
```

At 80 km/h, speed is `80 / 3.6 = 22.22 m/s`, so the desired gap is

```text
8 + 0.6 × 22.22 = 21.33 m.
```

The project has two execution paths:

- **Live CARLA:** uses the real simulator, vehicle physics, roads, and sensors.
- **Offline model:** uses a simpler deterministic vehicle model. It is fast and useful for repeatable sweeps, but it does not prove identical behaviour in CARLA.

That distinction matters. The current offline verification passes 373 tests and reproduces 35/35 claims. The practical live CARLA scenarios also pass. The controlled live Phase 4 string-stability experiment remains inconclusive because the road and actuator conditions violate the experiment's validity checks. Never present an offline result as a live CARLA result.

## 2. The small amount of programming you need

Python code is divided into **modules** (files), **classes** (objects with data and behaviour), and **functions** (named operations). For example:

```python
error = measured_gap - desired_gap
acceleration = controller.update(error, dt)
```

`error` and `acceleration` are variables. `controller.update(...)` calls a method. `dt` is the duration of one simulation step.

The project often uses a `dataclass`: a compact class whose main purpose is to carry related values. A vehicle state may contain position, speed, acceleration, heading, and timestamp. Type hints such as `speed: float` document the expected value; Python does not turn that hint into a physical unit, so the programmer must still use metres, seconds, and radians consistently.

Important Python patterns in this code are:

- `if/elif/else`: choose behaviour according to current conditions.
- `for`: repeat an operation for each vehicle or sample.
- `None`: no value is currently available, common when a sensor has not produced a valid target.
- `try/finally`: guarantee cleanup even if a run fails.
- `deque`: a queue that stores recent sensor messages or path points.
- configuration objects: hold parameters so experiments can change settings without editing algorithms.

When reading a function, ask four questions: What enters? What state does it remember? What calculation does it perform? What does it return or change?

## 3. CARLA and simulation time

CARLA has a **server** and a **Python client**. The server renders the world and calculates physics. This project is the client: it connects to CARLA, loads a map, spawns vehicles and sensors, applies controls, advances time, and reads the results.

Useful CARLA terms:

| Term | Meaning |
|---|---|
| World | The active map and every actor in it |
| Actor | A vehicle, sensor, traffic light, or other simulated object |
| Blueprint | A template used to spawn an actor |
| Transform | Position plus rotation |
| Waypoint | A point on a road lane, including lane direction |
| Control | Throttle, brake, and steering sent to a vehicle |
| Tick | One simulation step |

The project normally runs with `dt = 0.05 s`, which is `1 / 0.05 = 20` ticks per simulated second. It uses **synchronous mode**: the world advances only when the client requests a tick. This makes the order repeatable and prevents a slow computer from silently changing simulated time.

One tick follows this basic sequence:

1. Read sensor messages that have arrived.
2. Send or receive V2V messages.
3. Update scenario actors such as a cut-in vehicle.
4. Control the leader.
5. Control followers from front to back.
6. Apply commands, advance CARLA, and record telemetry.

At shutdown the project destroys spawned actors and restores the previous world settings. Cleanup is essential because abandoned actors or synchronous settings can break the next run.

The main world lifecycle is in `src/platoon/simulation/simulation_manager.py`. Shared state records are in `src/platoon/core/types.py`.

## 4. Motion and geometry

The controller uses four basic quantities:

- Position `x` in metres.
- Velocity `v` in metres per second.
- Acceleration `a` in metres per second squared.
- Jerk `j`, the rate of acceleration change, in metres per second cubed.

For one short step:

```text
new speed ≈ old speed + acceleration × dt
new position ≈ old position + speed × dt
jerk ≈ (new acceleration - old acceleration) / dt
```

If acceleration changes from `0.2` to `0.7 m/s²` in `0.05 s`, raw jerk is `(0.7 - 0.2) / 0.05 = 10 m/s³`. That illustrates why tiny tick-to-tick acceleration noise produces very large raw jerk. The report therefore distinguishes raw physical jerk from filtered **comfort jerk**; the filter must be declared and applied consistently, not chosen after seeing a result.

The **bumper gap** is the empty road distance between the back of the vehicle ahead and the front of the follower. Centre-to-centre distance is larger because it includes half of each vehicle's length. The project uses bumper gap for spacing and safety.

Define relative speed as

```text
relative speed = speed_ahead - follower_speed.
```

It is positive when the gap is opening and negative when the follower is closing in. If the gap is `15 m` and relative speed is `-5 m/s`, a simple constant-speed time to collision is `15 / 5 = 3 s`. The safety code uses a better acceleration-aware calculation described later.

Vehicles turn, so global `x` and `y` differences alone are not a reliable forward gap. The code projects positions and velocities onto the vehicle or lane direction. Angles also need care: CARLA often supplies degrees while trigonometric functions expect radians.

## 5. How one truck is controlled

A CARLA truck accepts normalized commands:

- `throttle` from 0 to 1,
- `brake` from 0 to 1,
- `steer` from -1 to 1.

The high-level controller does not directly choose these values. It chooses a desired longitudinal acceleration in physical units. `src/platoon/control/mapper.py` converts that request into throttle or brake.

The mapper contains a simple vehicle model: engine force must overcome rolling resistance and aerodynamic drag, while braking produces negative acceleration. A small feedback correction compares requested and observed acceleration. The command is clipped to legal actuator ranges.

This separation is useful:

```text
spacing controller -> desired acceleration -> actuator mapper -> throttle/brake
```

The spacing controller can therefore reason in `m/s²` instead of depending on one truck's throttle response. Calibration estimates model coefficients from data, but a fitted model is accepted only if it improves prediction on held-out samples. The latest live candidate scored `0.7229 m/s²` RMS error versus `0.7136 m/s²` for the existing model, so it was correctly rejected.

The leader uses the same kind of speed-to-acceleration-to-actuator chain. Its speed profile may be constant, a step, a sine wave, or emergency braking. CARLA autopilot is disabled in controlled experiments because an independent traffic manager would change speed and steering for reasons outside the experiment.

## 6. Steering with Pure Pursuit

Longitudinal control manages speed and gap. **Pure Pursuit** manages steering. It chooses a point ahead on the desired path and turns toward it.

The lookahead distance grows with speed and is limited between 6 m and 30 m:

```text
lookahead = clamp(0.6 × speed, 6, 30) metres.
```

For a target point at distance `L` and angle `alpha` relative to the truck's forward direction, the bicycle-model steering angle is approximately

```text
steering angle = atan(2 × wheelbase × sin(alpha) / L).
```

The wheelbase is 4 m. If the target is straight ahead, `alpha = 0`, so steering is zero. A target to the left gives positive curvature; a farther target produces a gentler turn.

The leader follows a map route. A follower can use the path previously travelled by its predecessor. This is helpful on bends because the follower aims for the same road trace instead of merely pointing at the predecessor's current position and cutting the corner.

Read `src/platoon/control/path.py`, `planner.py`, and `lateral.py` for route storage, target selection, and steering. The main live diagnostic checks cross-track error, the sideways distance from the desired path.

## 7. Spacing policy and PID control

The project compares two spacing rules. **Constant distance** always requests the same gap. It is simple, but the available reaction time shrinks as speed rises. **Constant time headway** requests

```text
d_des = d0 + h × v_follower
```

where `d0 = 8 m`, `h = 0.6 s`, and `v_follower` is follower speed. This gives more room at higher speed.

Spacing error is defined as

```text
e = measured_gap - desired_gap.
```

A positive error means the follower is too far behind and should usually accelerate. A negative error means it is too close and should slow down.

The feedback controller is PID:

```text
a_feedback = kp × e + ki × integral(e) + kd × derivative_term
```

with `kp = 0.6`, `ki = 0.02`, and `kd = 1.4` in the main configuration.

The terms have different jobs:

- **P:** reacts to the present spacing error. Ten metres too far back produces more acceleration than one metre too far back.
- **I:** accumulates persistent error and removes a steady bias. It must be limited so it does not keep growing while the actuator is saturated.
- **D:** anticipates how the error is changing and adds damping.

Because `e = gap - d0 - h×v`, its derivative is

```text
de/dt = range_rate - h × follower_acceleration.
```

The implementation uses this physical expression instead of differentiating noisy gap samples. For example, if the gap is opening at `0.4 m/s`, follower acceleration is `0.5 m/s²`, and `h = 0.6 s`, then `de/dt = 0.4 - 0.6×0.5 = 0.1 m/s`.

Controller output is limited to `+1.5 m/s²`, `-4 m/s²` in ordinary operation, and `-7 m/s²` for emergency braking. Acceleration changes are also limited to reduce jerk. A speed governor prevents the follower from accelerating beyond its allowed speed simply because a large gap exists.

Read `src/platoon/control/spacing.py` for the policy and `longitudinal.py` for PID, filtering, limits, and anti-windup.

## 8. Sensors: turning detections into a usable gap

CARLA knows the exact state of every actor. That is **ground truth**. A realistic controller should instead use measurements and messages. Ground truth remains useful for scoring the estimator and verifying safety.

Sensors call Python asynchronously. Their callbacks put timestamped measurements into queues; the simulation consumes only data available at the current control time. This avoids accidentally using a future measurement.

Radar returns detections with range, angle, and radial velocity. Many objects may appear, so the system must decide which detections belong to the predecessor:

1. Reject points outside the forward field of view.
2. Convert polar measurements to useful coordinates.
3. Group nearby detections into clusters.
4. Score clusters using lane position, expected range, and track continuity.
5. Select the most plausible in-lane predecessor.

The closest radar points tend to hit the front surface of an object, and taking the minimum of several noisy points creates a statistical bias. The project corrects this **min-of-N bias**. In the controlled result, mean bias changed from `-0.0899 m` to `+0.0197 m`.

LiDAR association is implemented and can be selected with `estimation.perception_source`, but the reported experimental evidence is primarily radar-based. Treat LiDAR validation as incomplete rather than claiming that it has the same evidence.

The estimator uses a small Kalman filter. A convenient state is range and range rate:

```text
x = [range, range_rate]
```

Prediction over `dt` is roughly

```text
predicted_range = range + range_rate × dt
predicted_range_rate = range_rate.
```

The filter also predicts uncertainty. A new measurement corrects the prediction according to its noise: a precise measurement receives more weight; a noisy one receives less. This is better than blindly replacing the state and better than a fixed average because the weight changes with uncertainty and elapsed time.

If association fails briefly, prediction keeps the track alive. After enough missed observations, uncertainty grows and the system reports degraded confidence instead of pretending the estimate is current.

Read `src/platoon/sensors/base.py`, `radar.py`, and `factory.py`, followed by `src/platoon/estimation/association.py` and `sensor_estimator.py`.

## 9. V2V communication, fusion, and CACC

Sensors tell a follower what is happening nearby. **Vehicle-to-vehicle communication (V2V)** lets the predecessor send its own state directly. Messages include an identity, sequence number, timestamp, speed, acceleration, and related status.

The simulated channel can introduce latency, jitter, random packet loss, burst loss, and complete outages. The normal message rate is 10 Hz, nominal latency is 50 ms, the staleness threshold is 0.20 s, and the timeout is 0.50 s.

A message is not assumed to describe the present. If it was sent `0.10 s` ago with speed `20 m/s` and acceleration `1 m/s²`, a basic time alignment predicts

```text
current speed ≈ 20 + 1 × 0.10 = 20.1 m/s.
```

Extrapolation is capped. Extending an old message indefinitely would turn a past acceleration into a false present state.

**Fusion** combines local sensor evidence with communicated state. The project keeps the local range estimate central because a message cannot directly prove the current physical gap. Communication can improve speed and acceleration information, but its weight falls as messages become stale or inconsistent. Sequence numbers stop duplicate or out-of-order packets from moving the estimate backwards.

Normal adaptive cruise control (ACC) reacts after a spacing or relative-speed error appears. Cooperative adaptive cruise control (CACC) adds a feedforward term:

```text
a_command = a_feedback + kff × a_predecessor
```

If the predecessor starts accelerating at `1.0 m/s²` and `kff = 0.58`, feedforward immediately contributes `0.58 m/s²`; PID supplies the remaining correction. This earlier reaction can prevent disturbances from growing down the line.

The predecessor acceleration is filtered because raw communicated acceleration can be noisy. Feedforward is ramped in after communication recovers so one new packet cannot cause a sudden command jump. The final combined request is jerk-limited and actuator-limited. `kff` need not equal 1: delays, filters, vehicle dynamics, and feedback all affect the best closed-loop value.

During an outage, the system stops trusting stale feedforward, falls back toward sensor-based ACC, and increases the time headway from 0.6 s to 1.4 s. The larger gap buys reaction time while information quality is worse.

Read `src/platoon/comms/transmitter.py`, `channel.py`, `src/platoon/estimation/fusion.py`, and `src/platoon/control/cacc.py`.

## 10. Tactical modes and independent safety

The controller needs more than one fixed behaviour. A finite-state machine (FSM) gives each operating condition a named mode and explicit transitions. Typical modes include normal following, degraded following, cut-in response, emergency braking, and recovery.

A **cut-in** happens when another vehicle enters the gap. The association code must prefer the new nearer in-lane object even though the old predecessor has a longer tracking history. The tactical layer then changes target and spacing behaviour. Persistence rules require evidence for more than a single noisy tick, while hysteresis and minimum dwell time prevent rapid switching between modes.

The safety supervisor is separate from the ordinary controller. It checks actual risk after the normal acceleration command has been calculated. For relative acceleration `a_rel`, relative speed `v_rel`, and current gap `g`, predicted collision time solves

```text
g + v_rel × t + 0.5 × a_rel × t² = 0.
```

The smallest positive real solution is an acceleration-aware TTC. If there is no positive root, the current constant-acceleration prediction does not contain a collision.

The main emergency conditions use a 2 s TTC threshold and a 4 m gap threshold, with persistence over two ticks. Once triggered, emergency braking can reach `-7 m/s²`. A 0.5 s hold prevents immediate release; safer conditions must remain for the release period. A 2 m abort gap marks a severe safety failure.

This layer is deliberately independent. If the estimator, CACC term, or PID command is wrong, the safety supervisor can still override it. It does not guarantee safety under every physically possible event: a sufficiently late cut-in, impossible braking demand, or bad sensor association can still defeat the system.

Read `src/platoon/control/fsm.py` and `safety.py`.

## 11. A complete follower tick

The central orchestration is in `src/platoon/agents/platoon_agents.py` and `src/platoon/agents/platoon.py`. For each follower, one tick is conceptually:

```text
predecessor path -> receive V2V -> predict estimator -> process sensors
-> fuse available state -> choose tactical mode and spacing policy
-> calculate PID/CACC acceleration -> map to throttle/brake
-> run safety override -> calculate steering -> apply -> log
```

Imagine this snapshot:

```text
dt                     = 0.05 s
follower speed         = 22.0 m/s
measured bumper gap    = 24.0 m
measured range rate    = -0.5 m/s
follower acceleration  = 0.2 m/s²
predecessor acceleration from V2V = 0.8 m/s²
```

First compute desired gap:

```text
d_des = 8 + 0.6 × 22 = 21.2 m
e     = 24.0 - 21.2 = +2.8 m
de/dt = -0.5 - 0.6 × 0.2 = -0.62 m/s
```

Ignoring the small integral for this example:

```text
P = 0.6 × 2.8      = +1.68 m/s²
D = 1.4 × (-0.62) = -0.868 m/s²
feedback           = +0.812 m/s²
feedforward        = 0.58 × 0.8 = +0.464 m/s²
combined           = +1.276 m/s²
```

The follower is too far back, but the gap is already closing, so the derivative term prevents an aggressive catch-up. The predecessor's positive acceleration adds an early feedforward response. Limits, filters, and jerk constraints are then applied. The mapper translates the result into throttle. The safety supervisor may replace it if TTC is dangerous, and Pure Pursuit supplies steering independently.

Notice what each source contributes:

- Radar: physical gap and relative motion.
- V2V: predecessor intent and acceleration.
- PID: correction of observed spacing error.
- Feedforward: earlier response before error grows.
- Mapper: commands the simulated actuator.
- Safety: final collision-risk override.

## 12. Code map and reading order

Do not read the repository alphabetically. Use this order:

| Step | File | What to learn |
|---:|---|---|
| 1 | `src/platoon/core/types.py` | Names and units shared by the project |
| 2 | `src/platoon/config.py` and scenario YAML files | Default parameters and experiment changes |
| 3 | `src/platoon/simulation/simulation_manager.py` | CARLA connection, spawning, ticks, cleanup |
| 4 | `src/platoon/control/spacing.py` | Desired gap calculation |
| 5 | `src/platoon/control/longitudinal.py` | PID feedback and limits |
| 6 | `src/platoon/control/mapper.py` | Acceleration to throttle/brake |
| 7 | `src/platoon/control/path.py`, `planner.py`, `lateral.py` | Path following and Pure Pursuit |
| 8 | `src/platoon/agents/platoon_agents.py` | How one leader or follower combines the parts |
| 9 | `src/platoon/sensors/` | Sensor creation and raw measurements |
| 10 | `src/platoon/estimation/association.py`, `sensor_estimator.py` | Target selection and filtering |
| 11 | `src/platoon/comms/` and `estimation/fusion.py` | Messages, impairment, and fusion |
| 12 | `src/platoon/control/cacc.py` | Feedforward controller |
| 13 | `src/platoon/control/fsm.py`, `safety.py` | Tactical transitions and emergency override |
| 14 | `src/platoon/agents/platoon.py` | Whole platoon tick order |
| 15 | `src/platoon/analysis/string_stability.py` | Frequency-response measurement |
| 16 | `scripts/` and `tests/` | Experiment entry points and expected behaviour |

When you open a file, find the main class, its constructor, then its public `update`, `tick`, or `step` method. Follow only the functions called from that path. This keeps helper code from hiding the main idea.

## 13. Configuration, scenarios, and evidence

Parameters belong in configuration so a run can be reproduced. The main scenario describes the map, vehicles, timing, leader profile, controller gains, sensors, communication, safety thresholds, and output directory. Command-line overrides are useful for one controlled change, such as varying `kff`, while preserving the rest of the scenario.

Important normal values:

| Setting | Value |
|---|---:|
| Simulation step | 0.05 s (20 Hz) |
| Platoon size | 3 vehicles |
| Target speed | 80 km/h = 22.22 m/s |
| Initial gap | 20 m |
| Standstill gap | 8 m |
| Normal headway | 0.6 s |
| Degraded headway | 1.4 s |
| PID | `kp=0.6`, `ki=0.02`, `kd=1.4` |
| Phase 4 feedforward | `kff=0.58` |
| Maximum acceleration | 1.5 m/s² |
| Normal/emergency deceleration | 4 / 7 m/s² |
| Comfort jerk target | at most 1.0 m/s³ |

Every run should save enough evidence to audit it: resolved configuration, seed, time-series telemetry, summary metrics, and plots. A seed makes random loss or noise repeatable, but CARLA can still vary slightly because of scheduling and physics details.

Telemetry is the history of the experiment. Useful columns include time, position, speed, acceleration, gap, desired gap, error, estimated range rate, message age, control mode, desired acceleration, throttle, brake, steering, safety override, and sensor validity.

Never judge a controller only from a final pass/fail line. Inspect the signals that created the result. A large gap could come from poor control, a wrong measurement, speed saturation, a curve, a cut-in, or an invalid experiment.

## 14. What the experiments test

The project is built in phases so later claims depend on earlier checks:

| Phase | Question |
|---|---|
| 0 | Does the simulation pipeline run deterministically and save evidence? |
| 1 | Can ideal-state followers track spacing and speed? |
| 2 | Can radar-based perception estimate the predecessor accurately? |
| 3 | Does V2V fusion help, and does the system degrade safely during loss? |
| 4 | Does CACC stop a disturbance from growing down the platoon? |
| 5 | Can the tactical and safety layers handle cut-ins and emergency braking? |
| 6 | Do ablations and repeated seeds support the design conclusions? |

An **ablation** removes or changes one component while keeping the rest fixed. Comparing CACC with `kff=0` tests the contribution of feedforward. Comparing time headway with constant distance tests the spacing policy. This is stronger evidence than showing one successful run.

Metrics include mean and peak spacing error, speed tracking, minimum gap, TTC, safety interventions, comfort jerk, perception RMSE, association rate, message age, actuator saturation, and computation time. A settling interval is excluded only when the experiment defines it in advance; otherwise startup transients can be hidden unfairly.

### String stability

A follower can be individually stable yet the platoon can be string unstable. Suppose every truck eventually returns to its desired gap, but each truck reacts more strongly than the one ahead. The disturbance grows down the line, which is dangerous for a long platoon.

Phase 4 gives the leader a sine-wave speed disturbance. For a known angular frequency `omega`, a measured signal `y(t)` is fitted as

```text
y(t) ≈ A cos(omega t) + B sin(omega t) + C
amplitude = sqrt(A² + B²).
```

Using whole sine periods reduces leakage from cutting a cycle in the middle. Adjacent gain is

```text
gain_i = follower_amplitude_i / predecessor_amplitude_i.
```

The worst gain over the tested frequency band must be at most 1.0. A gain of `0.8` means the disturbance shrinks by 20%; `1.2` means it grows by 20%.

The measurement is meaningful only if the intended input actually reached the vehicles and the controller stayed in the intended operating region. The experiment therefore checks:

- input amplitude gain between 0.9 and 1.1,
- actuator saturation below 1%,
- enough complete periods after settling,
- a route suitable for longitudinal excitation,
- consistent sampling and declared filtering.

This is not a convenient way to discard bad results. It distinguishes controller dynamics from a truck that physically cannot reproduce the requested input. Saturated motion measures the combined controller, actuator, and road constraint, not the intended linear frequency response.

## 15. Current results, stated honestly

### Offline verification

The complete offline suite currently reports:

- `373/373` automated tests passed.
- `35/35` verification claims reproduced.
- ACC at 0.6 s headway: worst gain `1.074`, so it is string unstable.
- CACC with `kff=0.58`: worst gain `0.993`, just below the `1.0` limit.
- CACC worst comfort jerk: `0.71 m/s³`, below `1.0`.
- Robustness result: gain `0.996`, comfort jerk `0.76 m/s³`.
- A calibrated actuator model improved the stand-in model's prediction error and recovered its coefficients closely.
- During the V2V outage test, the platoon widened its gap and remained safe.
- Phase 6 found fewer safety interventions with time headway than with constant distance and lower peak error with CACC than without feedforward.

These results are evidence for the controller and analysis under the offline model. They are not a claim that CARLA has exactly the same transfer response.

### Live CARLA acceptance

The practical live scenarios pass their current acceptance checks:

| Scenario | Result |
|---|---|
| Phase 0 pipeline | 10/10 checks |
| Phase 1 steady cruise | 25/25; mean gap errors 0.143 m and 0.156 m |
| Phase 1 lateral tracking | worst cross-track 0.30 m and 0.33 m |
| Phase 3 measured-state run | 5/5; range RMSE 0.165 m and 0.145 m |
| Phase 5 normal | 4/4; minimum gap 20.72 m; p99 comfort jerk 0.98 m/s³ |
| Phase 5 cut-in | 5/5; detection 0.35 s; minimum gap 4.50 m |
| Phase 5 emergency brake | 5/5; reaction 250 ms; minimum gap 9.30 m |

### The unresolved live Phase 4 result

One live Town04 run measured ACC gain `1.241` and CACC gain `1.480`. It also showed follower saturation of `15.9%` and `18.2%`, far above the allowed `1%`. A lower-amplitude probe reduced saturation to `6.7%`, but input gain was only `0.890`, below the required `0.9`; comfort jerk was `1.61 m/s³`.

Those numbers cannot support a valid live string-stability claim. Town04 includes an interchange and substantial steering, and the trucks could not reproduce the intended longitudinal sine cleanly. The failure is real as an end-to-end result under those conditions, but it does not isolate CACC's small-signal string gain. The correct response is to keep the result visible and redesign the live experiment: use a sufficiently long straight or purpose-built road, allow settling and full periods, choose an amplitude the leader and followers can track without saturation, and retain the same predeclared gain and jerk thresholds.

### Limits you should say clearly

- Offline dynamics are simpler than CARLA vehicle physics.
- The offline CACC margin is small: `0.993` is a pass, but it is close to 1.0.
- Live Phase 4 has not yet produced a valid controlled frequency-response result.
- LiDAR is selectable in code but lacks the same validation evidence as radar.
- Safety is demonstrated for the tested scenarios, not mathematically guaranteed for every road event.
- Results use a short three-vehicle platoon; longer strings could reveal additional effects.
- CARLA does not establish safety on a real road.

These limits make the report more credible because they state exactly what the evidence covers.

## 16. Running and checking the project

Run commands from the repository root. Start CARLA before a live scenario. The exact supported commands are maintained in `README.md` and `docs/REPRODUCE.md`; use those files rather than inventing a command from memory. Common entry points are under `scripts/`, including the full verifier:

```powershell
python scripts\verify_all.py
```

Before a run, confirm:

1. The intended Python environment is active and contains the CARLA package.
2. CARLA is listening on the configured host and port.
3. No previous process has left the world in an unexpected synchronous state.
4. The selected scenario and overrides are visible in the printed resolved configuration.
5. The output directory will not mix results from different runs.

After a run, preserve the console summary and generated artifacts. Check that simulated duration, tick count, scenario hash, map, controller gains, seed, and execution mode match what you intended.

### Diagnose failures in causal order

Use this sequence instead of immediately retuning PID:

1. **World timing:** Did every tick advance exactly once? Is `dt` correct?
2. **Leader/input:** Did the leader move and reproduce the requested profile?
3. **Geometry:** Is bumper gap calculated along the correct direction?
4. **Measurement:** Does estimated gap agree with ground truth within the expected sensor error?
5. **Setpoint:** Does desired gap equal the configured spacing policy?
6. **Controller sign:** Does a positive gap error request acceleration?
7. **Actuation:** Does actual acceleration follow desired acceleration? Is throttle or brake saturated?
8. **Lateral motion:** Did a bend or poor path tracking contaminate a longitudinal test?
9. **Safety/mode:** Did an override or degraded mode intentionally replace the ordinary command?
10. **KPI:** Only then interpret mean error, jerk, or string gain.

Examples:

| Symptom | Likely checks |
|---|---|
| All gaps drift larger | leader speed, follower speed cap, actuator saturation |
| Only later followers drift | predecessor tracking, accumulated delay, string amplification |
| Gap estimate jumps | association switch, timestamp order, sensor sign convention |
| Large jerk spikes | acceleration noise, switching, saturation, emergency override |
| CACC worse than ACC | message age, acceleration sign, `kff`, filtering, invalid excitation |
| Frequent mode changes | hysteresis, persistence, noisy threshold input |
| Good offline, poor live | actuator model mismatch, road geometry, CARLA sensor timing |

## 17. How to explain the design to your professor

Good answers connect a design choice to the problem it solves and then acknowledge its limit.

**What did you build?**  
A modular three-truck platoon in CARLA. The followers use time-headway spacing, PID feedback, Pure Pursuit steering, radar-based estimation, simulated V2V communication, CACC feedforward, tactical modes, and an independent safety override. The project includes offline and live evaluation.

**Why time headway?**  
It makes the gap grow with speed. At 80 km/h the configured rule requests 21.33 m. A fixed 30 m gap may be excessive at low speed yet provide less reaction time as speed increases. The ablation also showed more safety interventions for constant distance under the tested conditions.

**Why PID?**  
The controlled variable is spacing error, PID is understandable and cheap, and each term has a physical role. P corrects current error, I removes persistent bias, and the derivative term damps closing or opening motion. The code adds anti-windup, physical acceleration limits, filtering, and a speed governor because bare textbook PID is insufficient for a vehicle.

**Why is the derivative `range_rate - h×acceleration`?**  
The error is `gap - d0 - h×speed`. Differentiating it gives the rate of gap change minus `h` times follower acceleration. It uses physical signals directly and avoids a noisy numerical derivative of gap.

**Why CACC?**  
ACC reacts after predecessor motion changes the gap or relative speed. V2V acceleration gives an earlier signal, so feedforward can reduce amplification down the platoon. It complements feedback; it cannot replace local sensing because messages may be delayed or lost.

**Why is `kff` 0.58 rather than 1?**  
The full closed loop includes feedback, filters, delay, actuator dynamics, and jerk limiting. A unit copy of predecessor acceleration is not automatically optimal. The controlled offline sweep found that 0.58 was the smallest tested stabilising gain while maintaining comfort.

**Why radar plus a Kalman filter?**  
Radar directly measures range and radial velocity but produces noisy points and clutter. Association selects the likely predecessor; the Kalman filter combines motion prediction and measurements according to uncertainty and survives short gaps in detection.

**How do you know ground truth did not leak into sensor control?**  
The measured-state path obtains range and range rate through the sensor estimator and fusion interfaces. Ground truth is logged separately for evaluation. The architecture and tests compare the two so accidental truth use can be detected.

**Why simulate packet loss and latency?**  
Real communication is not instantaneous or perfect. Delay, loss, burst loss, and outages test whether fusion rejects stale data and whether the controller falls back safely. During degradation the project removes stale feedforward and increases headway.

**What makes the safety layer different from the controller?**  
PID/CACC optimizes ordinary tracking and comfort. The safety supervisor independently checks gap and predicted TTC, then overrides the command when collision risk crosses persistent thresholds. Separating them reduces dependence on one algorithm.

**How is string stability measured?**  
The leader receives a sine disturbance. Least-squares projection extracts each vehicle's amplitude at the commanded frequency, and adjacent amplitude ratios give gain. The worst gain across frequencies must not exceed 1.0. Input tracking and saturation checks determine whether the experiment is valid.

**Did CACC pass in CARLA?**  
The practical CARLA acceptance scenarios pass. The CACC string-stability threshold passes in the controlled offline model at 0.993. The attempted live Town04 frequency sweep was invalid because of heavy saturation and insufficient input reproduction, and its raw gains were poor. A valid live Phase 4 result still requires a better test road and excitation.

**Is filtered comfort jerk misleading?**  
No, provided it is declared before evaluation and raw jerk remains available. Raw finite differences are extremely sensitive to tick-scale physics noise; filtered jerk better represents the motion felt over a human-relevant time scale. Emergency events and filtering settings must still be reported.

**Is the system safe?**  
It remained safe under the defined tests, including cut-in, communication outage, and emergency braking. That is empirical evidence within CARLA and the offline model, not a proof for arbitrary traffic or real trucks.

**What would you improve next?**  
First, build a valid live Phase 4 route and repeat the predeclared frequency sweep. Then validate LiDAR to the same standard as radar, test longer platoons and more vehicle models, and perform broader robustness studies before discussing real-road use.

## 18. Formula sheet and glossary

### Core formulas

```text
km/h to m/s:                 v_mps = v_kmh / 3.6
time-headway gap:            d_des = d0 + h v
spacing error:               e = measured_gap - d_des
error derivative:            de/dt = range_rate - h a_follower
PID feedback:                a_fb = kp e + ki integral(e) + kd de/dt
CACC command:                a_cmd = a_fb + kff a_predecessor
finite-difference acceleration: a = (v[k] - v[k-1]) / dt
finite-difference jerk:       j = (a[k] - a[k-1]) / dt
constant-speed TTC:           TTC = gap / closing_speed
accelerated collision model:  gap + v_rel t + 0.5 a_rel t² = 0
Pure Pursuit steering:        delta = atan(2 L_wheelbase sin(alpha) / lookahead)
harmonic amplitude:           amplitude = sqrt(A² + B²)
adjacent string gain:         G_i = amplitude_i / amplitude_(i-1)
RMSE:                         sqrt(mean((estimate - truth)²))
```

### Terms

| Term | Plain meaning |
|---|---|
| ACC | Gap control using local feedback |
| CACC | ACC plus cooperative information, especially acceleration feedforward |
| Ego vehicle | The vehicle whose controller or sensor is being discussed |
| Predecessor | Vehicle immediately ahead of a follower |
| Ground truth | Exact simulator state used for evaluation |
| Association | Choosing which sensor detection belongs to the target |
| Fusion | Combining measurements or messages into one estimate |
| Feedforward | Acting from a known input before an error develops |
| Feedback | Acting from measured error |
| Headway | Desired time component of the spacing rule |
| Saturation | A requested command reaches a physical or configured limit |
| Anti-windup | Preventing the PID integral from growing uselessly during saturation |
| TTC | Predicted time until collision under an assumed motion model |
| String stability | Disturbances do not grow from one vehicle to the next |
| Cross-track error | Sideways distance from the intended path |
| FSM | Explicit operating modes and transition rules |
| KPI | A numerical measure used to judge a run |
| RMSE | Root mean squared estimation error |
| Ablation | Controlled comparison with one component removed or changed |

## 19. Final self-check

Try to answer these without looking back. The compact answers follow.

1. At 80 km/h, what gap does the normal policy request?
2. Why can a follower have stable gap recovery but the platoon still be string unstable?
3. What does a positive spacing error mean in this project?
4. Why does the derivative term include follower acceleration?
5. What information comes from radar, and what extra information comes from V2V?
6. Why should stale V2V acceleration not remain active?
7. What does the Kalman filter do during one predict/update cycle?
8. Why is association necessary before filtering?
9. Why does the safety supervisor run after ordinary control?
10. What makes a Phase 4 frequency-response run invalid?
11. Which result is offline-only, and which main behaviours passed live CARLA?
12. If a follower is too far behind while already closing quickly, how do P and D compete?
13. What should you inspect before changing PID gains?
14. Why was the new live actuator calibration rejected?
15. What is the most honest conclusion about the project today?

### Answers

1. `80/3.6 = 22.22 m/s`; `8 + 0.6×22.22 = 21.33 m`.
2. Each follower may settle eventually while amplifying the temporary disturbance passed to the next follower.
3. The measured gap is larger than desired, so the follower is behind.
4. Desired gap changes with follower speed; differentiating the complete error gives `range_rate - h×acceleration`.
5. Radar gives local range and relative motion. V2V supplies timestamped predecessor state and acceleration for earlier response.
6. It describes the past and could continue a manoeuvre that has already ended.
7. Prediction advances state and uncertainty; update corrects them with the new measurement according to noise.
8. A filter cannot help if it is updating from the wrong object.
9. It independently checks the final proposed action and can override failures elsewhere.
10. Poor input reproduction, too much saturation, too few full periods, bad sampling, or a route that contaminates the longitudinal excitation.
11. The precise Phase 4 gain pass is offline. Live steady following, measured-state estimation, outage handling, cut-in, and emergency braking acceptance scenarios pass.
12. P accelerates because the gap is large; D reduces that acceleration because the gap is already closing.
13. Timing, leader input, geometry, measurement, setpoint, signs, actuation, lateral motion, and active safety/mode overrides.
14. Its held-out RMS prediction error, `0.7229`, was worse than the existing model's `0.7136`.
15. The project has a well-tested modular implementation and strong offline evidence plus successful practical CARLA scenarios. A valid live string-stability measurement and equivalent LiDAR validation remain future work.

If you can derive the spacing equation, trace one follower tick, explain every row in the code map, and defend the boundary between offline and live evidence, you understand the core of the project.
