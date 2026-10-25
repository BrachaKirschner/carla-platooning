# Cooperative Truck Platooning in CARLA

## 1. Project scope

The project controls one leader and one to four follower trucks in CARLA. Each
follower tracks the vehicle directly ahead. The main goals are to maintain a
safe gap, stay in lane, respond to disturbances, and limit disturbance growth
along the platoon.

The evaluated operating conditions are clear daytime driving on long highway
sections with matched vehicle models. The scenarios do not include general
traffic. A scripted cut-in vehicle is used to test one specific interaction.

The project uses predecessor following. Follower 1 follows the leader, follower
2 follows follower 1, and so on. V2V messages also include the leader where the
configured topology permits it, but the implemented CACC law uses the immediate
predecessor's acceleration.

## 2. System design

### 2.1 Simulation pipeline

Every synchronous simulation tick uses the same order:

1. poll radar, IMU, GNSS, and collision sensors;
2. transmit and receive V2V messages;
3. estimate ego and predecessor state;
4. choose the target gap, target speed, and behaviour mode;
5. calculate longitudinal acceleration and steering;
6. convert acceleration to throttle or brake;
7. apply the independent safety check;
8. write telemetry.

V2V transmission for the whole platoon happens before follower updates. This
prevents update order from bypassing the configured communication delay.

The main stages use Python protocols and configuration-selected implementations.
This allows the experiments to exchange the estimator, planner, controller, or
safety layer without changing the rest of the pipeline.

### 2.2 Spacing policy

Two policies are implemented.

Constant distance:

```text
desired_gap = D
```

Constant time headway:

```text
desired_gap = d0 + h * v
```

Here, `d0` is the standstill distance, `h` is the time headway, and `v` is
the follower speed. The main scenarios use `d0 = 8 m` and `h = 0.6 s`, which
gives a target gap of 21.33 m at 80 km/h.

### 2.3 PID longitudinal controller

The PID controller outputs desired acceleration in m/s²:

```text
e     = measured_gap - desired_gap
a_des = kp * e + ki * integral(e) + kd * de/dt
```

For constant time headway, the error derivative is calculated as:

```text
de/dt = range_rate - h * ego_acceleration
```

This avoids differentiating a noisy gap measurement. The controller includes
conditional-integration anti-windup, acceleration limits, output filtering, and
a jerk limit. A speed governor prevents a large positive gap error from causing
the follower to exceed its configured speed cap.

### 2.4 CACC feedforward

CACC adds the predecessor's communicated acceleration:

```text
a_des = PID(e) + kff * predecessor_acceleration
```

The term is enabled only when the state estimate contains valid V2V data. The
acceleration is low-pass filtered before use because forwarding measurement
noise can amplify jerk down the platoon.

### 2.5 Actuator mapping

The controller produces acceleration, while CARLA accepts throttle and brake.
The mapper uses a speed-dependent longitudinal model:

```text
tractive(v) = min(a_max_0, specific_power / max(v, epsilon))
coast(v)    = -(roll_c0 + drag_c2 * v²)
a(u, v)     = coast(v) + u * tractive(v)
a(b, v)     = coast(v) - b * brake_authority
```

The equations can be inverted for throttle `u` or brake `b`. A small PI
correction uses measured acceleration to compensate for model error. Hysteresis
near the coasting point prevents rapid switching between throttle and brake.

### 2.6 Lateral control

Followers use Pure Pursuit. A breadcrumb path is built from the predecessor's
recent positions and resampled at a fixed distance. The controller chooses a
lookahead point and calculates curvature:

```text
curvature = 2 * lateral_offset / lookahead_distance²
steering  = atan(wheelbase * curvature)
```

The lookahead distance increases with speed, and steering rate is limited. The
leader follows CARLA lane waypoints. This part must be tested in CARLA because
the offline road model does not represent the full map geometry.

### 2.7 Perception and estimation

Radar returns are processed in four steps:

1. reject ground and roadside clutter;
2. apply a curvature-aware lane gate;
3. cluster nearby returns;
4. select the predecessor using track continuity.

Choosing the nearest return from a noisy cluster creates a negative range bias.
The implementation corrects this with an order-statistic estimate based on the
cluster size and radar noise. A constant-velocity Kalman filter estimates gap
and range rate.

The fused estimator keeps the gap radar-derived and uses V2V for predecessor
speed, acceleration, and intent. Messages are extrapolated from their source
timestamp to the current time, with extrapolation limited by the configured
staleness threshold. If communication is lost, the planner gradually increases
the target headway.

### 2.8 Tactical behaviour and safety

A finite-state machine covers normal following, gap opening and closing,
joining, cut-in response, degraded communication, emergency braking, abort, and
standstill. Minimum dwell times and separate entry/exit thresholds prevent mode
chatter.

The safety controller is independent of the normal controller. It estimates
time to collision using relative motion and can replace the requested command
with stronger braking. Safety commands are held briefly and released gradually
to avoid one-tick brake changes.

## 3. Differences from the assignment brief

### 3.1 Spacing policy

The brief specifies a 30 m constant-distance gap. That policy is implemented and
tested in `configs/scenarios/brief_constant_distance_30m.yaml`, but it is not
the default because it was unstable under the tested leader speed change.

| Metric | Constant distance | Time headway |
|---|---:|---:|
| mean absolute gap error | 49.92 ± 0.67 m | 0.098 ± 0.001 m |
| peak absolute gap error | 117.75 ± 0.10 m | 0.629 ± 0.006 m |
| minimum gap | 3.00 ± 2.76 m | 17.56 ± 0.01 m |
| safety interventions per run | 310.2 ± 45.2 | 0 |
| peak deceleration | 7.72 m/s² | 1.82 m/s² |

The time-headway policy is therefore used for the main controller experiments.
The required 30 m case remains available as a comparison.

### 3.2 Sensor choice

The brief specifies LiDAR. The final follower estimation path uses radar. Radar
directly provides range and range rate, which are the two main longitudinal
measurements. LiDAR support is partly implemented in the schema and association
code, but it is not connected to the final estimator. This means the project
does not fully meet the LiDAR requirement. It also limits the evaluation of
occlusion and dense lateral geometry.

GNSS is logged, and IMU acceleration and yaw rate are used, but ego pose comes
from the simulator. Full GNSS/IMU dead reckoning is outside the project scope.

## 4. Experimental method

All random components derive their seeds from one master seed. Component names
are hashed with BLAKE2b, which gives stable seeds across Python processes.
Conditions in an ablation use the same repetition seeds, so comparisons are
paired.

Metrics are calculated from saved telemetry after a settling interval. The raw
settling samples remain in the CSV file. Mean metrics use Student's t intervals
for the small sample sizes. Peak metrics use percentile bootstrap intervals.
A coverage test measured 94.6% coverage for the t interval at `n = 5`; the
small-sample bootstrap coverage was 87.8%, so intervals for peak values may be
optimistic.

The Phase 4 frequency-response experiment projects physical spacing error onto
the leader excitation frequency. A run is valid only if:

- the leader realizes 90-110% of the commanded amplitude;
- controller-command saturation is below 1%;
- pedal saturation is below 1%;
- the requested frequency completes successfully.

The controller still receives its noisy fused estimate. Ground truth is used
only by the evaluator.

## 5. Results

Unless a result is explicitly labelled as live CARLA, it comes from the offline
vehicle model.

### 5.1 Gap control

Three vehicles at 80 km/h with a 0.6 s headway:

| Scenario | Measurement | Result |
|---|---|---:|
| steady cruise | mean gap error | -0.011 m |
| steady cruise | peak absolute gap error | 0.033 m |
| leader step, follower 1 | peak absolute gap error | 1.784 m |
| leader step, follower 2 | peak absolute gap error | 1.571 m |

These results meet the 2 m mean-error and 5 m peak-error targets.

### 5.2 Perception and V2V

Replacing the ground-truth estimator with radar produced:

| Measurement | Result |
|---|---:|
| gap estimate RMS error | 0.0245 m |
| gap estimate bias | +0.0230 m |
| predecessor association | 100% |
| mean absolute gap error | 0.011 -> 0.015 m |

V2V information age was 50-150 ms, with a mean near 99 ms. In the tested
configuration, V2V had little effect on the gap estimate itself. Its main
control benefit came from the acceleration feedforward.

During a total V2V outage from 40 s to 55 s, the followers increased their
headway from 0.6 s to 1.4 s and returned after communication recovered. Under
30% burst loss, V2V remained usable on 90.9% and 93.4% of follower ticks.

### 5.3 String stability

The final controlled experiment used five vehicles, 80 km/h, a 0.6 s headway,
10 Hz V2V with 50 ms latency, and excitation from 0.0667 to 0.25 Hz on a
seam-free 10 km straight offline road.

| Controller | `kff` | Worst adjacent-pair gain | Worst comfort jerk |
|---|---:|---:|---:|
| ACC | 0.00 | 1.074 | below 1.0 m/s³ |
| CACC | 0.58 | 0.993 | 0.71 m/s³ |

The acceptance limits were gain at most 1.0 and comfort jerk at most
1.0 m/s³. A three-seed robustness sweep measured a worst CACC gain of 0.996 and
worst jerk of 0.76 m/s³. Leader input gain was 0.941-1.036 and pedal saturation
was at most 0.3%.

The earlier values of 4.418 gain and 6.84 m/s³ jerk came from three experiment
problems: the long window crossed a synthetic road-loop seam, the leader did
not realize the requested sinusoid, and the high-frequency response was close
to the sensor-noise level. The corrected experiment changed the road, input
tracking, and validity checks. It did not change the acceptance thresholds.

An exploratory 0.05 Hz point remains mildly unstable at about 1.03. That point
is below the assignment's tested band.

### 5.4 Tactical scenarios

Offline cut-in detection occurred 0.50 s after the intruder entered the lane.
Follower 1 opened its gap and no collision occurred.

In the emergency-braking scenario, the leader applied 4 m/s² for 3 s. The
follower reaction time met the 300 ms requirement, the minimum gap remained
positive, and no collision occurred.

### 5.5 Ablation study

Five paired repetitions were used for each condition.

| Comparison | Main result |
|---|---|
| ground truth vs radar | radar added about 0.072 m mean absolute gap error |
| ACC vs CACC | peak gap error fell from 2.648 m to 0.627 m |
| constant distance vs time headway | peak gap error fell from 117.75 m to 0.627 m |
| fixed planner vs FSM on a benign step | no practically meaningful difference |
| no governor vs TTC governor under hard braking | minimum gap rose from 2.63 m to 3.07 m, but the interval was wide |

The planner result is expected for a normal leader step because the FSM remains
in its ordinary following state. Its useful behaviour is shown by the cut-in
and emergency scenarios.

### 5.6 Live CARLA acceptance results

These runs used CARLA 0.9.16 and Town04 on 21-22 October 2026.

| Run | Result | Selected measurements | Saved run |
|---|---:|---|---|
| Phase 0 infrastructure | 10/10 | 300 clean 20 Hz ticks; all actors removed | `20261021-191217_phase0_foundation_7569ce65` |
| Phase 1 steady cruise | 25/25 | mean gap error 0.143/0.156 m; max cross-track 0.30/0.33 m | `20261022-150825_phase1_steady_cruise_23c8830c` |
| Phase 3 radar + V2V | 5/5 | gap RMSE 0.165/0.145 m; V2V use 100% | `20261022-220012_phase3_steady_cruise_0e271b4e` |
| Phase 5 normal following | 4/4 | minimum gap 20.72 m; jerk p99 0.98 m/s³ | `20261022-220211_phase5_fsm_cruise_750795cc` |
| Phase 5 cut-in | 5/5 | detection 0.35 s; minimum gap 4.50 m | `20261022-220941_phase5_cutin_9b091834` |
| Phase 5 emergency brake | 5/5 | reaction 250 ms; minimum gap 9.30 m | `20261022-221220_phase5_emergency_brake_c3951bee` |

The live Phase 4 run is archived but is not a valid frequency-response result.
Its measured gains were 1.241 for ACC and 1.480 for CACC. Pedal saturation was
15.9% and 18.2%, and Town04 introduced a large interchange disturbance. A
lower-amplitude probe still had 6.7% pedal saturation, input gain 0.890, and
comfort jerk 1.61 m/s³. These runs fail the experimental-validity conditions
from Section 4, so they cannot confirm or reject live string stability.

A live actuator calibration was also rejected because its held-out RMS error
was 0.7229 m/s², worse than the existing model's 0.7136 m/s².

## 6. Verification

`python tests/run_tests.py` currently runs 373 tests. They cover configuration,
geometry, controllers, perception, communication, safety, telemetry, statistics,
and complete offline scenarios.

`python scripts/verify_all.py` reproduces 35 reported claims. It includes tests
of the gain estimator against synthetic signals with known gains and checks the
statistical interval coverage before using those methods on experiment results.

Figures in `docs/figures/` are generated by
`python scripts/make_figures.py`.

## 7. Limitations and future work

- The valid string-stability measurement is offline and covers one speed,
  headway, platoon size, and frequency band.
- A live Phase 4 experiment needs a long straight route and an actuator
  operating point with less than 1% saturation.
- The stored actuator model is fitted to the offline plant. The passing live
  scenarios use online adaptation, but the coefficients should not be presented
  as a CARLA identification.
- Low-frequency stability below 0.0667 Hz has not been achieved.
- LiDAR is not connected to the follower estimator.
- Lateral breadcrumbs and ego pose use simulator state.
- General traffic, adverse weather, and occlusion are not evaluated.
- The communication model omits interference, congestion, distance-dependent
  loss, and message authentication.
- The ablations vary one factor at a time and use only five repetitions.
- CARLA behaviour can vary between simulator sessions and hardware. Phase 0
  detects the observed low-throttle stall and aborts rather than recording a
  misleading result.

The next useful work is a live actuator calibration on stable hardware followed
by a Phase 4 run on a purpose-built straight OpenDRIVE map.
