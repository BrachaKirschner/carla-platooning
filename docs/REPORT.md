# Cooperative Truck Platooning in CARLA

**Author:** Bracha Kirschner

**Repository:** [github.com/BrachaKirschner/carla-platooning](https://github.com/BrachaKirschner/carla-platooning)

## 1. Project overview

This project controls one leader truck and up to four follower trucks in CARLA.
The followers use local sensors and simulated V2V messages to maintain their
gap and follow the road.

The main question is whether CACC can reduce the way a speed disturbance grows
as it moves through the platoon. The project also checks normal gap control,
sensor use, communication loss, emergency braking, cut-ins, and leaving or
rejoining the platoon.

The main tests use CARLA 0.9.16, Town04, clear weather, and matched truck models.
General road traffic is not included. The cut-in vehicle follows a scripted
path.

## 2. System design

Each simulation step follows this order:

1. read the sensors;
2. receive V2V messages;
3. estimate the state of the truck ahead;
4. choose the target speed and gap;
5. calculate acceleration and steering;
6. apply the safety check;
7. save telemetry.

### 2.1 Gap and speed control

The main spacing rule is:

```text
desired gap = minimum distance + time headway * speed
```

The normal settings are an 8 m minimum distance and a 0.60 s headway. This gives
a target gap of about 21.3 m at 80 km/h.

A PID controller uses the gap error and relative speed to calculate the required
acceleration. Limits on acceleration, jerk, and maximum speed prevent sudden or
unrealistic commands.

CACC adds the acceleration of the truck ahead when a recent V2V message is
available:

```text
command = PID output + feedforward * predecessor acceleration
```

If communication is lost, the feedforward term is removed and the requested
headway is gradually increased.

### 2.2 Sensors and estimation

Radar is used in the main configuration because it provides both distance and
relative speed. Returns outside the expected lane are removed, and nearby
returns are grouped before selecting the truck ahead.

LiDAR is also supported. It estimates distance from a point cluster. Because
CARLA LiDAR has no Doppler channel, the state filter infers relative speed from
the sequence of range innovations rather than trusting a noisy one-frame
difference.

The sensor result is filtered before it is used by the controller. V2V messages
provide the speed and acceleration of the truck ahead but do not replace the
local distance sensor.

### 2.3 Steering and safety

The leader follows CARLA lane waypoints. Followers use a Pure Pursuit controller
and a short path made from the positions of the truck ahead.

A separate safety check watches time to collision. It can request stronger
braking than the normal controller. A state machine handles normal following,
V2V loss, joining, cut-ins, emergency braking, and leaving the platoon.

## 3. Experiments

The project uses both a small offline model and live CARLA tests. The offline
model is useful for repeatable controller comparisons. CARLA is used for the
final vehicle, sensor, steering, and safety tests.

The main scenarios are:

- steady driving;
- a step or sine change in leader speed;
- ACC compared with CACC;
- temporary and complete V2V loss;
- emergency braking;
- a vehicle cutting into the gap;
- formation, disengagement, and re-formation.

Each run saves the resolved configuration, telemetry, and important events.
Fixed random seeds are used where noise or packet loss is involved.

Unless stated otherwise, the live values below come from one run per condition
using seed 42. In the gap-control table, "worst" means the largest value across
the followers during the scored KPI window; it is not an uncertainty estimate
across repeated runs.

The figures in this report are reproducible traces generated with the included
offline model. The numerical tables and stated live-safety outcomes come from
the CARLA experiments.

## 4. Results

### 4.1 Gap control

The normal time-headway policy kept the trucks close to the requested gap in
the live tests.

| Scenario | Worst mean gap error | Worst peak gap error |
|---|---:|---:|
| steady driving | 0.20 m | 0.83 m |
| leader step | 0.42 m | 2.45 m |
| sine disturbance | 0.23 m | 3.22 m |

The original 30 m constant-distance setting was also implemented, but it reacted
poorly when the leader changed speed. The time-headway setting was used for the
remaining tests.

### 4.2 ACC and CACC

String stability was checked by applying a small speed disturbance to the
leader and comparing its size between neighbouring trucks. A gain above 1 means
that the disturbance grew.

| Controller | Worst adjacent gain in the live test |
|---|---:|
| ACC | 1.063 |
| CACC | 0.968 |

At this tested speed and frequency, ACC slightly increased the disturbance and
CACC reduced it.

![ACC and CACC comparison](figures/fig2_acc_vs_cacc.png)

### 4.3 V2V loss

When V2V messages stopped, the followers rejected old data, continued using
their range sensors, and opened the requested gap. The tested outage completed
without a collision.

![V2V loss](figures/fig5_v2v_degradation.png)

### 4.4 Emergency braking and cut-in

With the normal spacing policy, both scenarios completed without a collision.
The safety controller intervened during the more difficult parts of the tests.

The cut-in test is scripted and represents only one type of merge. It should not
be treated as a test of general traffic handling.

![Cut-in test](figures/fig4_cutin.png)

### 4.5 Shorter gap comparison

The current optional compact comparison uses a 6 m minimum distance and the
same 0.60 s headway as the normal policy. This gives a 16 m target at 60 km/h,
compared with 18 m for the normal 8 m and 0.60 s policy at that speed. The
comparison covers steady driving, a gentle speed disturbance, and a complete
V2V blackout while keeping the controller and fallback settings unchanged.

This compact setting is an exploratory comparison, not a validated replacement
for the normal policy. It has not established safety for the cut-in and
emergency-braking scenarios, so the project keeps the normal 8 m and 0.60 s
policy for its safety claims.

## 5. What did not work as well

Not every experiment met its target:

- the 30 m constant-distance controller handled speed changes poorly;
- some radar, LiDAR, and packet-loss runs exceeded the comfort limit;
- the fuel-saving comparison did not show a reliable improvement;
- raw jerk was sometimes above the original target.

These results were kept because they show the limits of the current controller.

## 6. Limitations

- The wider string-stability sweep uses the offline model. The live result covers
  one main speed and disturbance frequency.
- The project uses one CARLA map and one main truck model.
- The cut-in vehicle is scripted, and general traffic is not simulated.
- Vehicle position comes from the simulator rather than full GNSS/IMU dead
  reckoning.
- The V2V model includes delay and packet loss but not radio interference,
  congestion, or security.
- CARLA does not provide a reliable truck fuel-flow or aerodynamic drafting
  model, so the fuel comparison uses control effort only.
- Results can vary slightly between CARLA sessions.

## 7. Conclusion

The project produced a working truck platoon with sensor-based gap control,
simulated V2V communication, CACC, steering, and safety braking. In the tested
disturbance case, CACC reduced disturbance growth compared with ACC. The
followers also continued safely during the tested V2V outage.

Testing was limited to simulation. Future work could add more traffic, maps,
speeds, and disturbance frequencies.
