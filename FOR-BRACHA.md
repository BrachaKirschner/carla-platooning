# Lesson 1 — What this project is trying to do

This project controls a line of trucks in the CARLA driving simulator. The first
truck is the **leader**. Every other truck is a **follower** and tries to:

1. stay behind the vehicle immediately ahead;
2. keep a safe, useful distance from it;
3. follow the same road;
4. react smoothly when it accelerates or brakes;
5. remain safe when sensing or communication becomes unreliable.

The arrangement is called a **platoon**. With three vehicles, the information
and physical relationships are:

```text
leader  <- followed by --  follower 1  <- followed by --  follower 2
```

Follower 2 normally reacts to follower 1, not directly to the leader. This
matters because a small speed change can become larger as it travels towards the
back. Preventing that growth is one of the main control problems in the project.

## 1.1 What CARLA contributes

CARLA supplies the simulated world. It models the road, vehicle physics,
collisions, and sensors. A Python client connects to the running CARLA server and
controls actors in that world.

The useful CARLA terms are:

- a **world** is the current map and everything in it;
- an **actor** is a vehicle, sensor, pedestrian, or other simulated object;
- a **blueprint** describes what kind of actor to spawn;
- a **transform** contains an actor's position and orientation;
- a **tick** advances the simulation by one time step;
- a **vehicle control** contains throttle, brake, and steering commands.

The default simulation step is 0.05 seconds, so the project runs at 20 Hz:

\[
f = \frac{1}{\Delta t} = \frac{1}{0.05} = 20\ \text{updates per second}.
\]

The world uses **synchronous mode**. The Python program explicitly requests each
tick. This is essential for experiments: every controller receives one update
per known time interval, and two runs with the same configuration and seed can
be compared meaningfully.

## 1.2 What it means to control one truck

CARLA accepts normalised actuator commands:

| Command | Range | Meaning |
|---|---:|---|
| throttle | 0 to 1 | no engine demand to full demand |
| brake | 0 to 1 | no brake to full brake |
| steer | -1 to 1 | full left to full right |

The project represents these values with `ControlCommand` in
[`src/platoon/core/types.py`](src/platoon/core/types.py). `Vehicle.apply_control`
in [`src/platoon/vehicles/vehicle.py`](src/platoon/vehicles/vehicle.py) is the
final boundary before CARLA. It also resolves a simultaneous throttle and brake
request by allowing the brake to win.

There are two separate control questions:

- **longitudinal control:** should the truck speed up or slow down?
- **lateral control:** should it steer left or right?

The project first computes a desired acceleration in m/s² and a steering value.
It then converts the acceleration into throttle or brake. Keeping those stages
separate lets the spacing controller work in physical units instead of having
to guess what, for example, `throttle = 0.63` means at every speed.

## 1.3 The boundary between the project and the simulator

It is useful to be precise about what was implemented:

- CARLA computes the vehicle motion after pedals and steering are applied.
- This project chooses the target motion, estimates the gap, communicates V2V
  data, computes control commands, supervises safety, and records results.
- The offline mode replaces CARLA with the in-memory model in
  [`tests/fakes/fake_carla.py`](tests/fakes/fake_carla.py). It is useful for
  deterministic tests, but it is not evidence that every result also holds in
  the real CARLA physics engine.

That last distinction is important throughout this guide. “Offline passed” and
“live CARLA passed” are different claims.

## 1.4 Your first code reading

Open these files, in this order:

1. [`src/platoon/core/types.py`](src/platoon/core/types.py): read
   `ControlCommand` and `EgoState` only.
2. [`src/platoon/vehicles/vehicle.py`](src/platoon/vehicles/vehicle.py): find
   `get_ground_truth`, `gap_to`, and `apply_control`.
3. [`configs/default.yaml`](configs/default.yaml): read the `simulation`,
   `platoon`, and `leader` sections.

Do not try to understand every configuration value yet. At this point, the
important facts are a 0.05 s step, a three-vehicle default platoon, and an
80 km/h target speed.

### Check your understanding

1. Why does a 0.05 s fixed step correspond to 20 Hz?
2. If a control command is calculated at time 10.00 s, on which simulation step
   can its physical effect first be observed?
3. Why is “desired acceleration” a better interface between the controller and
   the pedal mapper than a raw throttle percentage?
4. Which parts of a live run are provided by CARLA, and which are implemented by
   this repository?

# Lesson 2 — Following one simulation step through the code

Before studying controllers, understand when the code runs and what data moves
through it.

## 2.1 Configuration is assembled before CARLA starts

A typical Phase 1 run begins in
[`scripts/run_phase1.py`](scripts/run_phase1.py). Its `main` function:

1. parses `--config`, `--set`, `--offline`, and `--quiet`;
2. calls `ConfigManager.load`;
3. creates a `SimulationManager`;
4. attaches any required sensors;
5. creates a `PlatoonPipeline`;
6. repeatedly advances the world and the pipeline;
7. evaluates the recorded metrics.

`ConfigManager.load` in
[`src/platoon/config/manager.py`](src/platoon/config/manager.py) starts with
[`configs/default.yaml`](configs/default.yaml), applies the selected scenario
file, and then applies command-line overrides. Therefore this command:

```powershell
python scripts\run_phase1.py --set spacing.time_headway_s=0.8
```

changes only the headway while retaining the remaining defaults and scenario
values. The resolved configuration is validated before the simulation begins.
It is later copied into the run directory, so the exact run can be inspected.

## 2.2 `SimulationManager` owns the CARLA lifecycle

`SimulationManager.setup` in
[`src/platoon/simulation/simulation_manager.py`](src/platoon/simulation/simulation_manager.py)
does the infrastructure work:

1. connect to CARLA through `CarlaConnection`;
2. load the configured map;
3. apply synchronous world settings;
4. create the actor registry;
5. select a suitable spawn section and spawn the platoon;
6. warm up the physics;
7. create telemetry and event files.

The manager is a context manager:

```python
with SimulationManager(manager) as sim:
    ...
```

When the block finishes, `teardown` closes telemetry, destroys actors, advances
the world once so destruction takes effect, restores the previous world
settings, and finalises metadata. This is why the scripts should use the
context-manager form even if a run fails.

## 2.3 A world tick and a controller tick are different operations

The common run-loop shape is:

```python
while sim.should_continue():
    snapshot = sim.tick()          # CARLA advances physics
    records = pipeline.tick(snapshot)  # project reads and decides
```

`sim.tick()` returns a `SimSnapshot` containing the frame number, simulation
time, and server-reported `dt`. `pipeline.tick(snapshot)` reads that completed
world state and computes commands for the next physics step.

This gives a causal loop:

```text
previous command
      |
      v
CARLA advances one 0.05 s step
      |
      v
read sensors and state -> decide -> apply next command
```

The frame and timestep checks in `WorldManager` and `SimClock` detect skipped
frames or an unexpected `dt`. Without them, a jerk calculation
\((a_k-a_{k-1})/\Delta t\) could be wrong even if the recorded accelerations
were correct.

## 2.4 The exact pipeline order

`PlatoonPipeline._tick` in
[`src/platoon/agents/platoon.py`](src/platoon/agents/platoon.py) performs these
operations in order:

```text
poll every sensor suite
send all V2V messages
advance a cut-in actor, if present
check the leader is alive and following its profile
update the leader
update followers from front to back
accumulate metrics and return telemetry rows
```

Sending for the whole platoon before any receiving prevents a later follower in
the Python loop from receiving a supposedly delayed message in the same tick.
Updating followers front to back similarly gives each follower the most recent
pose of the vehicle ahead.

## 2.5 Offline mode does not mean “no simulation”

With `--offline`, the scripts temporarily inject `tests/fakes/fake_carla.py`
through `using_carla_module` in
[`src/platoon/simulation/carla_api.py`](src/platoon/simulation/carla_api.py).
The same project pipeline still runs. The difference is that a simpler,
deterministic vehicle and road model stands behind the CARLA API.

This makes offline mode appropriate for:

- unit and integration tests;
- parameter sweeps with many repetitions;
- checking experimental analysis against controlled signals;
- finding software regressions quickly.

Live CARLA remains necessary for map geometry, real CARLA sensor behaviour,
vehicle physics, blueprint availability, and actuator calibration.

### Check your understanding

1. Why must `sim.tick()` occur before `pipeline.tick(snapshot)`?
2. What error would occur if follower 2 could receive a V2V message sent by
   follower 1 earlier in the same Python loop despite a 50 ms channel delay?
3. Where should you look to learn the exact resolved parameters of an archived
   run?
4. Give one conclusion that an offline run can support and one that requires
   live CARLA.

# Lesson 3 — Position, speed, gap, and relative motion

The controller cannot reason from throttle values alone. It needs a description
of the current motion.

## 3.1 Ego state

`EgoState` in [`src/platoon/core/types.py`](src/platoon/core/types.py) stores:

- simulation time `t`;
- world position `(x, y, z)` in metres;
- heading in radians;
- scalar planar speed in m/s;
- world velocity;
- longitudinal acceleration in m/s²;
- yaw rate in rad/s.

“Ego” simply means the vehicle whose controller is currently being evaluated.
For follower 2, follower 2 is the ego vehicle and follower 1 is its predecessor.

Always convert speeds before using them in equations:

\[
80\ \text{km/h} = \frac{80}{3.6} = 22.22\ \text{m/s}.
\]

## 3.2 Relative state

`RelativeState` describes the predecessor relative to the ego vehicle. The most
important fields are:

- `gap`: bumper-to-bumper clearance in metres;
- `range_rate`: the time derivative of gap;
- `predecessor_speed`;
- `predecessor_accel`;
- validity and source fields.

The sign of range rate is crucial:

\[
\dot d = v_\text{ahead} - v_\text{ego}.
\]

- If both travel at 22 m/s, \(\dot d=0\): the gap is steady.
- If the predecessor travels at 20 m/s and the follower at 22 m/s,
  \(\dot d=-2\) m/s: the follower is closing.
- If the predecessor travels at 23 m/s and the follower at 22 m/s,
  \(\dot d=+1\) m/s: the gap is opening.

For equal-speed vehicles on a curved road, subtracting scalar forward speeds is
better than projecting one world velocity onto the other's heading. Their
headings can differ even though neither is gaining on the other. This is why
`GroundTruthEstimator.update` in
[`src/platoon/estimation/ground_truth.py`](src/platoon/estimation/ground_truth.py)
uses `predecessor.speed - ego.speed`.

## 3.3 Bumper gap is not centre distance

CARLA reports actor positions at their reference points, roughly near their
centres. The useful safety quantity is the open space between the back of the
front truck and the front of the following truck.

For straight, aligned, equally long vehicles, the idea is:

\[
d_\text{gap} \approx d_\text{centres} - L,
\]

where \(L\) is one full vehicle length. For 8 m trucks whose centres are 29 m
apart, the bumper gap is about 21 m. Confusing those values would consume more
than the entire spacing-error allowance. `Vehicle.gap_to` handles the vehicle
geometry for the truth path, while the sensor estimator corrects for the sensor
mount and front overhang.

## 3.4 Time headway and time to collision are different

**Time headway** describes the current gap relative to ego speed:

\[
T_h = \frac{d}{v_\text{ego}}.
\]

At a 21.33 m gap and 22.22 m/s, the physical headway is about 0.96 s. This is
larger than the configured 0.6 s because the spacing policy also includes an
8 m standstill gap.

**Time to collision (TTC)** asks how long remains until contact if closing
continues. With a 21 m gap and range rate -3 m/s, the first-order estimate is:

\[
TTC = \frac{21}{3} = 7\ \text{s}.
\]

If the range rate is non-negative, this estimate is infinite because the
vehicles are not approaching each other.

### Check your understanding

1. A follower moves at 21 m/s and its predecessor at 19.5 m/s. What is the range
   rate, and is the gap opening or closing?
2. Why could projecting predecessor velocity onto the follower's heading create
   a false range rate on a bend?
3. Two 8 m trucks have centres 30 m apart. Approximately what is their bumper
   gap?
4. Explain why configured time headway and physical `gap / speed` are not equal
   when a standstill gap is included.

# Lesson 4 — How the leader controls its speed

The leader is the simplest complete vehicle in the project. It does not regulate
a gap because nothing belongs in front of it. It follows a scripted speed target
and the centre of its lane.

## 4.1 Speed profiles create repeatable disturbances

`LeaderProfile` in
[`src/platoon/scenarios/leader_profile.py`](src/platoon/scenarios/leader_profile.py)
supports constant, step, sine, brake, and ramp profiles. Examples are:

- constant: remain at 80 km/h;
- step: change the target speed at `event_time_s`;
- sine: oscillate around the cruise speed;
- brake: demand a fixed deceleration for a fixed duration.

These are controlled experiment inputs. If every repetition used a human driver
or Traffic Manager decision, comparisons between controllers would be unclear.

`LeaderAgent.tick` in
[`src/platoon/agents/platoon_agents.py`](src/platoon/agents/platoon_agents.py)
reads the target and normally calculates:

\[
a_\text{speed} = k_v(v^*-v).
\]

With `speed_kp = 0.6`, target 22.22 m/s, and actual speed 21.72 m/s:

\[
a_\text{speed}=0.6(22.22-21.72)=0.30\ \text{m/s}^2.
\]

The demand is limited to the configured acceleration and deceleration bounds.
Except for the deliberate hard-braking profile, the leader's acceleration
command is also jerk-limited. A discontinuous speed target must not become an
impossible discontinuity in physical acceleration.

## 4.2 Why Traffic Manager is not used for the leader

CARLA Traffic Manager controls both steering and pedals. It cannot be asked to
steer while this project independently executes an exact speed profile. The
leader therefore uses the project's own controller even when
`leader.use_autopilot` is requested; `LeaderAgent` emits a warning and keeps
autopilot disabled.

This is an experimental design decision: the leader trajectory is the input to
the platoon experiment. If another controller silently changes that input, the
measured follower response no longer answers the intended question.

## 4.3 From desired acceleration to pedals

CARLA does not accept an acceleration setpoint. `ControlMapper.to_command` in
[`src/platoon/control/mapper.py`](src/platoon/control/mapper.py) uses a simple
speed-dependent model:

\[
a_\text{tractive}(v)=\min\left(a_{\max,0},\frac{P/m}{\max(v,\epsilon)}\right),
\]

\[
a_\text{coast}(v)=-(c_0+c_2v^2).
\]

For positive demand, the approximate inverse is:

\[
u=\frac{a_\text{desired}-a_\text{coast}(v)}{a_\text{tractive}(v)},
\]

clamped to \([0,1]\). For braking:

\[
b=\frac{a_\text{coast}(v)-a_\text{desired}}{a_\text{brake}},
\]

also clamped to \([0,1]\).

Using the default approximate coefficients at 80 km/h:

\[
a_\text{tractive}=\min(2.2,17.6/22.22)\approx0.792,
\]

\[
a_\text{coast}=-(0.15+0.0006(22.22)^2)\approx-0.446.
\]

To request \(+0.20\) m/s², the open-loop throttle is approximately:

\[
u=\frac{0.20-(-0.446)}{0.792}\approx0.816.
\]

This explains why a high throttle value at highway speed is not automatically a
fault: much of the available tractive effort cancels rolling and aerodynamic
losses.

## 4.4 Why the mapper also has feedback

The model will never match every CARLA vehicle exactly. The mapper filters
measured acceleration and adds a small PI correction in acceleration units.
Conditional integration avoids accumulating an error while the pedal is already
saturated or the standstill brake is holding the truck. An optional adaptive
gain learns persistent under-delivery online.

This creates two nested loops:

```text
outer controller: gap/speed error -> desired acceleration
inner mapper: desired - measured acceleration -> model correction -> pedal
```

A bad actuator model can look like bad PID tuning. If full throttle is requested
for many ticks but the truck still cannot produce the demanded acceleration,
retuning the spacing PID does not create missing engine power. The correct next
step is `scripts/calibrate_throttle.py` and held-out validation of the fit.

### Check your understanding

1. Why is the leader's speed profile an experimental input rather than merely a
   driving preference?
2. Using the equations above, what happens to available tractive acceleration as
   speed rises into the power-limited region?
3. Why can an incorrect pedal model create a growing gap even when the PID asks
   for the correct acceleration?
4. Why should a new calibration be accepted based on held-out error rather than
   on fit error alone?

# Lesson 5 — How one truck follows the road with Pure Pursuit

Longitudinal control keeps the speed or gap. Lateral control keeps the truck on
the route. The project uses **Pure Pursuit**, a geometric path-tracking method.

## 5.1 The controller needs a path, not just a heading

The leader uses `LaneCentrePath` from
[`src/platoon/control/path.py`](src/platoon/control/path.py). It queries CARLA's
lane waypoints and builds a forward route while checking that successor points
remain continuous.

A follower uses `PredecessorTrailPath`. It stores a bounded breadcrumb trail of
the predecessor's positions, adding a point after the predecessor has moved by
the configured path resolution. Following this trail makes the follower take
approximately the same route through a bend.

The path code interpolates within a segment rather than snapping to the nearest
stored point. Otherwise a 1 m breadcrumb spacing would introduce a repeating
steering disturbance.

## 5.2 Choosing the lookahead point

Pure Pursuit aims at a point some distance ahead on the path. The project uses:

\[
L_d=\operatorname{clamp}(k_L v+L_{\min},L_{\min},L_{\max}).
\]

At 22.22 m/s with `lookahead_gain = 0.6` and `lookahead_min_m = 6`:

\[
L_d=0.6(22.22)+6=19.33\ \text{m}.
\]

A longer lookahead makes steering smoother at speed. A short lookahead turns
more aggressively but may oscillate. The minimum and maximum prevent extreme
behaviour near standstill or at unusually high speed.

## 5.3 The Pure Pursuit equation

`PurePursuitController.compute` in
[`src/platoon/control/lateral.py`](src/platoon/control/lateral.py) first shifts
the vehicle reference point to the rear axle. It transforms the target point
into the vehicle body frame and computes the angle \(\alpha\) from the forward
axis to the target. The steering angle is:

\[
\delta=\tan^{-1}\left(\frac{2L\sin\alpha}{d}\right),
\]

where \(L\) is wheelbase and \(d\) is the actual distance to the lookahead
point.

For wheelbase 4 m, target distance 19.33 m, and \(\alpha=0.08\) rad:

\[
\delta=\tan^{-1}\left(\frac{2(4)\sin(0.08)}{19.33}\right)
\approx0.033\ \text{rad}.
\]

With a maximum steering angle of 0.7 rad, the normalised command is about:

\[
0.033/0.7\approx0.047.
\]

The command is finally rate-limited. At 20 Hz and a normalised maximum steering
rate of 2.0 per second, it can change by at most 0.10 in one tick.

## 5.4 Cross-track error and recovery

Cross-track error is lateral distance from the reference path. If it grows by
several lane widths, the stored match probably belongs to the wrong part of the
path. The controller asks the path to re-anchor and continues steering. Merely
stopping all steering when error is large would create a latch: the vehicle
would keep moving away and never satisfy the condition needed to resume.

This controller must be judged in live CARLA as well as offline. The offline
road does not reproduce Town04's junctions, lane topology, or tight curves.

### Check your understanding

1. Why does the lookahead distance grow with speed?
2. What would happen if the controller always aimed at the closest breadcrumb?
3. In the steering equation, what sign change causes the truck to turn the
   other way?
4. Why is a predecessor breadcrumb path useful for a follower while a lane
   centre path is suitable for the leader?

# Lesson 6 — Turning separate trucks into a platoon

Now add a follower. It needs a desired gap, a measured gap, and a rule that turns
their difference into acceleration.

## 6.1 Predecessor following

Each `FollowerAgent` in
[`src/platoon/agents/platoon_agents.py`](src/platoon/agents/platoon_agents.py)
receives the `Vehicle` immediately ahead during construction. For vehicles
\(0,1,2\):

```text
vehicle 1 measures and follows vehicle 0
vehicle 2 measures and follows vehicle 1
```

This local structure scales to more vehicles. It also creates the string
stability problem: follower 2 receives a disturbance after follower 1 has
already responded to it.

## 6.2 Constant-distance spacing

`ConstantDistancePolicy` in
[`src/platoon/control/spacing.py`](src/platoon/control/spacing.py) requests:

\[
d^*=D.
\]

The assignment's required case uses \(D=30\) m and remains available in
[`configs/scenarios/brief_constant_distance_30m.yaml`](configs/scenarios/brief_constant_distance_30m.yaml).
It is simple, but it provides no extra distance at higher speed and performed
poorly under the tested leader speed change.

## 6.3 Constant-time-headway spacing

The main policy is:

\[
d^*=d_0+h v_\text{ego}.
\]

`d0` preserves clearance at standstill. `h` adds distance as speed rises. With
the main values \(d_0=8\) m, \(h=0.6\) s, and 80 km/h:

\[
d^*=8+0.6(22.22)=21.33\ \text{m}.
\]

At 36 km/h, or 10 m/s, the same policy requests:

\[
d^*=8+0.6(10)=14\ \text{m}.
\]

The target changes with the follower's speed. This matters when deriving its
controller: the desired gap itself has a non-zero derivative.

## 6.4 Error sign

The project defines spacing error as:

\[
e=d-d^*.
\]

- \(e>0\): the actual gap is too large; accelerate if other limits permit.
- \(e<0\): the actual gap is too small; decelerate.

For an actual gap of 23.0 m and a 21.33 m target:

\[
e=23.0-21.33=+1.67\ \text{m}.
\]

This sign convention is used in `PIDLongitudinalController.compute`. Reversing
it without reversing the controller gains would turn negative feedback into
positive feedback.

## 6.5 Why followers may exceed the leader's cruise speed briefly

The leader cruises near 22.22 m/s. The follower speed cap is 10 km/h higher,
about 25 m/s. That margin is deliberate. If the follower is slightly too far
behind but cannot travel even briefly faster than the leader, it has no way to
close the gap. The speed governor limits excessive speed while preserving enough
authority to recover formation.

### Check your understanding

1. Calculate the desired gap at 72 km/h for \(d_0=8\) m and \(h=0.6\) s.
2. If the actual gap is 18 m and the desired gap is 21 m, what is the error and
   what broad action should result?
3. Why does follower 2's behaviour depend on follower 1's controller as well as
   the leader's manoeuvre?
4. Why would setting the follower speed cap exactly equal to cruise speed leave
   a persistent positive gap error?

# Lesson 7 — The PID gap controller

The spacing policy says what gap is wanted. The PID controller decides what
acceleration should reduce the error.

## 7.1 Proportional action

The proportional term is:

\[
P=k_p e.
\]

If the gap is 2 m too large and \(k_p=0.6\), then \(P=1.2\) m/s². If the gap is
2 m too small, \(P=-1.2\) m/s². Proportional action provides the immediate
restoring response, but by itself it may leave a steady offset when drag or a
model mismatch creates a persistent load.

## 7.2 Integral action

The integral term is:

\[
I=k_i\int e\,dt.
\]

It accumulates persistent error. With \(k_i=0.02\) and an accumulated error of
1 metre-second, it contributes only 0.02 m/s². The integral is intentionally
small because a large stored value can cause overshoot after the original error
has disappeared.

`PIDLongitudinalController` uses **conditional integration**. It first forms a
candidate integral, but does not commit it when:

- the acceleration output is saturated in the same direction as the error;
- the speed governor, rather than the gap loop, controls the output;
- emergency control has taken authority.

This is anti-windup. It prevents the integral from storing a demand the vehicle
cannot currently execute.

## 7.3 Derivative action without numerically differentiating gap

The derivative term supplies damping:

\[
D=k_d\dot e.
\]

For constant time headway:

\[
e=d-(d_0+hv),
\]

so:

\[
\dot e=\dot d-h a_\text{ego}.
\]

The project already has range rate \(\dot d\) and ego acceleration, so it does
not need to subtract two noisy gap samples and divide by 0.05 s. The correction
\(-h a_\text{ego}\) is not optional mathematics: the target gap changes when ego
speed changes.

Suppose:

- spacing error \(e=2.0\) m;
- stored integral is 1.0 m·s;
- range rate is -0.30 m/s;
- ego acceleration is +0.20 m/s²;
- \(h=0.6\) s;
- \((k_p,k_i,k_d)=(0.6,0.02,1.4)\).

Then:

\[
\dot e=-0.30-0.6(0.20)=-0.42\ \text{m/s},
\]

\[
P=1.20,\quad I=0.02,\quad D=1.4(-0.42)=-0.588,
\]

and the feedback request is:

\[
a_\text{gap}=1.20+0.02-0.588=0.632\ \text{m/s}^2.
\]

The truck is too far behind, but it is already closing and accelerating. The
derivative term therefore moderates the acceleration rather than blindly acting
on distance alone.

## 7.4 Speed arbitration

The outer speed governor calculates:

\[
a_\text{speed}=k_v(v_\text{cap}-v_\text{ego}).
\]

The controller selects the more conservative request:

\[
a_\text{raw}=\min(a_\text{gap},a_\text{speed}).
\]

If a very large gap requests +1.5 m/s² but the follower is already at its speed
cap, the speed loop requests zero and prevents further acceleration. If the gap
is dangerously small, the negative gap request wins because it is smaller.

## 7.5 Saturation, jerk limiting, and filtering

Normal commands are bounded by `max_accel = 1.5 m/s²` and
`max_decel = 4.0 m/s²`. Emergency mode may use the 7.0 m/s² emergency limit.

Jerk is change in acceleration per unit time:

\[
j=\frac{a_k-a_{k-1}}{\Delta t}.
\]

With a 1.0 m/s³ command limit and \(\Delta t=0.05\) s, a normal acceleration
command may change by at most 0.05 m/s² per tick. Recovery from a very large
launch gap has a bounded but more permissive limit, while an emergency bypasses
the comfort limit so safety is not delayed.

A first-order low-pass filter then suppresses high-frequency command chatter.
The implementation is in
[`src/platoon/control/longitudinal.py`](src/platoon/control/longitudinal.py): read
`LongitudinalDiagnostics`, then `PIDLongitudinalController.compute`, then
`_low_pass`.

## 7.6 What each diagnostic term tells you

The telemetry exposes `p_term`, `i_term`, `d_term`, `accel_gap`, `accel_speed`,
`desired_accel`, saturation, and speed-governor state. A useful diagnosis asks:

1. Was the gap estimate correct?
2. Was the target gap correct?
3. Did the signs of P and D make sense?
4. Did the speed governor or saturation replace the gap request?
5. Did the pedal mapper deliver the requested acceleration?

This order prevents a downstream symptom from being mistaken for an upstream
controller fault.

### Check your understanding

1. Derive \(\dot e=\dot d-ha_\text{ego}\) from the time-headway spacing law.
2. A follower is too far behind but closing very quickly. What signs do the P
   and D terms have, and why can they oppose one another?
3. Why must the integral stop accumulating when the speed governor has authority?
4. At 20 Hz, what is the largest normal one-tick acceleration-command change
   under a 1 m/s³ jerk limit?

# Lesson 8 — Sensors and the difference between truth and measurement

So far, we have assumed exact gap and motion. A real controller receives sensor
measurements with noise, delay, clutter, and occasional missing frames.

## 8.1 Ground truth is a baseline, not a sensor

`GroundTruthEstimator` reads the simulated vehicle states directly. It is useful
for Phase 1 because it isolates control behaviour from perception behaviour. It
is also retained during sensor runs to score estimation error.

In `FollowerAgent.tick`, when the active estimator is sensor based, the control
path receives `ego, rel` from that estimator. A separate truth estimate is read
only for telemetry. This separation matters: comparing an estimate with truth
is valid; quietly feeding truth into the controller would make the perception
experiment meaningless.

## 8.2 The sensors in the project

`attach_sensors` in
[`src/platoon/sensors/factory.py`](src/platoon/sensors/factory.py) can attach:

- **radar**, which supplies range, azimuth, altitude, and radial velocity;
- **LiDAR**, which supplies a 3D point cloud but no direct range rate;
- **IMU**, used for longitudinal acceleration and yaw rate;
- **GNSS**, used for communicated position and logging;
- **collision sensor**, which records collision events.

Radar is the evaluated primary longitudinal sensor because it directly measures
both range and radial velocity. LiDAR can describe denser geometry, but range
rate must be estimated from successive frames.

## 8.3 CARLA sensors are asynchronous callbacks

A CARLA sensor calls Python when a measurement becomes available. `SensorBase`
in [`src/platoon/sensors/base.py`](src/platoon/sensors/base.py) places callback
data in a bounded queue. Immediately after each world tick,
`SensorSuite.poll(frame)` drains each queue and keeps the newest measurement no
later than the current frame. Collision events are all retained because two
impacts are two events, not two versions of one sample.

Central polling ensures every consumer in one controller tick sees the same
measurement set. If two estimators independently drained the callback queue,
the first could consume a frame that the second never saw.

## 8.4 Radar coordinates and sign convention

A radar detection is expressed in the sensor frame. Depth and azimuth produce
longitudinal and lateral components. The sensor is mounted ahead of the actor
origin, so `SensorStateEstimator._to_bumper_gap` subtracts the remaining front
overhang when converting sensor range to physical clearance.

The sign of CARLA radar velocity has differed from the assumption on at least
one tested setup. A sign error is severe: closing would look like opening, so the
derivative term would amplify a disturbance. `RadarSignConvention` in
[`src/platoon/sensors/radar.py`](src/platoon/sensors/radar.py) observes static
infrastructure while the ego vehicle moves. Until it has enough evidence, it
reports zero range rate rather than sending an unverified sign into feedback.

## 8.5 Current radar and LiDAR status

The current code accepts `estimation.perception_source: radar` or `lidar`.
`FollowerAgent` passes the selected sensor's mount and noise values into
`SensorStateEstimator`, whose `_associate` method chooses the corresponding
association branch.

The verified project results are still radar based. There is no equivalent
reported end-to-end LiDAR experiment, and the main documentation still records
LiDAR as an incomplete assignment item. The careful claim is therefore:

> A selectable LiDAR association and estimation path exists in the current
> source, but the submitted evidence does not yet validate it as the final live
> follower perception path.

Do not answer “LiDAR is fully complete” merely because classes exist. Integration
and experimental evidence are part of completion.

### Check your understanding

1. Why is it valid to record ground truth during a sensor experiment but invalid
   to use it in the controller?
2. Why can radar provide range rate directly while LiDAR needs a time difference?
3. What feedback problem would a reversed range-rate sign cause?
4. What additional evidence would be needed before claiming that the LiDAR
   assignment requirement is fully satisfied?

# Lesson 9 — Finding the predecessor and filtering its motion

A radar scan may contain the predecessor, adjacent traffic, barriers, gantries,
and several returns from the same truck. The estimator must decide which group
represents the vehicle being followed.

## 9.1 Radar association in four stages

`RadarTargetAssociator.associate` in
[`src/platoon/estimation/association.py`](src/platoon/estimation/association.py)
uses this sequence:

1. **Clutter rejection.** Add ego motion back to radial velocity to estimate a
   detection's ground speed. Returns that behave like stationary infrastructure
   are removed.
2. **Curvature-aware lane gating.** Ego speed and yaw rate predict where the
   current lane curves at each range. Returns too far from that arc are rejected.
3. **Clustering.** Nearby detections are grouped into candidate objects.
4. **Track continuity.** The previous target is propagated by its range rate.
   A candidate within the tracking gate continues the track, unless a clearly
   nearer in-lane cluster indicates a cut-in.

Taking the globally nearest radar return would often choose a barrier on a bend.
Choosing the closest cluster to the old track without an exception would miss a
new vehicle entering between the trucks. The association logic handles both
cases.

## 9.2 Why the nearest point in a cluster is biased

Bumper gap is represented by the nearest return from a truck's rear face. If
each range sample has zero-mean Gaussian noise, the minimum of several samples
is not zero-mean: negative noise is more likely to win.

For five points with standard deviation 0.08 m, the uncorrected minimum is about
0.09 m too short on average. `RadarTargetAssociator._cluster` estimates the
expected minimum order statistic from cluster size and adds the corresponding
correction. This is small, but systematic bias matters because it occurs on
every tick in the direction that makes the platoon close up.

## 9.3 The two-state Kalman filter

`GapFilter` in
[`src/platoon/estimation/sensor_estimator.py`](src/platoon/estimation/sensor_estimator.py)
uses the state:

\[
x=\begin{bmatrix}d\\\dot d\end{bmatrix}.
\]

Under a constant-range-rate model:

\[
x_{k|k-1}=
\begin{bmatrix}1&\Delta t\\0&1\end{bmatrix}x_{k-1|k-1}.
\]

For a 21.50 m gap and -0.40 m/s range rate, one 0.05 s prediction gives:

\[
d_\text{pred}=21.50+(-0.40)(0.05)=21.48\ \text{m}.
\]

The covariance matrix \(P\) represents uncertainty. Prediction applies
\(P'=FPF^T+Q\), so uncertainty grows when no measurement arrives. A radar update
forms the innovation between measured and predicted gap/range rate and weights
it using the Kalman gain. Low measurement noise moves the estimate closer to the
new measurement; high measurement noise trusts the prediction more.

The process-noise parameter represents uncertainty in unmodelled relative
acceleration. Too little process noise produces a smooth but lagging estimate.
Too much makes the filter follow measurement noise.

## 9.4 Dropouts and reacquisition

During a short dropout, the filter continues predicting and its covariance
grows. After more than `max_dropout_ticks`, the estimator reports no target. A
later detection reinitialises the filter rather than blending a new object with
stale state and covariance.

For LiDAR, successive bumper gaps are differenced to estimate range rate. The
filter assigns that derived rate a larger uncertainty because differencing two
noisy measurements amplifies noise roughly by \(\sqrt{2}/\Delta t\).

## 9.5 What reaches the controller

`SensorStateEstimator.update` returns:

- ego pose and speed, with acceleration and yaw rate from the IMU when present;
- filtered gap and range rate;
- predecessor speed estimated as ego speed plus range rate;
- predecessor acceleration set to zero, because radar and LiDAR cannot provide
  it reliably without further noisy differentiation.

That missing acceleration is the reason V2V communication becomes useful in
the next lesson.

### Check your understanding

1. Why is a lateral gate based on a predicted lane arc better than a fixed gate
   around zero lateral offset on a curve?
2. Why does selecting the minimum of several unbiased measurements create a
   biased result?
3. What happens to Kalman covariance during measurement loss, and why is that
   the correct behaviour?
4. Why should a target acquired after a long dropout reinitialise the filter?

# Lesson 10 — V2V communication and sensor fusion

Radar tells a follower what is happening geometrically in front of it. V2V lets
the predecessor report its own motion before that motion has fully changed the
gap.

## 10.1 What a message contains

`V2VMessage` in [`src/platoon/core/types.py`](src/platoon/core/types.py) contains
sender identity, sequence number, source timestamp, position, velocity, speed,
acceleration, heading, role, mode, and optional intent.

`V2VTransmitter` in
[`src/platoon/comms/transmitter.py`](src/platoon/comms/transmitter.py) emits at
the configured rate, normally 10 Hz. Since the controller runs at 20 Hz, a new
message is normally created every second tick.

The `leader_predecessor` topology sends predecessor information down the chain
and also lets followers hear the leader where configured. The implemented CACC
law uses immediate-predecessor acceleration.

## 10.2 The simulated channel

CARLA does not simulate V2V radio, so `V2VChannelModel` in
[`src/platoon/comms/channel.py`](src/platoon/comms/channel.py) supplies:

- mean latency and random jitter;
- independent link delivery;
- correlated burst loss;
- explicit outage windows;
- out-of-order detection and rejection;
- per-receiver delivery statistics.

A message is inserted into a delivery-time heap. `receive(receiver_id, now)`
returns only messages whose scheduled delivery time has arrived. A 50 ms mean
latency plus a 100 ms send period and tick quantisation explains observed
information ages of roughly 50–150 ms.

The channel status is:

- `NOMINAL` while the latest content is within the staleness threshold;
- `DEGRADED` while it is usable but old;
- `LOST` after the timeout or before any message arrives.

## 10.3 Time alignment

If a message says that at time \(t_s\) the predecessor speed was \(v_s\) and
acceleration was \(a_s\), then at time \(t\) the simple aligned estimate is:

\[
v(t)\approx v_s+a_s(t-t_s).
\]

`FusedStateEstimator._extrapolate` in
[`src/platoon/estimation/fusion.py`](src/platoon/estimation/fusion.py) caps
\(t-t_s\) at the staleness threshold. Extrapolating a constant acceleration too
far would turn an old message into an increasingly confident fiction.

## 10.4 What is fused and what is kept separate

The fused estimator deliberately uses different sources for different jobs:

```text
radar: gap and range rate
V2V: predecessor speed and acceleration
V2V position: association cross-check only
```

Differencing two noisy GNSS positions is inferior to direct radar gap for
longitudinal spacing. V2V position is still accurate enough to notice a
several-metre disagreement that suggests radar has locked onto a cut-in vehicle.

If radar has no target, V2V alone is not treated as a trustworthy gap sensor.
The estimator honestly reports no target rather than inventing precise spacing
from position messages.

## 10.5 Communication degradation

`CommAwarePlanner` waits for sustained loss, then gradually changes the headway
from 0.6 s to 1.4 s. Recovery requires a longer period of healthy communication
before the gap closes again. This asymmetry is sensible: opening extra space is
safe, while repeatedly opening and closing on intermittent packets causes
unnecessary motion.

The transition is limited in **metres of target gap per second**, not simply
headway per second. At 22.22 m/s, changing headway by 0.2 s each second would
move the desired gap by 4.44 m/s, an aggressive manoeuvre. A 1 m/s gap-rate limit
has the same physical meaning at different speeds.

### Check your understanding

1. Why can message age exceed the configured 50 ms mean latency?
2. Why does the fused estimator keep radar gap instead of replacing it with the
   difference between two GNSS positions?
3. What danger comes from extrapolating an old acceleration message without a
   time cap?
4. Why is recovery from a V2V outage slower than entry into degraded mode?

# Lesson 11 — CACC and disturbance propagation

Ordinary Adaptive Cruise Control (ACC) reacts after it observes a spacing or
relative-speed change. Cooperative ACC (CACC) also reacts to acceleration that
the predecessor communicates.

## 11.1 The CACC equation

After the PID feedback calculation, the project adds:

\[
a_\text{command}=a_\text{feedback}+k_{ff}a_\text{ahead}.
\]

The Phase 4 scenario uses \(k_{ff}=0.58\). If the predecessor reports
-1.5 m/s², the fully established feedforward term is:

\[
a_{ff}=0.58(-1.5)=-0.87\ \text{m/s}^2.
\]

If current PID feedback is +0.20 m/s², the combined demand is -0.67 m/s². The
follower begins slowing before the predecessor's braking has created a large
negative range rate or a short gap.

## 11.2 Why feedforward is not set to 1 automatically

In an ideal delay-free model, copying predecessor acceleration may sound
correct. The real loop includes communication delay, filters, different
actuator responses, sensor noise, and feedback dynamics. A gain that is too high
can overreact and amplify acceleration noise. `kff` is therefore an empirical
control parameter evaluated across an excitation band, not a statement that the
predecessor's acceleration is only 58% true.

## 11.3 Filtering and ramping

`CACCLongitudinalController` in
[`src/platoon/control/cacc.py`](src/platoon/control/cacc.py) enables feedforward
only when `rel.valid_v2v` is true. It then:

1. low-pass filters predecessor acceleration;
2. gradually ramps effective `kff` when V2V appears or disappears;
3. adds the term to PID output;
4. reapplies acceleration and jerk limits to the combined command.

The final step is essential. If feedforward were added after the limiter, it
could bypass the project's comfort constraint.

## 11.4 Individual stability and string stability

A follower can eventually return to its target gap and still be **string
unstable**. Individual stability asks whether one vehicle settles. String
stability asks whether a disturbance grows as it travels through consecutive
vehicles.

Let \(A_i(f)\) be the amplitude of follower \(i\)'s spacing error at disturbance
frequency \(f\). The adjacent-pair gain is:

\[
\Gamma_i(f)=\frac{A_i(f)}{A_{i-1}(f)}.
\]

- \(|\Gamma|<1\): the disturbance shrinks at that pair;
- \(|\Gamma|=1\): it is preserved;
- \(|\Gamma|>1\): it grows.

A five-vehicle experiment gives four follower error traces and three adjacent
gain measurements. The verdict uses the worst pair, because one growing link is
enough to violate the requirement.

## 11.5 What the current evidence says

Over the controlled offline band 0.0667–0.25 Hz:

| Controller | Feedforward | Worst adjacent gain | Worst comfort jerk |
|---|---:|---:|---:|
| ACC | 0.00 | 1.074 | below 1.0 m/s³ |
| CACC | 0.58 | 0.993 | 0.71 m/s³ |

Thus ACC was mildly string-unstable and CACC met the gain-at-most-1.0 criterion
over that tested band. A three-seed robustness run measured worst gain 0.996 and
worst jerk 0.76 m/s³.

This conclusion is deliberately narrow. An exploratory 0.05 Hz point remained
around 1.03, and the valid frequency-response evidence is offline rather than a
valid live CARLA sweep.

### Check your understanding

1. How can a platoon be individually stable but string unstable?
2. If follower error amplitudes are 0.40, 0.36, 0.38, and 0.35 m, calculate the
   three adjacent gains and identify the failing pair.
3. Why must CACC's total output be jerk-limited after adding feedforward?
4. Why would setting `kff = 1` without an experiment be unjustified?

# Lesson 12 — Tactical behaviour and the safety supervisor

The continuous controllers answer “how much acceleration and steering?” A
planner answers “what behaviour and target should be active?” The safety layer
can override both when collision risk is too high.

## 12.1 Three planner levels

The repository contains three planner choices:

- `FixedModePlanner`: always follows the configured spacing policy;
- `CommAwarePlanner`: widens and restores headway based on V2V health;
- `BehaviorStateMachine`: handles joining, normal following, gap changes,
  cut-ins, degraded communication, emergency braking, abort, and standstill.

They are in [`src/platoon/control/planner.py`](src/platoon/control/planner.py)
and [`src/platoon/control/fsm.py`](src/platoon/control/fsm.py). Keeping simpler
planners is useful for ablations: the effect of tactical logic can be isolated
without rewriting the controller.

## 12.2 Finite-state-machine priorities

`BehaviorStateMachine._select` evaluates guards in a fixed priority order:

1. requested abort;
2. emergency TTC;
3. standstill;
4. cut-in;
5. sustained loss of target;
6. communication loss;
7. joining or large-gap recovery;
8. ordinary following.

Priority resolves simultaneous events deterministically. A cut-in is considered
before communication degradation because regulating against the wrong vehicle
is a more immediate problem than losing feedforward.

Each mode specifies a target headway, gap offset, speed scale, minimum dwell
time, and emergency flag. Target gaps are ramped rather than stepped. Otherwise
entering cut-in response and instantly adding several metres to the target would
itself create a full-authority control transient.

## 12.3 Preventing mode chatter

Suppose the state entered `GAP_CLOSING` whenever gap exceeded one threshold and
left as soon as it fell below the same value. Measurement noise could switch the
mode every tick. The FSM uses:

- **hysteresis:** different entry and exit thresholds;
- **dwell time:** minimum time in a mode;
- **persistence:** a condition must last before it is accepted.

These are ordinary state-machine design tools, not changes to the underlying
measurements.

## 12.4 Cut-in detection

A cut-in can be detected in two ways:

- the tracked predecessor identity changes;
- radar reports a much shorter gap than V2V position implies for the original
  predecessor.

The radar associator deliberately allows a clearly nearer in-lane cluster to
override track continuity. The FSM then enters `CUTIN_RESPONSE`, increases its
desired spacing, and reduces allowed speed.

## 12.5 First-order and acceleration-aware TTC

The independent `TTCSafetyMonitor` in
[`src/platoon/control/safety.py`](src/platoon/control/safety.py) solves:

\[
d+v_r t+\frac{1}{2}a_r t^2=0,
\]

where \(v_r\) is range rate and \(a_r\) is communicated predecessor
acceleration relative to the ego approximation used here. Without valid V2V it
falls back to first-order TTC.

Example: gap 18 m, range rate -4 m/s, and predecessor acceleration -2 m/s²:

\[
18-4t-t^2=0.
\]

The positive root is:

\[
t=-2+\sqrt{22}\approx2.69\ \text{s}.
\]

The first-order result would be \(18/4=4.5\) s. Including the predecessor's
continued braking reveals the threat earlier.

## 12.6 Safety arbitration

The TTC governor is separate from PID/CACC. If TTC or minimum gap violates its
threshold for the configured number of ticks, it:

- sets throttle to zero;
- applies at least its current brake authority;
- preserves steering so the truck keeps tracking the lane;
- holds the intervention for a minimum duration;
- releases brake gradually.

The default configuration retains a `passthrough` monitor as an experimental
control condition; safety scenarios enable the TTC monitor. Below the abort gap,
the monitor recommends dissolving the platoon because ordinary spacing control
is no longer trusted to recover.

Safety and comfort are intentionally different. Emergency braking may violate a
comfort jerk limit. Delaying necessary braking to preserve comfort would invert
the priorities of the system.

### Check your understanding

1. Why must emergency and cut-in guards outrank ordinary gap closing?
2. Describe how hysteresis and dwell time solve different forms of mode chatter.
3. Calculate first-order TTC for a 12 m gap closing at 3 m/s. What assumption
   does that calculation make?
4. Why does the safety governor preserve steering during a brake override?

# Lesson 13 — A complete follower tick, line by line

You now know every major idea needed to read `FollowerAgent.tick`. This lesson
connects them in the exact execution order.

## 13.1 Step 0: update the path and communication

The follower first records its predecessor's current position in
`PredecessorTrailPath`. If a V2V channel exists, it receives messages whose
delivery time has arrived and asks the channel for current link status.

All platoon members transmitted earlier in `PlatoonPipeline._tick`. Therefore
this receive operation cannot bypass simulated latency.

## 13.2 Step 1: estimate

The estimator executes:

```python
self._estimator.predict(dt)
ego, rel = self._estimator.update(now, v2v_messages=messages)
```

Depending on configuration, `self._estimator` is:

- `GroundTruthEstimator`;
- `SensorStateEstimator`;
- `FusedStateEstimator`.

The rest of the controller consumes the same `EgoState` and `RelativeState`
interfaces. This is why an experiment can change estimator type through YAML
without changing PID code.

A separate ground-truth state is then read for evaluation if the active path is
sensor based. It does not replace `rel`.

## 13.3 Step 2: plan

The planner converts the current state into a `Decision` containing:

- behaviour mode;
- target gap;
- target speed;
- emergency flag;
- human-readable reason.

For the FSM, the follower also builds `FSMContext` from target identity changes,
radar/V2V cross-check residual, joined status, abort status, and vehicle length.
If the planner changes headway, the longitudinal controller receives the new
value so its derivative formula remains consistent with the current target.

## 13.4 Step 3: calculate acceleration and steering

```python
desired_accel = self._longitudinal.compute(ego, rel, decision, dt)
steer = self._lateral.compute(ego, self._path, dt)
```

The longitudinal controller may be PID or CACC. Both output acceleration in
m/s². The lateral controller outputs normalised steering.

## 13.5 Step 4: map acceleration to pedals

```python
command = self._mapper.to_command(desired_accel, steer, ego, dt)
```

This is the actuator-model boundary. If `desired_accel` has the correct sign but
measured acceleration does not follow it, inspect mapper calibration, pedal
saturation, and external overrides before blaming the outer PID.

## 13.6 Step 5: govern safety

```python
command, overridden = self._safety.govern(command, ego, rel)
```

The safety monitor sees the ordinary command but may replace its pedals. The
mapper is told when this happens so it does not learn from acceleration caused
by someone else's override.

## 13.7 Step 6: actuate

`Vehicle.apply_control` sends the final command to CARLA. The code reads back the
stored applied command for telemetry. This is important when brake has defeated
a simultaneous throttle request: logging the pre-arbitration command would
misdescribe what the vehicle actually received.

## 13.8 Step 7: record

One `TelemetryRecord` is returned with state, truth, estimates, targets,
controller terms, pedals, path error, communication health, safety status, mode,
and computation time. `PlatoonPipeline` writes all vehicle records and updates
the run summary.

The complete data flow is therefore:

```text
CARLA frame
  -> queued sensor samples and delivered V2V messages
  -> EgoState + RelativeState
  -> Decision
  -> desired acceleration + steering
  -> throttle/brake/steer
  -> safety arbitration
  -> CARLA command and telemetry
```

## 13.9 A concrete one-tick example

Assume a follower at 22.0 m/s has:

- measured gap 23.33 m;
- target gap \(8+0.6(22)=21.20\) m;
- range rate -0.20 m/s;
- ego acceleration +0.10 m/s²;
- predecessor acceleration -0.50 m/s² from valid V2V;
- zero integral for simplicity;
- fully ramped `kff = 0.58`.

Then:

\[
e=23.33-21.20=2.13\ \text{m},
\]

\[
\dot e=-0.20-0.6(0.10)=-0.26\ \text{m/s},
\]

\[
P=0.6(2.13)=1.278,\qquad D=1.4(-0.26)=-0.364,
\]

\[
a_\text{feedback}\approx0.914\ \text{m/s}^2,
\]

\[
a_{ff}=0.58(-0.50)=-0.290\ \text{m/s}^2,
\]

\[
a_\text{combined}\approx0.624\ \text{m/s}^2.
\]

The large gap asks for acceleration, while closing motion and predecessor
braking reduce that request. Limits and filters may make the final command
smaller. The mapper then converts the final acceleration to a pedal request at
the current speed, and the safety layer checks TTC before application.

### Check your understanding

1. Which object changes when the experiment switches from ground truth to fused
   estimation, and which controller interface stays the same?
2. Why is the mapper informed after a safety override?
3. In the numerical example, explain the physical reason for the sign of every
   term rather than merely repeating the formula.
4. If telemetry shows positive desired acceleration but full brake was applied,
   which fields and stages should you inspect first?

# Lesson 14 — Telemetry, jerk, KPIs, and reproducibility

A controller demonstration is not yet an experiment. The project needs saved
inputs, outputs, acceptance rules, and enough metadata to explain a result.

## 14.1 What one run writes

`RunContext` and the telemetry classes in
[`src/platoon/telemetry/`](src/platoon/telemetry/) create:

```text
runs/<timestamp>_<scenario>_<config-hash>/
  config.yaml
  metadata.json
  telemetry.csv
  events.jsonl
  run.log
```

- `config.yaml` is the resolved input configuration.
- `metadata.json` records versions, seeds, termination, and summary metrics.
- `telemetry.csv` contains per-tick, per-vehicle signals.
- `events.jsonl` stores discrete events such as outages or safety actions.
- `run.log` contains diagnostics and warnings.

The configuration hash identifies the parameter set, while the timestamp keeps
separate repetitions distinct.

## 14.2 Settling windows

The platoon spawns at a configured initial gap and must accelerate or condition
its drivetrain. Metrics such as steady-state gap error are accumulated only
after `experiment.kpi_settle_s`. The early samples remain in telemetry; they are
not deleted or hidden.

This is a legitimate experimental window when declared in advance. It would be
misleading to inspect a failure and then choose a new window only because it
removes the bad samples.

Safety interventions and collisions are counted over the whole run. A collision
during launch remains a collision.

## 14.3 Raw jerk and comfort-band jerk

Raw jerk is the one-tick finite difference of measured acceleration. It includes
high-frequency engine, gearbox, and numerical ripple. `_BaseAgent._update_jerk`
in [`src/platoon/agents/platoon_agents.py`](src/platoon/agents/platoon_agents.py)
also low-pass filters acceleration at 0.5 Hz before differentiating it for the
comfort-band measure.

Both signals are recorded. The comfort criterion uses the filtered measure
because it concerns the motion band of the platoon controller. This processing
must be reported; filtering a signal without explaining the filter could hide a
real failure.

The project separately counts low-speed jerk, because stop-and-hold transients
have different meaning from highway ride comfort. Emergency ticks are excluded
from the comfort claim but remain visible as emergency and raw measurements.

## 14.4 Core KPIs

The main per-follower quantities include:

- mean, mean absolute, peak, and RMS gap error;
- minimum bumper gap and TTC;
- peak acceleration and deceleration;
- raw and comfort jerk;
- cross-track error;
- safety intervention count;
- V2V use, loss, latency, and age;
- estimator bias/RMS error and association rate;
- throttle effort and computation time.

`MIN_SAFE_CLEARANCE_M` and `MIN_SAFE_TTC_S` are defined centrally in
[`src/platoon/analysis/kpi.py`](src/platoon/analysis/kpi.py). A merely positive
gap is not automatically safe: 0.1 m between trucks is a near-collision.

## 14.5 Seeds and paired experiments

All random components derive their seeds from one master seed and stable
component names. When two experimental conditions use the same repetition seed,
they experience comparable noise. This is a **paired design**: differences are
less likely to be caused by unrelated random draws.

Small-sample means use Student's t confidence intervals. Peak statistics use
bootstrap intervals, whose measured coverage was weaker for the small samples;
that limitation is reported rather than ignored.

### Check your understanding

1. Why must launch samples remain in telemetry even when the steady-state KPI
   begins later?
2. What is the difference between filtering for a declared comfort metric and
   deleting inconvenient samples?
3. Why are paired seeds better than unrelated seeds for an ACC/CACC comparison?
4. Which run artifacts would you inspect to determine both what was requested
   and what actually happened?

# Lesson 15 — How string stability is measured correctly

String stability is the most delicate experiment in the project. A ratio can
look precise even when its input was not realised or the denominator is mostly
noise.

## 15.1 The disturbance

The Phase 4 leader target is a small sinusoid around 80 km/h:

\[
v_L(t)=v_0+A\sin(2\pi f t).
\]

The main scenario uses a 3 km/h amplitude. It sweeps 0.0667–0.25 Hz with five
vehicles. The amplitude is kept small so the experiment measures local control
dynamics rather than prolonged full-throttle or full-brake limits.

`LeaderProfile.target_accel` supplies the analytical derivative of the sine:

\[
a_L(t)=A(2\pi f)\cos(2\pi f t),
\]

plus speed correction in `LeaderAgent`. This improves realisation of the desired
input.

## 15.2 Extracting amplitude at one frequency

`harmonic_amplitude` in
[`src/platoon/analysis/string_stability.py`](src/platoon/analysis/string_stability.py)
does not use peak-to-peak error, which is easily contaminated by drift, noise,
and unrelated map events. It subtracts the mean and fits:

\[
x(t)\approx a\cos(\omega t)+b\sin(\omega t).
\]

The amplitude is:

\[
A_x=\sqrt{a^2+b^2}.
\]

This is a least-squares projection at the known excitation frequency. It works
with missing samples because retained values keep their original time indices.
`whole_periods` truncates the record to an integer number of periods to prevent
partial-cycle spectral leakage.

For follower error amplitudes \([0.50,0.45,0.42,0.40]\) m, the gains are:

\[
0.45/0.50=0.90,\quad0.42/0.45=0.933,\quad0.40/0.42=0.952.
\]

The worst is 0.952, so all three pairs attenuate that frequency.

## 15.3 Experimental-validity checks

A frequency point is accepted only when:

- leader input gain is between 0.90 and 1.10;
- controller-command saturation is below 1%;
- pedal saturation is below 1%;
- the requested frequency completes successfully.

These conditions protect interpretation. If the leader realises only half the
requested sine, the experiment is testing a different input. If followers spend
20% of the run at full throttle, the result is dominated by actuator authority,
not the small-signal controller. The numerical gain can still be calculated, but
it is not valid evidence for the intended claim.

## 15.4 The original failure and the correction

Earlier Phase 4 values were 4.418 string gain and 6.84 m/s³ jerk. Investigation
found three experimental problems:

- the long offline window crossed a synthetic road-loop seam;
- the leader did not accurately realise the requested sinusoid;
- high-frequency error was near the sensor-noise floor.

The corrected experiment used a seam-free 10 km offline road, improved input
tracking, whole-period analysis, and explicit input/saturation validity checks.
It retained the original acceptance thresholds. The corrected controlled result
was 0.993 gain and 0.71 m/s³ comfort jerk at `kff = 0.58`.

This is a genuine correction because it repaired the experiment and controller
conditions rather than redefining success.

## 15.5 Why the live Town04 sweep is invalid

The archived live CARLA Phase 4 run measured ACC gain 1.241 and CACC gain 1.480,
but pedal saturation was 15.9% and 18.2%, and the route introduced a large
interchange disturbance. A lower-amplitude probe still had 6.7% pedal
saturation, input gain 0.890, and comfort jerk 1.61 m/s³.

These are real observations and remain recorded as failed validity results. They
cannot confirm live string stability, and they also cannot isolate genuine CACC
string instability from route and actuator effects. A valid live test needs a
purpose-built long straight route and a CARLA-specific actuator operating point
with less than 1% saturation.

### Check your understanding

1. Why is amplitude at the known excitation frequency preferable to total peak
   error for a frequency-response experiment?
2. What bias can a partial final sine period introduce?
3. A CACC run reports gain 0.8 with 25% full-throttle saturation. Why is it not
   acceptable evidence of string stability?
4. Explain why retaining the thresholds while fixing the road, input tracking,
   and validity checks is scientifically different from weakening a test.

# Lesson 16 — The experiments and what they demonstrate

The numbered phases build evidence in the same order as the implementation.
Do not treat a later phase as proof that every earlier component is correct; use
each phase for the claim it was designed to isolate.

## 16.1 Phase 0: infrastructure

[`scripts/run_phase0_smoke.py`](scripts/run_phase0_smoke.py) checks connection,
fixed stepping, spawn geometry, actor cleanup, basic control response, and run
artifacts. If this fails, later control metrics are not trustworthy because the
simulation foundation is already wrong.

## 16.2 Phase 1: closed-loop motion

[`scripts/run_phase1.py`](scripts/run_phase1.py) uses ground truth to test PID,
actuator mapping, Pure Pursuit, and spacing without perception error. The
constant, leader-step, and sine scenarios answer different questions:

- steady cruise: offset and oscillation;
- leader step: transient recovery;
- sine: repeated dynamic response.

The main offline three-vehicle results at 80 km/h were mean steady gap error
-0.011 m, peak steady error 0.033 m, and step peaks 1.784/1.571 m for followers
1/2.

## 16.3 Phase 2: perception

[`scripts/run_phase2.py`](scripts/run_phase2.py) replaces truth control input
with radar/IMU estimation while retaining truth only for scoring. Reported
offline radar results were 0.0245 m gap RMS error, +0.0230 m bias, and 100%
association in the evaluated scenario.

This phase demonstrates that the platoon can remain controlled on measured
state. It does not prove robustness to arbitrary traffic, weather, or occlusion.

## 16.4 Phase 3: communication and fusion

[`scripts/run_phase3.py`](scripts/run_phase3.py) adds V2V latency, jitter, loss,
fusion, and degraded fallback. A total outage from 40 to 55 s caused the planner
to widen headway from 0.6 s to 1.4 s and later recover. A 30% burst-loss case
still had usable V2V on about 90.9% and 93.4% of follower ticks.

## 16.5 Phase 4: CACC and string stability

[`scripts/run_phase4.py`](scripts/run_phase4.py) and
[`scripts/sweep_string_stability.py`](scripts/sweep_string_stability.py) compare
ACC and CACC across excitation frequencies. This is the source of the offline
1.074 versus 0.993 headline result discussed in Lessons 11 and 15.

## 16.6 Phase 5: tactical scenarios

[`scripts/run_phase5.py`](scripts/run_phase5.py) evaluates the FSM in normal,
cut-in, and emergency-braking cases. Offline cut-in detection occurred 0.50 s
after lane entry. In the braking case, follower reaction met the 300 ms target
and no collision occurred.

These scripted cases show specific state transitions. They are not a claim that
the FSM handles every possible surrounding-traffic interaction.

## 16.7 Phase 6: ablations and statistics

[`scripts/run_ablations.py`](scripts/run_ablations.py) changes one factor at a
time with paired seeds. Reported comparisons include:

| Comparison | Main offline observation |
|---|---|
| ground truth vs radar | radar added about 0.072 m mean absolute gap error |
| ACC vs CACC | peak error fell from 2.648 m to 0.627 m |
| constant distance vs time headway | peak error fell from 117.75 m to 0.627 m |
| fixed planner vs FSM on benign step | no practically meaningful difference |
| no governor vs TTC governor under hard brake | minimum gap rose 2.63 m to 3.07 m, with a wide interval |

The benign-step planner result is reasonable: the FSM remains in ordinary
following, so it should not manufacture a benefit. Its purpose appears in
cut-in, degradation, and emergency conditions.

### Check your understanding

1. Why does Phase 1 use ground truth before Phase 2 introduces radar?
2. Which experiment would you use to argue that CACC, rather than another
   configuration difference, reduced peak error?
3. Why does “no difference between fixed planner and FSM on a benign step” not
   show that the FSM is useless?
4. State one conclusion that Phase 2 supports and one broader conclusion it does
   not support.

# Lesson 17 — Current verified results and honest limitations

This lesson separates what is currently demonstrated from what remains open.
The numbers come from [`docs/REPORT.md`](docs/REPORT.md) and the archived run
identifiers listed there.

## 17.1 Automated offline baseline

The current documented baseline is:

- 373/373 automated tests passing;
- 35/35 verification claims reproduced by `scripts/verify_all.py`;
- controlled offline CACC string gain 0.993;
- controlled offline worst CACC comfort jerk 0.71 m/s³.

These are extensive software and model-based checks. They do not transform the
offline model into CARLA.

## 17.2 Passing live CARLA acceptance runs

The recorded live runs used CARLA 0.9.16 on Town04 on 21–22 October 2026:

| Scenario | Result | Selected measurements |
|---|---:|---|
| Phase 0 infrastructure | 10/10 | 300 clean 20 Hz ticks; actors removed |
| Phase 1 steady cruise | 25/25 | mean gap error 0.143/0.156 m; cross-track 0.30/0.33 m |
| Phase 3 radar + V2V | 5/5 | gap RMSE 0.165/0.145 m; V2V use 100% |
| Phase 5 normal | 4/4 | minimum gap 20.72 m; jerk p99 0.98 m/s³ |
| Phase 5 cut-in | 5/5 | detection 0.35 s; minimum gap 4.50 m |
| Phase 5 emergency | 5/5 | reaction 250 ms; minimum gap 9.30 m |

The run identifiers are:

```text
20261021-191217_phase0_foundation_7569ce65
20261022-150825_phase1_steady_cruise_23c8830c
20261022-220012_phase3_steady_cruise_0e271b4e
20261022-220211_phase5_fsm_cruise_750795cc
20261022-220941_phase5_cutin_9b091834
20261022-221220_phase5_emergency_brake_c3951bee
```

## 17.3 Results that must not be overstated

The following remain limitations:

- The valid string-stability result is offline and covers one speed, headway,
  platoon size, and frequency band.
- The live Phase 4 runs fail the declared validity checks, so live string
  stability is unresolved.
- The stored actuator coefficients were fitted to the offline plant. Live
  scenarios use online adaptation; this is not the same as a validated CARLA
  identification.
- A live calibration candidate was rejected because held-out RMS error
  0.7229 m/s² was worse than the existing model's 0.7136 m/s².
- The 30 m constant-distance requirement is implemented but performed poorly;
  the main controller uses time headway and reports the difference.
- The current source has a selectable LiDAR branch, but reported end-to-end and
  live evidence remains radar based. Treat LiDAR validation as incomplete.
- Ego pose and lateral breadcrumbs use simulator state.
- General traffic, adverse weather, substantial occlusion, radio interference,
  congestion, distance-dependent loss, and message security are not evaluated.
- The ablation study changes one factor at a time and uses five repetitions.

## 17.4 How to answer “does the project work?”

A technically correct answer has scope:

> The full offline verification passes, and live CARLA acceptance passes for
> infrastructure, steady following, radar/V2V operation, cut-in response, and
> emergency braking on Town04. CACC is string-stable over the tested offline
> 0.0667–0.25 Hz band. Live frequency-response stability has not been
> demonstrated because the recorded route and actuator conditions invalidated
> that experiment.

This answer is stronger than an unqualified “yes” because every claim can be
traced to a suitable experiment.

### Check your understanding

1. Which headline result is offline only, and why does that label matter?
2. Why was the live actuator calibration rejected even though it produced a set
   of coefficients?
3. How should you describe the current LiDAR status without claiming too much or
   ignoring the implemented code?
4. Formulate a two-sentence answer to “Is your system string stable?” that gives
   both the supported result and its limitation.

# Lesson 18 — Running, inspecting, and debugging the project

You should be able to produce a run and diagnose it without guessing which gain
to change first.

## 18.1 Environment and basic commands

From the repository root, activate the configured environment and start CARLA
before live commands. The main checks are:

```powershell
python scripts\run_phase0_smoke.py
python scripts\diagnose_spawn.py --scan
python scripts\diagnose_full.py
```

Common live scenarios are:

```powershell
python scripts\run_phase1.py
python scripts\run_phase3.py
python scripts\run_phase5.py --config configs\scenarios\phase5_cutin.yaml
python scripts\run_phase5.py --config configs\scenarios\phase5_emergency_brake.yaml
```

Add `--offline` for the in-memory model:

```powershell
python scripts\run_phase1.py --offline
```

Complete offline verification is:

```powershell
python tests\run_tests.py
python scripts\verify_all.py
```

Exact setup commands and expected outputs are maintained in
[`docs/REPRODUCE.md`](docs/REPRODUCE.md).

## 18.2 Read a diagnostic in causal order

`scripts/diagnose_full.py` checks stages in this order:

1. world stepping;
2. leader motion;
3. gap measurement;
4. target gap;
5. tracking;
6. controller command;
7. actuation;
8. ability to match speed;
9. lateral control;
10. safety governor.

Fix the first failed causal stage. Examples:

- If world frames skip, controller tuning is premature.
- If measured gap disagrees with truth, fix geometry or estimation before PID.
- If target gap is wrong, fix policy/planner before control gains.
- If desired acceleration is correct but actual acceleration is too small at
  full throttle, investigate actuator calibration or vehicle authority.
- If actual acceleration follows demand but gap oscillates, then PID/CACC tuning
  is a reasonable suspect.
- If longitudinal values are good but cross-track grows, inspect path and Pure
  Pursuit rather than spacing gains.

## 18.3 Useful telemetry relationships

For one suspicious tick, compare:

```text
gap_truth -> gap/raw_gap/filtered_gap -> target_gap -> gap_error
range_rate + ego accel -> error_rate -> P/I/D/FF -> desired_accel
desired_accel -> throttle/brake -> measured accel -> jerk
v2v_age/quality -> v2v_used -> ff_term -> mode/headway
cross_track/lookahead/alpha -> steer
TTC/min gap -> safety_override -> applied brake
```

The arrows express causality. They turn a large CSV into a sequence of concrete
questions.

## 18.4 Frequent live-run problems

- **Client cannot connect:** match the CARLA Python client version to the server
  and confirm port 2000.
- **Spawn or route failure:** use automatic `spawn_point_index: -1` and
  `diagnose_spawn.py --scan`.
- **Irregular frames:** close other clients that may be ticking the same
  synchronous world, then restart CARLA.
- **Leader too slow:** inspect full-throttle saturation and mapper calibration;
  confirm the road supports the requested operating speed.
- **Good early tracking, bad later tracking:** inspect route continuity, map
  junctions, and path refresh rather than averaging the whole failure into one
  PID number.
- **Phase 4 returns a gain anyway:** check the printed validity conditions before
  interpreting it.

### Check your understanding

1. A run fails both gap tracking and follower mean speed, while desired
   acceleration is positive and throttle is saturated. Which component should
   you investigate first, and why?
2. Why is the first failed stage in the diagnostic usually more informative than
   the largest numerical failure?
3. What telemetry chain would you inspect for a sudden brake command?
4. What conditions must be checked before quoting a Phase 4 gain?

# Lesson 19 — Learn to read the source in the right order

Reading alphabetically is a poor way to learn this repository. Read by data
flow, and do one small exercise after each group.

## 19.1 Pass 1: the language shared by every stage

Open:

1. [`src/platoon/core/types.py`](src/platoon/core/types.py)
2. [`src/platoon/core/enums.py`](src/platoon/core/enums.py)
3. [`src/platoon/core/interfaces.py`](src/platoon/core/interfaces.py)

Understand these types first:

| Type | Produced by | Consumed by |
|---|---|---|
| `EgoState` | estimator | planner, controllers, mapper, safety |
| `RelativeState` | estimator | planner, longitudinal controller, safety |
| `CommStatus` | V2V channel | estimator and planner |
| `Decision` | planner | longitudinal controller |
| `ControlCommand` | mapper/safety | vehicle interface |
| `SimSnapshot` | simulation manager | platoon pipeline |

Exercise: take one telemetry row and identify which columns belong to each type.

## 19.2 Pass 2: configuration and simulation

Open:

1. [`configs/default.yaml`](configs/default.yaml)
2. [`configs/scenarios/phase1_steady_cruise.yaml`](configs/scenarios/phase1_steady_cruise.yaml)
3. [`src/platoon/config/manager.py`](src/platoon/config/manager.py)
4. [`src/platoon/config/schema.py`](src/platoon/config/schema.py)
5. [`src/platoon/simulation/carla_client.py`](src/platoon/simulation/carla_client.py)
6. [`src/platoon/simulation/world_manager.py`](src/platoon/simulation/world_manager.py)
7. [`src/platoon/simulation/vehicle_factory.py`](src/platoon/simulation/vehicle_factory.py)
8. [`src/platoon/simulation/simulation_manager.py`](src/platoon/simulation/simulation_manager.py)

Follow `ConfigManager.load`, `SimulationManager.setup`,
`VehicleFactory.spawn_platoon`, `WorldManager.tick`, and
`SimulationManager.teardown`.

Exercise: explain how changing one `--set` value reaches the object that uses
it, and find the validation rule that would reject an invalid value.

## 19.3 Pass 3: one leader

Open:

1. [`src/platoon/scenarios/leader_profile.py`](src/platoon/scenarios/leader_profile.py)
2. `LeaderAgent.tick` in
   [`src/platoon/agents/platoon_agents.py`](src/platoon/agents/platoon_agents.py)
3. [`src/platoon/control/mapper.py`](src/platoon/control/mapper.py)
4. [`src/platoon/control/lateral.py`](src/platoon/control/lateral.py)
5. `LaneCentrePath` in
   [`src/platoon/control/path.py`](src/platoon/control/path.py)
6. [`src/platoon/vehicles/vehicle.py`](src/platoon/vehicles/vehicle.py)

Trace one target speed through speed error, acceleration, pedals, steering, and
`apply_control`.

Exercise: choose 20 m/s actual speed and 22 m/s target speed. Calculate the
open-loop acceleration request and then find every place it can be limited.

## 19.4 Pass 4: one follower with perfect state

Open:

1. [`src/platoon/control/spacing.py`](src/platoon/control/spacing.py)
2. [`src/platoon/control/planner.py`](src/platoon/control/planner.py)
3. [`src/platoon/control/longitudinal.py`](src/platoon/control/longitudinal.py)
4. `PredecessorTrailPath` in
   [`src/platoon/control/path.py`](src/platoon/control/path.py)
5. `FollowerAgent.__init__` and `FollowerAgent.tick` in
   [`src/platoon/agents/platoon_agents.py`](src/platoon/agents/platoon_agents.py)
6. `PlatoonPipeline._tick` in
   [`src/platoon/agents/platoon.py`](src/platoon/agents/platoon.py)

Use the Phase 1 configuration, where truth isolates the controller.

Exercise: insert made-up `EgoState`, `RelativeState`, and `Decision` values into
the PID equations by hand and compare your result with every diagnostic field
assigned near the end of `compute`.

## 19.5 Pass 5: measured state

Open:

1. [`src/platoon/sensors/base.py`](src/platoon/sensors/base.py)
2. [`src/platoon/sensors/radar.py`](src/platoon/sensors/radar.py)
3. [`src/platoon/sensors/factory.py`](src/platoon/sensors/factory.py)
4. `RadarTargetAssociator` in
   [`src/platoon/estimation/association.py`](src/platoon/estimation/association.py)
5. `GapFilter` and `SensorStateEstimator` in
   [`src/platoon/estimation/sensor_estimator.py`](src/platoon/estimation/sensor_estimator.py)
6. [`configs/scenarios/phase2_steady_cruise.yaml`](configs/scenarios/phase2_steady_cruise.yaml)

Exercise: draw the coordinate and unit conversion from one CARLA radar
detection to the `gap` and `range_rate` fields received by PID.

## 19.6 Pass 6: communication and CACC

Open:

1. [`src/platoon/comms/transmitter.py`](src/platoon/comms/transmitter.py)
2. [`src/platoon/comms/channel.py`](src/platoon/comms/channel.py)
3. [`src/platoon/estimation/fusion.py`](src/platoon/estimation/fusion.py)
4. [`src/platoon/control/cacc.py`](src/platoon/control/cacc.py)
5. `CommAwarePlanner` in
   [`src/platoon/control/planner.py`](src/platoon/control/planner.py)
6. [`configs/scenarios/phase3_v2v_loss.yaml`](configs/scenarios/phase3_v2v_loss.yaml)

Trace one `V2VMessage` from `build`, through `send` and the in-flight heap, to
`receive`, `_absorb`, `_extrapolate`, and the CACC feedforward term.

Exercise: make a timeline at 50 ms intervals for a 10 Hz transmitter with 50 ms
latency. Mark send, delivery, controller use, message age, and timeout.

## 19.7 Pass 7: behaviour and safety

Open:

1. [`src/platoon/control/fsm.py`](src/platoon/control/fsm.py)
2. [`src/platoon/control/safety.py`](src/platoon/control/safety.py)
3. [`src/platoon/scenarios/cutin.py`](src/platoon/scenarios/cutin.py)
4. [`configs/scenarios/phase5_cutin.yaml`](configs/scenarios/phase5_cutin.yaml)
5. [`configs/scenarios/phase5_emergency_brake.yaml`](configs/scenarios/phase5_emergency_brake.yaml)

For each state, distinguish its entry condition from the target it emits. Then
trace how a safety command can supersede that target after normal control.

Exercise: construct a case where the FSM is in normal following but the safety
governor still overrides the pedals. Explain why this separation is useful.

## 19.8 Pass 8: experiments and claims

Open:

1. [`src/platoon/analysis/string_stability.py`](src/platoon/analysis/string_stability.py)
2. [`src/platoon/analysis/statistics.py`](src/platoon/analysis/statistics.py)
3. [`src/platoon/analysis/experiment.py`](src/platoon/analysis/experiment.py)
4. [`scripts/sweep_string_stability.py`](scripts/sweep_string_stability.py)
5. [`scripts/run_ablations.py`](scripts/run_ablations.py)
6. [`scripts/verify_all.py`](scripts/verify_all.py)
7. [`docs/REPORT.md`](docs/REPORT.md)

For every headline number, find the signal, analysis window, formula, acceptance
threshold, and scenario configuration that produced it.

Exercise: audit the 0.993 CACC claim. Identify the configuration file, frequency
band, number of vehicles, estimator input, amplitude estimator, adjacent-gain
formula, saturation checks, and offline/live label.

### Check your understanding

1. Why does this reading order begin with data types rather than the longest run
   script?
2. Which five functions form the shortest useful trace from a measured gap to a
   CARLA pedal command?
3. Where would you place a breakpoint to inspect a message before latency, after
   latency, after fusion, and after CACC?
4. Pick one reported result and list the code and configuration needed to audit
   it from input to verdict.

# Lesson 20 — Defending the design by reasoning from evidence

A strong defense does not depend on memorised slogans. Start from the required
behaviour, state the chosen mechanism, explain the tradeoff, and cite the
experiment that tests it.

## 20.1 A reasoning pattern for design questions

Use four steps:

1. **Problem:** What failure are we trying to prevent or measure?
2. **Mechanism:** Which equation or code path addresses it?
3. **Tradeoff:** What does the choice cost or assume?
4. **Evidence:** Which result supports the claim, and what is its scope?

Example: “Why time headway?”

1. Constant distance gave no speed-dependent margin and amplified a leader-step
   disturbance.
2. The policy uses \(d^*=d_0+hv\), and the controller uses the exact derivative
   \(\dot e=\dot d-ha\).
3. The gap varies with speed and is shorter than the brief's 30 m at the main
   operating point.
4. The paired offline ablation reduced peak gap error from 117.75 m to 0.627 m
   and removed the observed safety interventions. The required 30 m case remains
   implemented and reported.

That answer shows understanding of both engineering and assignment compliance.

## 20.2 Challenging questions you should be able to reason through

### “Why PID rather than a more advanced controller?”

Discuss the available measurements, transparent P/I/D roles, low computation
cost, easy diagnosis, and adequate verified tracking. Acknowledge that model
predictive control could handle explicit constraints and preview more directly,
but would require a better identified plant and a different validation burden.
The project adds feedforward and independent safety where PID alone is weakest.

### “Why is CACC better than simply raising PID gains?”

Higher feedback gains still react after an error or relative motion appears and
can increase noise sensitivity or oscillation. V2V feedforward supplies the
predecessor's acceleration earlier. Point to the controlled `kff=0` versus
`kff=0.58` comparison and then state its offline frequency-band scope.

### “Why trust a simulated V2V model?”

Do not claim it is a full radio simulator. Explain that latency, jitter, burst
loss, outage, reordering, timeout, and seeds create controlled information
conditions for the control study. Then name omitted effects: interference,
congestion, distance dependence, and security.

### “Why use radar when the brief mentions LiDAR?”

Explain the technical reason: radar directly supplies range and range rate, the
two longitudinal measurements. Then state compliance honestly: the source now
contains a selectable LiDAR branch, but the reported and live-accepted final
path is radar based and LiDAR lacks equivalent end-to-end validation. A future
submission claiming full LiDAR compliance needs that experiment.

### “How do you know ground truth did not leak into sensor control?”

Trace `FollowerAgent`: the active estimator supplies `ego, rel` to planning and
control; `GroundTruthEstimator` is called separately into `truth_ego, truth_rel`
for telemetry. Tests also require sensor estimates to differ from truth. Avoid
the weaker answer “because the config says sensor.”

### “Does jerk filtering make the result artificial?”

Explain both recorded signals, the declared 0.5 Hz comfort-band acceleration
filter, why tick-scale drivetrain ripple is not the same metric as platoon ride
motion, and which samples remain visible. Also acknowledge that a different
comfort standard could require a different filter or weighted acceleration
metric.

### “Why can you reject the live Phase 4 result?”

Do not reject it because the number is bad. Reject its interpretation because
the predeclared input-gain and saturation conditions failed and Town04 added a
large unrelated route disturbance. Preserve the measurements as failed
validity. State what experiment would resolve the question.

### “Is the system safe?”

Avoid an absolute claim. Explain the tested minimum gap/TTC, collision sensors,
TTC override, emergency scenarios, and live acceptance results. Then limit the
claim to the tested maps, vehicles, scripted events, and sensing conditions.

## 20.3 Work through these unseen scenarios

These are better preparation than memorising fixed answers.

### Scenario A: a large positive gap error with zero acceleration command

Possible explanations include the speed cap taking authority, jerk limiting,
output filtering, or a planner target changing. Inspect diagnostics before
changing gains. Show which values distinguish those causes.

### Scenario B: CACC has lower spacing gain but higher jerk

The feedforward may be carrying high-frequency acceleration noise or switching
too quickly with V2V validity. Examine `ff_term`, effective gain ramp, V2V age,
and the feedforward filter. A lower spacing-error gain does not automatically
satisfy the separate comfort requirement.

### Scenario C: radar gap suddenly drops by 10 m while V2V gap does not

This is a likely cut-in or mis-association. A nearer in-lane cluster can replace
the old track; fusion records a negative cross-check residual; the FSM should
enter cut-in response. If no foreign vehicle exists, investigate association
gates and sensor artifacts.

### Scenario D: follower 1 tracks well, follower 2 drifts behind at full throttle

Check follower 2's actuator delivery and speed cap first. If follower 1's output
contains a larger disturbance than the leader, also inspect string propagation.
Do not assume identical vehicle blueprints guarantee identical effective
actuation unless physics and calibration are confirmed.

### Scenario E: every steady-state check passes, but one sine frequency has gain 1.02

The platoon can be individually stable and string unstable at that frequency.
First verify input gain, denominator amplitude, whole periods, saturation, and
noise floor. If valid, report the failed frequency rather than averaging it away.

## 20.4 Your final self-test

You are ready to defend the project when you can do all of the following without
reading a prepared speech:

- draw the complete one-tick data flow;
- derive the target gap and PID derivative;
- calculate one PID/CACC command from numbers;
- explain Pure Pursuit geometry;
- describe radar association and a Kalman predict/update cycle;
- trace a V2V message through latency, fusion, and feedforward;
- distinguish planner decisions from safety overrides;
- explain individual versus string stability;
- audit the validity of a frequency-response result;
- reproduce an offline and a live scenario;
- interpret a failed diagnostic in causal order;
- state the verified results and limitations without exaggeration.

For a final practice session, choose one saved live run. Read its `config.yaml`,
`metadata.json`, and ten consecutive telemetry rows. Explain each row from state
through applied control, then connect the run-level verdict to those signals.
That exercise tests actual understanding of the project rather than recall of
this guide.

### Check your understanding

1. Use the four-step reasoning pattern to defend the independent TTC governor.
2. A professor says, “Your offline model passed, therefore CARLA must pass.”
   Explain precisely why that implication is invalid and what the offline model
   still contributes.
3. Explain the 0.993 string-gain result from experimental input to final verdict,
   including its strongest limitation.
4. Name one design choice you would retain, one you would improve next, and the
   experiment you would use to decide whether the improvement worked.
