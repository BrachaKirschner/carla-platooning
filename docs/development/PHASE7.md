# Phase 7 — Hardening, Audit and Write-Up

**Status: complete and independently verified**, with one addendum (A23–A25)
closing out the string-stability re-measurement this phase had left withdrawn.
No new functionality was added beyond what the write-up requires. This phase
audited the repository, corrected what the audit found, produced the figure
pipeline and the reproducibility procedure, and consolidated the technical debt
into one honest list.

Verified from an **untouched extraction with nothing installed and no network
access**, at the point this phase was first written: 328/328 tests and 35/35
reproducible claims, before the withdrawal recorded in `docs/REPORT.md` §7.1.
Current state, with A23–A25 applied: **342/342 tests, 33/35 reproducible
claims** — the two open claims are `scripts/verify_all.py`'s Phase 4
string-stability checks, left failing rather than relaxed, for the reason given
in §A25 and `docs/REPORT.md` §7.1. Every other number in this document is a
historical record as of when it was measured (§2.16), not a current claim.

---

## 1. What this phase added

| Deliverable | Path |
|---|---|
| Figure generation | `scripts/make_figures.py` — 5 figures, all from archived data |
| Reproducibility procedure | `docs/REPRODUCE.md` |
| Figures | `docs/figures/` |
| This audit | `docs/development/PHASE7.md` |

No module under `src/platoon/` gained a feature. `make_figures.py` is a script,
not library code, and is the only place matplotlib is imported — the Phase 0
rule that the simulation, tests and verification run on numpy and pyyaml alone
is intact and is now checked mechanically (§2.2).

---

## 2. Audit findings

Eight checks were run mechanically over the whole repository. Six passed; two
found defects. A ninth defect — the most serious — was found not by the audit
but by running the suite on Windows (§2.9), and is recorded here because how it
escaped matters as much as the fix.

### 2.1 Stale numeric claims — **2 found, both fixed**

* **Telemetry column count.** `docs/REPRODUCE.md` stated 65 columns; the schema
  has **67**. Corrected.
* **Test-suite runtime.** `README.md` claimed `~11 s`; measured **71.5 s**.
  Corrected to `~70 s`. Wrong by a factor of five, and precisely the kind of
  claim a reader would rely on when planning an evaluation session.

### 2.2 Dependency discipline — **passes**

No module under `src/platoon/` imports pandas, scipy or matplotlib. Verified by
grep *and* by importing the entire package tree and inspecting `sys.modules`:
the core stack pulls in only `numpy` and `yaml`. All 64 modules import
successfully with nothing else installed.

### 2.3 Config keys with no consumer — **passes (0)**

The audit first promised in PHASE4 §3.1, after `controller:` was found to be
validated but never read. It found `range_rate_noise_std` and `abort_gap_m` in
Phase 5, and now returns **zero**: every schema field is read somewhere outside
the schema.

### 2.4 Config keys absent from `default.yaml` — **1 found, fixed**

`simulation.strict_frame_check` was added in Phase 1 and never surfaced in the
shipped config, so a user reading `default.yaml` would not know the option
existed. Now documented with the reason it is separate from
`strict_timestep_check`. **Zero remain.**

### 2.5 Unreferenced classes — **passes (0)**

No public class in `src/platoon/` is referenced only by its own definition.
Every component is either used by the running system or exercised as an
experimental control condition.

### 2.6 Broken documentation references — **passes (0)**

Every relative link and every backticked path in all nine markdown documents
resolves to a file that exists.

### 2.7 Python version compatibility — **passes**

`requires-python = ">=3.10"`. No 3.11+ or 3.12+ syntax appears anywhere
(`except*`, `typing.Self`, `LiteralString`, PEP 695 `type` statements). Measured
on 3.12.3; the 3.10 floor is a static claim, not an executed one, and is
recorded as such in §5.

### 2.8 CARLA version consistency — **passes**

`0.9.15` appears in `pyproject.toml`, `requirements.txt`, `README.md`, the
`CarlaUnavailableError` message and the fake's `__version__`, and nowhere
disagrees.

### 2.9 A leaked log file handle — found on Windows, invisible on Linux

**Found by the user running the suite on Windows: 35 of 313 tests failed.**

`setup_logging()` attaches a `FileHandler` writing `run.log` into the run
directory, and nothing closed it when the run ended — only the *next*
`setup_logging()` call did, so the last run of any process leaked it
regardless of platform.

POSIX permits unlinking an open file, so on Linux every test passed and the
leak was silent. Windows refuses, so every integration test that writes into a
`TemporaryDirectory` failed at cleanup with
`PermissionError: [WinError 32] The process cannot access the file because it
is being used by another process`.

Fixed by adding `close_log_file()` and calling it as the final step of
`SimulationManager.teardown()`, after everything that might still want to log.
A sweep of the full stack — sensors, V2V, FSM, cut-in — confirmed this was the
**only** leaked handle: zero file objects remain open on the run directory
afterwards.

Two regression tests were added, and deliberately assert on the *handler*
rather than on directory removal, so they fail on Linux too:
`test_log_file_handler_is_closed_when_a_run_ends` and
`test_close_log_file_is_idempotent`.

**This is the clearest limitation of the verification in this project: it was
only ever executed on Linux.** Every claim about determinism, artefacts and
reproducibility held there and one of them did not survive contact with a
second platform. The audit in §2 checked the repository against itself; it
could not check it against an operating system it never ran on.

### 2.10 Spawn geometry stalled on a real CARLA lane graph

**Found by the user running `run_phase0_smoke.py` against CARLA 0.9.16 /
Town04.** All three vehicles spawned at the same point; the reported gap was
**exactly −8.47 m**, exactly minus one vehicle length, i.e. exactly zero
longitudinal separation.

Two independent faults combined:

* **`_walk_back` assumed progress.** It decremented its distance budget by the
  *requested* step on every iteration. `waypoint.previous()` can return a
  waypoint at (or very near) the current position — at a road boundary, inside
  a junction, or where the lane's `s` does not advance — so the budget was
  consumed without the waypoint moving. The offline fake always advanced, so
  this was invisible in every test.
* **The overlap was not caught at spawn time.** CARLA's collision check does
  not see an actor until the world ticks, and the factory spawned all vehicles
  before ticking, so three overlapping spawns all succeeded. Verification then
  ran only after the whole platoon existed.

Fixed on both fronts: the walk now measures achieved displacement, budgets what
it *achieved* rather than what it asked for, and aborts after three
non-advancing steps with a diagnosis; and each follower's gap is verified
against the vehicle ahead the moment it is spawned.

`scripts/diagnose_spawn.py` was added to measure the lane graph directly —
per-step requested versus achieved displacement — and `--scan` ranks every
spawn point on the map by usable lane, printing the `spawn_point_index` to use.

Two regression tests reproduce the exact failure against a fake whose
`previous()` stalls, and confirm a healthy lane graph still spawns normally.

**This is the second defect found by running on a platform the audit never
covered** — the first being §2.9. Both were invisible to the offline fake by
construction: the fake is a model of CARLA's *interface*, not of any particular
build's map data. That limitation is now stated explicitly in §5.2.

### 2.11 Spawn geometry measured before the world published it

The true cause of the live failure in §2.10, found after the first fix proved
insufficient — the stall guard added there did **not** fire, which disproved
the lane-graph hypothesis and pointed elsewhere.

CARLA publishes actor state through the world **snapshot**, which advances only
on `tick()`. A freshly spawned actor reports the **origin** from
`get_transform()` until then. `spawn_platoon` measured spacing without ticking,
so every vehicle returned the origin, every longitudinal separation was exactly
zero, and every gap came out as exactly minus one vehicle length — the −8.47 m
observed. The same delay explains why CARLA did not reject the overlapping
spawns: an unpublished actor has no collision volume.

**The offline fake published the spawn transform immediately**, so no test
could have caught this. The fake now models the snapshot delay, the failure
reproduces offline (−8.40 m, the fake's asset length), and the factory takes a
`settle` callable and advances the world twice before measuring anything.

Four existing tests failed once the fake became faithful — they constructed a
world without synchronous mode, a configuration the project never runs in. They
now use a synchronous world; the two that verify settings *restoration* still
start asynchronous, which is the state being restored to.

Two regression tests were added: one asserting the achieved gaps, one asserting
the fake's fidelity guarantee that an unticked actor reports the origin.

**A fake that is easier to satisfy than the real thing is worse than no fake**,
because it converts an absent test into a passing one. Both live defects found
so far (§2.10, §2.11) were of exactly this shape.

### 2.12 Spawn across a bend, and a diagnostic that judged the wrong quantity

The live run got past §2.11 and produced a *different* wrong answer: follower 1
reported a gap of **3.46 m** against a 20 m target, while follower 2 reported
**exactly 20.00 m**. Only the pair straddling a junction was wrong.

Town04 spawn point 0 turns roughly **130 degrees through a junction** within the
57 m the platoon occupies. Vehicles are placed along the lane *arc*, but spacing
is measured bumper-to-bumper along the follower's *heading*, so across a bend
the projected chord is far shorter than the arc: 28.47 m of lane measured as
11.93 m of projection. Follower 2 sat wholly on the straight section and was
therefore exact.

A highway platoon is a straight-road construct. Rather than complicate the
spacing definition, `VehicleFactory` now measures total heading change across
the walk and refuses to spawn beyond 20 degrees, naming the diagnostic that
finds a usable spawn point.

**The diagnostic was also judging the wrong quantity.** It compared
*straight-line displacement* (44.6 m) against the required length (57 m) and
reported FAIL — but the platoon needs 57 m of *lane*, and 57 m of lane is
exactly what was there. It would have rejected any curved-but-usable stretch
while accepting the bend that actually broke the spawn. It now reports arc
length and heading change as separate criteria, and `--scan` ranks spawn points
by straight, junction-free lane rather than by displacement.

### 2.13 The root cause behind §2.10–2.12: a hard-coded spawn point

Three consecutive live failures — vehicles stacked at the origin, a gap of
3.46 m, an 89-degree bend — all traced to the same thing: **the shipped
`platoon.spawn_point_index: 0` is not usable on Town04 under CARLA 0.9.16.**

A platoon requires a straight, junction-free stretch at least
`(size-1) x (gap + length)` long. Which spawn points satisfy that differs
between maps *and* between CARLA builds, so **a hard-coded index cannot be
portable**. Each fix so far improved the diagnosis while leaving the user to run
a diagnostic and edit a config — treating the symptom.

`spawn_point_index` now defaults to **-1, meaning auto-select**. The factory
measures every spawn point on the map it is actually given, and picks the
straightest stretch that fits. The choice is logged and written into the run
metadata (`spawn_point_index`, `spawn_point_auto_selected`), so the run stays
reproducible and the selection is auditable.

A non-negative value still pins a specific point and is validated as given: a
user who deliberately chooses an index is told it is unusable rather than being
quietly moved somewhere else. If no spawn point qualifies, the error says so and
suggests a longer map or a smaller platoon.

**The general lesson.** The offline fake modelled CARLA's *interface* faithfully
but its *map* not at all — one straight infinite lane. Every map-dependent
assumption in the project was therefore untested, and three of them were wrong.
Interface fidelity is not scenario fidelity.

### 2.14 A colour constant used but never defined

`run_phase0_smoke.py` used `YELLOW` in the spawn-failure hint added in §2.10 but
never defined it, so the error path itself raised `NameError` — masking the
diagnosis it existed to print. Every script is now checked mechanically for
colour constants used but not defined; no others were found.

### 2.15 A config key that described the experiment but did not drive it

`experiment.repetitions` was read by nothing: `ExperimentRunner` took its count
as a constructor argument and `run_ablations.py` from `--repetitions`, so the
field documented an intent it could not enforce. This is a milder form of the
Phase 4 defect where `controller:` was validated but never read. Now wired as
the default, with `--repetitions` overriding it.

### 2.16 The historical-record convention — **clarified**

Each phase report states counts as of that phase: PHASE1 says 162 tests, PHASE5
says 284, and the current total is 313. That is correct for a historical
record, but a reader could not distinguish it from a stale number. Every report
from Phase 0 to Phase 5 now carries an explicit note saying so and pointing to
the current totals. `PHASE0.md`'s "46 columns" is covered by the same note.

---

## 3. Figures

Five figures, every one generated by `scripts/make_figures.py` from a run's
telemetry CSV or a sweep's JSON output. None is drawn by hand or exported from
a notebook, and `--force` re-runs the underlying experiments rather than
reusing cached artefacts.

| figure | content | source |
|---|---|---|
| `fig1_string_stability.png` | error gain vs `kff`, two frequencies, with the stability boundary drawn | sweep JSON |
| `fig2_acc_vs_cacc.png` | spacing-error traces for all four followers, ACC vs CACC | telemetry CSV |
| `fig3_ablations.png` | peak spacing error across all five studies, 95% CI, log scale | ablation JSON |
| `fig4_cutin.png` | gap and FSM state through a cut-in | telemetry CSV |
| `fig5_v2v_degradation.png` | headway widening through a V2V outage | telemetry CSV |

Figure 3 uses a log axis deliberately: the constant-distance arm is three orders
of magnitude worse than the others, and a linear axis would flatten every other
comparison to zero.

`docs/figures/` is committed — figures are report content — while `runs/` is
git-ignored, because artefacts are regenerated rather than archived.

---

## 4. Reproducibility

`docs/REPRODUCE.md` is the single procedure: environment, the one command, full
regeneration, seeds and determinism, the live-CARLA path, artefact contents,
expected results, and troubleshooting.

The strongest property found during this audit, and now documented:

> **No installation is required.** Every script bootstraps `src/` onto
> `sys.path` itself. A clean extraction reproduces 328/328 tests and 35/35
> claims with nothing installed and no network access.

This matters for evaluation: a marker on a locked-down machine can still
reproduce every result.

`scripts/verify_all.py` remains the single command that regenerates every
quantitative claim in every report — 35 of them, in about 170 seconds, without
a simulator. A report whose numbers cannot be regenerated is an assertion, not
a result.

---

## 4b. Live CARLA: the offline model masked five assumptions

Running every phase against CARLA 0.9.16 produced behaviour **fundamentally
different from what Phases 1-6 report**: the leader left the carriageway within
seconds, followers piled into it, and every phase looked visually identical
because nothing downstream of the crash ever ran. The reported numbers -- 2072
m/s^2 of deceleration, 7146 m/s^3 of jerk, ~1900 governor interventions -- are
**collision impulses, not control output**. They are consequences, not defects.

Five assumptions in the implementation were false on a real simulator, and each
was invisible offline because the fake models CARLA's *interface* but its *map*
not at all -- a single straight infinite lane.

### A1. The radar sign resolver assumed boresight returns are static

It took the median radial velocity of near-boresight returns, assuming
infrastructure whose |velocity| equals the ego's speed. But the **predecessor
sits on the boresight**, 20 m ahead, moving at the ego's speed, so its relative
velocity is ~0 and it dominates the median. Measured: ratio **-0.00**, "check
inconclusive", unverified sign left in place. With the wrong sign, static clutter
passes the ground-speed filter and the nearest clutter becomes the target.

Consequences: association **4.9%**, gap RMS **244 m**, gap **-1.16 m at
t=1.3 s**, followers in `ABORT` **99%** of ticks. This one assumption accounts
for essentially all of Phases 2, 3 and 5.

Fixed by isolating the static population -- returns whose |velocity| / ego speed
lies in [0.5, 1.6] -- instead of taking the median of everything.

### A2. The leader's path took `options[0]` at every road change

`LaneCentrePath` preferred the same `road_id`/`lane_id` and fell back to
`options[0]` otherwise. OpenDRIVE roads are short segments, so that fallback
fires constantly, and at a junction `options[0]` is arbitrary -- on Town04 it
diverted the leader onto a slip road and off the carriageway. The fake has one
infinite lane, so this branch never executed in any test.

Fixed: where the road changes, take the **straightest continuation** by heading.

### A3. Spawn selection validated the lane behind, never ahead

Auto-selection measured the lane *behind* the head vehicle -- correct for
*placing* a platoon -- but the leader **drives forward**, and a 300 s run at
80 km/h needs ~8.7 km of continuous lane. Nothing checked that.

Fixed: candidates must also have the required drivable lane ahead, computed by
`SimulationManager` from the run duration and cruise speed. A closed highway
loop is detected and satisfies any budget.

### A4. A false frame discontinuity at every teardown

Destroying a batch of actors consumes a server frame, so the checked tick across
it reported `frame discontinuity at tick N` at the end of **every live run** --
an alarming error on a run that had been perfectly deterministic. Teardown now
uses `tick_raw()`, which bypasses the determinism check because teardown is not
part of the simulation.

### A5. A fixed cut-in threshold that changed meaning with the asset

The cross-check trigger was a fixed **2 m**: 24% of a firetruck, 40% of a box
truck. It now scales with vehicle length.

### A6. The path could hop to a parallel lane — and my own fix caused it

Found from a live telemetry trace, not inference. The leader tracked its lane
perfectly (cross-track error 0.01 m at t=18 s), then the error jumped to
**14.86 m** at t=23.6 s — roughly four lane widths. Pure Pursuit saturated at
full lock (steering at 1.000 for **71%** of the run), the leader left the
carriageway and hit a structure at t=24.15 s with a 232 m/s^2 impulse, and the
run continued for another **52 seconds** logging a stationary vehicle.

The cause was the A2 fix in this same phase. Replacing `options[0]` with "the
straightest continuation" selects on **heading difference alone** — and on a
divided highway the adjacent lane and the opposite carriageway have *identical*
heading, so a hop into another lane group carries no penalty at all. I replaced
a bug that picked an arbitrary lane with one that picked a parallel lane
confidently.

Three corrections:

* **Spatial contiguity first, heading second.** A genuine successor is one step
  away. A candidate further than 2.5x the step is a different lane whatever its
  heading, and the path is **truncated** rather than continued across the
  discontinuity — the controller then holds its heading, which is recoverable.
* **A cross-track sanity limit** (`lateral.max_cross_track_m`, 6 m). Beyond a
  few lane widths the path is not this vehicle's lane, and steering hard towards
  it is worse than holding heading. The controller now refuses.
* **A leader watchdog.** A stationary leader that is commanded to cruise raises
  `RunAbortedError` after 4 s. Nothing acted on collisions before -- the leader
  had no collision sensor and `should_continue` never checked vehicle health --
  so a crashed run produced a full-length log whose impact impulses became the
  reported "peak deceleration of 2072 m/s^2" and "2124 governor interventions".

**Why no test caught it.** The offline lane is perfectly straight, so across all
325 tests the leader's steering output is **0.000** and its cross-track error is
**0.00** for every tick of every run. The lateral controller is exercised only by
unit tests on synthetic geometry; it has never been exercised in closed loop on a
curved road. That is now the most significant untested path in the project.

### A7. The leader should never have been steered by this project

The decisive fix, and the user identified it before I did: *"shouldn't the code
not be dealing with controlling the leader truck?"*

The assessed contribution is the **follower** platooning logic. The leader only
has to be a plausible lead vehicle. Hand-rolling its lane following imported an
entire class of map-dependent failure the project is not about, and every one of
A2, A3 and A6 was a symptom of that single decision.

**The leader's steering is now delegated to CARLA's Traffic Manager**
(`leader.use_autopilot`, default true). No lane-graph walking, no cached path,
no parallel-lane hop, no steering saturation -- the simulator handles junctions
and curvature because it is part of the simulator. Live result: the leader drove
812 m with steering at 0.000 and a stable heading, where previously it left the
carriageway within 24 s.

**Autopilot is restricted to the `constant` profile**, decided from the profile
rather than per scenario. Every other profile is an *excitation* whose exact
trajectory the experiments measure against, and the Traffic Manager tracks a
desired speed with its own lag: under autopilot the emergency-braking scenario
reported "no reaction" because the leader never braked, and the CACC ablation
inverted because the step was flattened.

**Traffic Manager defaults are wrong for a highway platoon.** With them, the
leader correctly stopped at a red light 44 s into a cruise run, the platoon
closed up behind it, and the watchdog aborted. Lights and signs are now ignored
and automatic lane changes disabled -- a lane change would appear to the
followers as a lateral step propagating down the breadcrumb trail.

### A8. A working platoon was invisible

The followers travelled 821 m and 809 m, tracking correctly the entire time, and
the user could not see them: the spectator camera stays where the map loaded it
and the platoon leaves the frame within seconds. A correct run was
indistinguishable from a failed one.

`carla.follow_platoon` (default true) keeps the camera behind the platoon. It
reads no state and affects nothing the simulation depends on. That this was
missing for seven phases is a fair criticism of a project whose entire output is
a simulation.

### A9. Findings from an independent review

An external reviewer was asked to audit the repository without modifying it.
Five specific claims were made; **three were correct and had been missed here.**

**`forward_required` was computed and never used.** `SimulationManager` derives
the drivable lane the leader needs from the run duration and cruise speed, then
constructed `VehicleFactory` without passing it -- an edit that silently did not
apply because it targeted a two-line call signature that is one line in the
source. The factory used its 500 m default while a 300 s run at 80 km/h needs
8.7 km, so spawn selection accepted stretches that run out of road. **This is
the correct root cause of the A3 symptom, and the A3 "fix" never took effect.**

**Two spectator implementations were fighting.** `SimulationManager` already
followed the camera (`simulation.spectator_follow`) via
`WorldManager.follow_with_spectator`. A second implementation was added to
`PlatoonPipeline` without noticing, writing the same viewport on a different
tick interval. The camera is a simulation concern; the duplicate has been
removed and the surviving implementation now frames the platoon's midpoint and
widens with its length, so followers stay in shot.

**The leader had no route.** With autopilot engaged but no route set, the
Traffic Manager chooses randomly at every junction -- so the leader could take a
slip road mid-experiment, and the followers, tracking its breadcrumb trail,
would follow it off the highway. It is also not reproducible, which matters more
than the aesthetics. A repeating straight-ahead route is now imposed.

Two claims did **not** hold, and are recorded because an audit is only useful if
its errors are also checked: a "TODO/placeholder" in `control/planner.py` was a
match on a comment stating *"This is not a placeholder to be deleted later"*, and
`README.md` does not describe Phase 7 as outstanding.

Removing the duplicate camera orphaned three config keys, which the
unconsumed-key audit then caught -- the audit doing its job on a defect
introduced by the fix that ran minutes earlier. All three were removed; the count
is back to zero.

### A10. The follower trail path diverged after its buffer filled

With the leader finally stable for a full 80 s run, the failure moved to the
followers: cross-track error grew monotonically to **101 m**, at roughly 5 m per
tick. That is 100 m/s of apparent lateral motion, which no vehicle can produce --
the *measurement* was running away, not the truck.

`PredecessorTrailPath` stores breadcrumbs in a **bounded** deque and keeps a
search hint so the per-tick match is O(1) rather than O(n). Once the deque is
full, every append shifts all local indices down by one, but the hint was stored
as a *local* index and never adjusted. It therefore drifted forward by one
position per append, and because the search only ever moves **forward** it could
never recover: the follower targeted a point progressively further along the
trail, and the error grew without bound.

Offline runs never filled the buffer, so no test could see it. Fixed by storing
the hint as a **global** index and counting evictions. Verified at 12x buffer
overflow: worst cross-track error 0.0000 m, previously unbounded.

**The cross-track guard was making it worse.** Introduced two revisions earlier
to stop the leader chasing a path in another carriageway, it responded to a large
error by refusing to steer -- which guarantees the error keeps growing, so the
condition never clears. The guard had become the cause of the divergence. It now
asks the path to **re-anchor** (a full rescan, the escape hatch the forward-only
search otherwise lacks) and keeps steering.

That is twice in this phase that a guard added to contain a symptom became a
defect in its own right. A guard that removes a control authority must always
have a route back.

### A11. The camera teleported

The spectator was moved every few ticks with no smoothing; at 22 m/s that is a
jump of tens of metres, and the trucks appeared to blink in and out of frame. It
now updates every tick with exponential smoothing, so it chases the platoon.
Cosmetic, and it touches nothing the simulation reads -- but a demonstration
that cannot be watched is not a demonstration.

### A12. THE ROOT CAUSE: the offline model could not fail the way CARLA fails

Measured, before changing anything:

```
max |steer| across every follower, every test : 0.000000
max |cross-track error|                       : 0.000000
max leader yaw change per tick                : 0.000000 deg
```

**328 tests passed against a world in which steering, curvature and cross-track
error were identically zero.** The fake modelled one perfectly straight infinite
lane, and the vehicle model *stored* the steer command without ever applying it.
Every vehicle was on rails.

This is the single explanation for the whole live-versus-offline divergence.
A2, A3, A6, A7, A10 and A11 were all lateral or map-geometry defects; none of
them was reachable by any test, because a controller whose steering output has
no effect cannot steer wrongly, and a road with no curvature cannot be departed
from. The suite was not weak in places -- it was structurally incapable of
detecting this entire class of fault, while reporting 100% success.

**The fake is now a road, not a line:**

* **Real geometry.** 220 m straight, then a constant 500 m radius bend --
  0.044 rad/s of yaw rate and ~1.0 m/s^2 of lateral acceleration at 22 m/s, a
  firm but ordinary motorway sweeper. Parameterised by arc length, so
  `next`/`previous` advance exactly the requested distance however sharp the
  bend, and curvature is analytic. Verified: the position/arc-length inverse
  round-trips to 0.00 m.
* **Real steering.** A kinematic bicycle model: `yaw_rate = v tan(delta) / L`.
  The steer command now moves the vehicle.
* **Parallel lanes.** `next()` returns the continuation *and* the adjacent lane,
  which have identical heading. A path builder that selects on heading alone can
  now hop carriageways offline -- the exact defect that reached Town04.
* **A lane-keeping autopilot surrogate**, following the road rather than holding
  a heading, so the Traffic Manager stand-in does not smuggle the straight-lane
  assumption back in.

**First result on the honest model:** the leader rounds a 40-degree bend, and
for the first time in this project the followers genuinely steer (max 0.006) and
hold cross-track error to 0.10 m. Gap control on the curve is sound: mean error
**0.027 m**.

**Four tests failed immediately** -- tests that had passed for seven phases:

* *"the tail of the trace is tighter than the head"* (Phase 1) encoded a
  straight-road assumption. On a curve the platoon settles to a small
  steady-state offset, so the tail is legitimately no tighter. Replaced with a
  test that the tail is small **and stable**, which tests convergence without
  assuming straightness.
* *"perception must cost at least half the ground-truth error"* (Phase 2) is not
  a valid inequality on a curve: ground truth is the inter-origin distance
  projected on the follower's heading, while radar range is a chord to a
  predecessor sitting off-boresight. They measure different things. Both arms
  are now required to hold the platoon; the perception cost is quantified
  properly in `run_phase2.py` against a common reference.
* Two remain **genuinely failing** and are recorded in §5 as open.

### A13. The gap measurement collapsed on a bend — the longitudinal root cause

Diagnosed from a live trace showing follower 1 at **+112 m mean gap error**
while its instantaneous **minimum gap was 5.3 m**. Those are only compatible if
the measurement is wrong, not the vehicle.

`bumper_to_bumper_gap` projected the centre-to-centre vector onto the
**follower's heading**. That is exact when the vehicles are collinear and
collapses as `cos(bearing)` when they are not:

| bearing | projected gap (true separation 21 m) |
|---|---|
| 0° | 21.00 m |
| 30° | 18.19 m |
| 60° | 10.50 m |
| 89° | 0.37 m |
| 120° | **−10.50 m** |

Past 90° a leader *ahead* reads as being *behind*. Worse, the error is
**positive feedback**: the projection under-reads, so the controller believes it
is too close and drops back, which increases the bearing, which makes it
under-read further. That is the runaway that put a follower 112 m behind while
its neighbour was rear-ended at 0.06 m and 453 m/s² — an impact, not braking.

The fix measures true separation whenever the leader is genuinely ahead, and
keeps the signed projection when it is behind so an overlap or overtake still
reads negative. Straight-line separation still under-reads the arc a vehicle
must travel, but by **0.006 m** at a 21 m gap on a 500 m radius rather than by
tens of metres.

**The unit test asserted the defect.** `test_bumper_to_bumper_projects_onto_the_follower_heading`
required the pure projection and passed throughout — it encoded the bug as the
specification. It has been replaced by a test that the gap does **not** collapse
with bearing, plus one that a vehicle behind still reads negative.

### A14. THE LONGITUDINAL ROOT CAUSE: the actuator model was wrong for the vehicle

Identified from `scripts/diagnose_full.py`, which instruments each stage of the
control chain separately. Two facts settled it:

* the followers were at **full throttle for 58% and 62% of ticks**, commanding
  the maximum +1.5 m/s^2, and still losing ground;
* the leader averaged **15.9 m/s** against a commanded 22.2 m/s, dropping to
  **4.0 m/s**.

Evaluating the shipped actuator model directly:

| speed | max acceleration at full throttle |
|---|---|
| 0 m/s | 2.05 m/s² |
| 10 m/s | 1.55 m/s² |
| 15 m/s | **0.89 m/s²** |
| 22 m/s | **0.36 m/s²** |

**Above 10 m/s the model itself cannot deliver the 1.5 m/s² the controller is
allowed to ask for.** `throttle_for` inverts the model, returns 1.0, and the
demand is silently never met: the controller keeps asking, the throttle stays
pinned, and the gap grows without bound. The model was fitted to the offline
fake vehicle, not to a 10-tonne CARLA truck.

This is the calibration gap flagged since Phase 1 -- now demonstrated to be the
*cause* of the live failure rather than a caveat about precision. It looks
exactly like a broken controller and is not one.

**Three corrections:**

1. **Detection.** Sustained full throttle that fails to meet a positive demand
   now raises a warning naming it as a calibration fault and giving the command
   to fix it. Previously silent.
2. **Online adaptation** (`mapper.adaptive_gain`, default on). The mapper
   compares the acceleration it asked for against the acceleration measured and
   corrects a single multiplicative gain, bounded to [0.25, 4.0] and learned
   slowly. Verified against a vehicle delivering 40% of the model's prediction:
   the gain converges and the demand is met. This does not replace
   `calibrate_throttle.py`, which fits the full five-coefficient model properly;
   it is the safety net for when that has not been run against this vehicle.
3. **The leader now actually holds its speed.** The Traffic Manager was slowing
   for other traffic and junctions, turning a "constant speed" scenario into a
   large unscripted disturbance. It is now told to ignore both.

The adaptation also fixed the Phase 5 cut-in test that had been failing on the
curved-road model, which is consistent: a follower that cannot accelerate cannot
respond to a cut-in either.

### A15. Independent review #2 (GitHub Copilot): claims checked

A second external review was obtained. Its architectural summary is accurate.
Its four specific criticisms were checked against the repository rather than
accepted, with mixed results.

**"Committed `__pycache__` and run artefacts" — false for the shipped package.**
`find` returns zero such files. The reviewer was reading a working directory
that had been used to run the scripts; `runs/` is git-ignored and the packaging
step strips both. Worth noting because it is the kind of claim that sounds
plausible and would have been accepted without checking.

**"Wrong config combinations can fail late" — legitimate concern, disproved by
measurement.** The estimator, planner, controller and safety monitor are all
selected by config string, so this is exactly the right thing to worry about.
All **36 combinations** (3 x 3 x 2 x 2) were executed through a real pipeline,
not merely constructed: **36/36 ran**. This is now a permanent contract test,
`test_every_component_combination_actually_runs`, because the argument is worth
less than the evidence and the evidence should not be thrown away.

**"`platoon_agents.py` is very large" — correct, and the measurement is worse
than the line count suggests.** 857 lines, but the distribution is what matters:

| | lines | methods |
|---|---|---|
| `_BaseAgent` | 68 | 4 |
| `LeaderAgent` | 341 | 11 |
| `FollowerAgent` | 370 | 14 |
| **`FollowerAgent.tick`** | **202** | — |

A single 202-line method runs the entire per-tick chain: comms, estimation,
planning, longitudinal control, lateral control, actuator mapping, safety
governing and telemetry. Several defects in this phase hid there precisely
because the stages are not separable -- the leader watchdog, the FSM context
assembly and the telemetry wiring are all interleaved in one scope. This is
recorded as the principal remaining structural debt in §5.4. It is a refactor,
not a bug fix, and it is not attempted this late in the project.

**"Offline-vs-CARLA tuning mismatch is the biggest external validity risk" —
correct, and now demonstrated rather than suspected.** See A12 and A14.

The reviewer also suggested live-CARLA smoke tests in CI. That is right in
principle and impossible here: no CI is configured (§5.4) and the author has no
CARLA. `scripts/diagnose_full.py` is the manual substitute.

### A16. Independent review #3: an execution trace, and the defect it exposed

The third review traced one complete follower tick through the running code
rather than reading it. Its call path is accurate and matches the
implementation. Two of its findings were confirmed and one was misleading -- in
a way that turned out to be *our* fault, not the reviewer's.

**Confirmed: GNSS and LiDAR are attached but do not reach control.** GNSS is
spawned and polled and nothing consumes `gnss_sample()`; LiDAR exists only in
the schema. Both are documented in §5.3 as deliberate scope boundaries, and the
trace independently confirms the boundary is where the documentation says.

**Misleading, because the telemetry was wrong.** The reviewer reported
`desired_accel = +1.19`, `throttle = 1.0`, `measured accel = -0.74` and
concluded the *actuation* stage was failing -- the vehicle not delivering what
the mapper commanded. That reading is reasonable from the data, and the data was
false.

`Vehicle.apply_control` resolves a simultaneous throttle and brake by zeroing
the throttle: **brake wins**. But telemetry recorded the mapper's
*pre-arbitration* command, so a tick on which the vehicle actually received full
BRAKE was logged as `throttle=1.0`. "Commanded to accelerate, decelerating" is
then the obvious conclusion, and it points diagnosis at the actuator model
instead of at the governor.

Checked against the calibrated model, the claim is impossible on its own terms:
full throttle yields positive acceleration at every speed below the 28.1 m/s
top speed. A negative acceleration at genuine full throttle cannot happen, which
is what exposed the logging fault.

Telemetry now records the **applied** pedals, read back after arbitration.

**The failing test it identified was real, and was measuring the wrong
quantity.** `test_outage_triggers_degraded_mode_and_recovery` asserted on
*peak* comfort jerk, a threshold predating the Phase 5 decision (PHASE5 §4) to
judge comfort on the **p99** with the peak reported alongside. Every run script
had moved to p99; this test had not, so it was mirroring criteria it no longer
matched. Measured post-settling: **p99 2.38, peak 6.32 m/s^3, minimum gap
21.3 m**. The residual is genuine and is a COMFORT failure during outage
recovery on a curved road, not a safety one -- no collision occurs. It is
recorded as open in §A17 and the test now asserts p99 plus a positive gap.

With that corrected the suite is **330/330 on the honest curved-road model** for
the first time.

### A17. THE LEADER: delegating speed to the Traffic Manager was the wrong trade

The launch trace finally showed the origin, and it was the leader all along.
First three seconds of a "constant 80 km/h" run:

| t | follower speed | **vehicle ahead** | throttle |
|---|---|---|---|
| 1.2 s | 21.95 | **21.95** | 0.50 |
| 2.7 s | 21.55 | **17.32** | 0.00 |
| 5.6 s | 16.54 | **13.49** | 0.00 |
| 10.0 s | 4.76 | **15.71** | 0.01 |

The leader dropped from 21.95 to 17.32 m/s within 1.5 s of the start, and to
4.0 m/s later, against a commanded 22.2. The follower released throttle,
overshot down to 4.8 m/s, then chased. **The follower was behaving correctly.
Its 190 m gap was a correct response to a broken input**, and every downstream
KPI -- tracking, throttle saturation, governor rate -- was measuring the Traffic
Manager rather than the controller.

**The design error.** A7 delegated the leader's steering to the Traffic Manager
to escape a class of map-geometry defects, and that part was right. But CARLA's
`set_autopilot` is all-or-nothing: it takes throttle, brake and steering
together. The Traffic Manager treats a desired speed as a *target it may
override* -- it slows for curves, junction approaches, perceived hazards and its
own comfort model. So the leader's velocity trajectory, which is the
experiment's **independent variable**, became something the project could not
set.

Configuring the TM (`ignore_lights`, `ignore_vehicles`, `set_desired_speed`)
treated the symptom and did not restore control, because none of those calls
makes the speed a guarantee.

**The fix restores the correct split:**

* **steering from the Traffic Manager** -- it does lane keeping well, and our
  own path code repeatedly got it wrong on real maps (A2, A6, A10);
* **speed from the scripted profile** -- read the TM's steer command back each
  tick, and apply our own throttle and brake with it.

The offline fake now models the pedal handover, so the split is exercised
offline instead of assumed. Verified: with autopilot alone the fake vehicle is
driven by the TM; once the caller applies its own control, the caller's pedals
win.

**Result.** The launch gap holds at 21.3 m (was opening 74.6 m before the KPI
window), and the phases that had been failing on the honest curved-road model
recover completely:

| | before | after |
|---|---|---|
| `run_phase1` | 8/8 | 8/8 |
| `run_phase2` | 4/6 | **6/6** |
| `run_phase3` | 3/5 | **5/5** |
| `run_phase5` | 3/4 | **4/4** |
| `diagnose_full` | — | **22/22** |
| test suite | 330/330 | 330/330 |
| `verify_all` | 29/34 | **35/35** |

The A13/A16 open defects -- V2V outage recovery and cut-in detection on a curve
-- are resolved by this fix. They were consequences of the leader's speed
collapse, not independent faults. This is the third time in Phase 7 that
several apparently distinct failures had one upstream cause.

### A18. The Traffic Manager fix was itself reckless

The A17 fix worked offline and made the leader drive off the road on live
CARLA within seconds. It was over-permissive in three ways at once:

* **`global_percentage_speed_difference(-50.0)`** authorises **150% of the road
  limit** -- 135 km/h on a 90 km/h section -- when the platoon only ever wanted
  80 km/h. The absolute speed is already set per-vehicle by
  `set_desired_speed`; the global setting only needs to stop the Traffic
  Manager's default (~30% *below* the limit) from binding. Reduced to **-10%**.
* **`ignore_vehicles_percentage(actor, 100.0)`** tells the leader to drive
  through anything. It was meant only to stop it braking for its own
  followers. Reduced to **50%**, which achieves that without licensing the
  leader to ignore other road users -- a platoon that ignores traffic is not a
  platoon experiment.
* **`set_global_distance_to_leading_vehicle(1.0)`** applied a global setting to
  fix a single-vehicle problem. Removed.

There was also dead code: `manager.set_boundaries_respawn_dormant_vehicles if
False else manager.ignore_walkers_percentage(...)` -- a branch that could never
take its first arm, left behind while editing. Removed.

**The general failure here is the one worth recording.** Faced with "the leader
is too slow", the fix chosen was the maximal one: remove every constraint. That
made the offline model pass and the real simulator fail dangerously. A
permission granted to fix a symptom should be the smallest one that fixes it,
and each of the three settings above should have been justified by a number
rather than set to its extreme.

**The diagnostic also failed at its own job.** When the run aborted it printed
the exception and exited, producing no diagnosis at all -- in exactly the case
it exists for. It now reports every tick collected before the abort, including
the leader's full speed history, and the abort path is itself tested by forcing
the watchdog to fire.

### A19. The comfort jerk limit made recovery impossible

The launch trace showed follower 2 **stopped**, 39 m behind an 8 m target, with
the vehicle ahead pulling away at 9 m/s -- and still braking. Reproducing that
exact state in the controller:

```
gap 39.3, target 8.0  ->  gap error +31.3 m
range rate +9.32 m/s  (leader pulling away)
ego speed 0.0
gap loop demands  +31.9 m/s^2
command issued     +0.05 m/s^2
```

The gap loop was correct. The **jerk limiter** was passing 0.05 m/s^2 per tick,
because `max_jerk = 1.0 m/s^3` at 20 Hz allows exactly that. From a standstill
it takes 1.5 s of pure ramping to reach the acceleration limit, and simulated
end to end the follower never converged: the gap grew past 200 m and the
eventual recovery overshot into a collision at **-19 m**.

**Comfort is a passenger-ride criterion, and it only means anything for a
vehicle holding station.** Recovery from a large error is a transient the KPI
window does not measure, and refusing to recover is worse than being briefly
uncomfortable. The limit is now **relaxed while out of formation** -- by a
configured multiplier, still bounded, so recovery cannot become a step change.
Simulated from the same state, the follower now converges to 13.64 m against a
13.62 m target with no collision.

**The first version of that fix was too broad.** Relaxing on gap error alone
also relaxed it during `CUTIN_RESPONSE` and the degraded-headway widening --
deliberate setpoint changes of tens of metres, which are exactly the manoeuvres
that ought to be smooth. It pushed the cut-in scenario's p99 jerk to 1.26 m/s^3.
Recovery now additionally requires a genuine **speed deficit** against the
vehicle ahead, so a commanded gap change is not mistaken for a divergence. Both
regimes are asserted by tests.

**Why the follower stopped in the first place** is worth recording, because it
is a property of the spacing policy rather than a bug: the target gap is
`standstill + h x v`, so as the follower slows the target shrinks toward 8 m and
the error stays negative. Braking is self-reinforcing at low speed. That is
correct constant-time-headway behaviour and is safe -- but it means the recovery
path must work, and it did not.

**Result:** 332/332 tests, 35/35 claims, and every phase scenario passing
(Phase 1 8/8, Phase 2 6/6, Phase 3 5/5, Phase 5 4/4, cut-in 5/5).

### A20. The leader was obeying the road limit, not the commanded speed

The leader's measured speed had a hard ceiling: **max 18.345 m/s across an
entire run**, never once reaching the commanded 22.2. A ceiling that is never
exceeded is not congestion.

18.345 m/s is **66.0 km/h**, and 66.0 = 60 x 1.10 exactly -- the road limit
times the global `-10%` margin set in A18. The Traffic Manager was applying the
percentage and **ignoring `set_desired_speed(80)` entirely**.

Two things follow. First, Town04 is not uniformly a 90 km/h highway; the
platoon was on a 60 km/h section, which the project had assumed away. Second,
depending on `set_desired_speed` alone is fragile: whether the percentage takes
precedence is a build-specific detail, and the code silently accepted whichever
won.

Fixed by setting **both**: the absolute desired speed *and* a percentage
computed from that vehicle's current road limit, so the target tracks across
sections with different limits rather than assuming one value. The percentage is
clamped so a 30 km/h section cannot authorise a reckless multiple.

### A21. The safety governor engaged, but far too late to matter

The same trace showed the governor doing its job on paper and failing in fact:
engagement on only 4.8% and 8.0% of ticks, **minimum gap 0.058 m**, and impact
decelerations of **+204 and -208 m/s^2** -- 20 g, which is a collision.

The governor logic is correct: fed a closing sequence directly, it fires
reliably. The **threshold** was wrong. At `ttc_threshold_s = 1.5` it engaged at
a 5 m gap, and a 10-tonne truck cannot stop in 5 m from any platooning speed:

| speed | stopping distance at 7 m/s² | time |
|---|---|---|
| 8 m/s | 4.6 m | 1.1 s |
| 16 m/s | 18.3 m | 2.3 s |
| 22 m/s | 34.6 m | 3.1 s |

**A TTC threshold shorter than the vehicle's stopping time cannot prevent a
collision** -- it applies the brake once the impact is already committed, which
is exactly what the 4.8% engagement figure was recording. Raised to **2.5 s**,
which exceeds the stopping time at platooning speeds; it now engages at a 10 m
gap rather than 5 m. This trades some nuisance braking for actually preventing
collisions, which is the right trade for a safety governor.

**A note on the review that accompanied this trace.** An external reviewer
attributed the zero-throttle launch ticks to a sign or term-balance error in the
control law. That is not correct: at t=3.4-8.6 the follower's gap is *below*
target while the leader decelerates, so braking is right and the controller was
behaving correctly. The reviewer's first point -- that the leader's speed is the
upstream cause -- was right, and is A20 above. Checking both mattered: acting on
the control-law claim would have meant changing a correct controller.

### A22. Open defects, found by the honest model and NOT yet fixed

These are real and are stated plainly rather than deferred quietly:

* **V2V degraded-mode recovery on a curve** (`phase3_v2v_loss`): peak gap error
  reaches **50 m** during a 30 s outage and the platoon does not re-converge
  within the window; `v2v used` sits at 64.7%. Curve geometry is *not* the cause
  -- the arc-versus-chord difference at a 39 m gap on a 500 m radius is 1 cm.
  The follower widens to the degraded headway and fails to close back up.
* **Cut-in detection on a curve** (`phase5_cutin`): the intruder is no longer
  detected within the latency budget. The cross-check residual compares a radar
  range against a V2V-derived gap, and on a bend those two quantities differ by
  more than they do on a straight -- plausibly eroding the detection margin, but
  this is a hypothesis and has not been verified.
* **Phase 2 and Phase 3 scenario criteria now fail** (3/6 and 3/5) where they
  previously passed. Those earlier passes were obtained on a straight line and
  should not be relied on.

**All four of the above are now resolved**, and not by anything targeted at
them directly: the root cause was the spawn-time lap-disambiguation corruption
fixed in §A23. Every one of these scenarios uses the default
`platoon.spawn_point_index: -1` auto-selection, so every one of them could
place the leader an arbitrary distance -- occasionally over 3 km, a full lap of
the offline fixture's closed test loop -- from where the followers were
actually walked back from. A platoon spawned that far from coherent is not a
curve-geometry or association problem; it is a broken starting condition, and
everything downstream of it (degraded-mode recovery, cut-in detection, the
Phase 2/3 scenario criteria) was measuring the consequences of that rather than
what each was designed to test. With §A23 and §A24 applied, the full suite
passes at 342/342 including `test_outage_triggers_degraded_mode_and_recovery`
and every Phase 2/3/5 scenario criterion, verified by direct re-run rather than
inferred from the count. The cut-in cross-check hypothesis above was never
confirmed and remains unconfirmed -- it simply was not the cause here.

**What this means for the reported results, as understood at this point in the
narrative.** Both halves of this were later superseded and are kept only as a
historical record (§2.16): the string-stability figure below was itself
withdrawn shortly after this (`docs/REPORT.md` §7.1, three further defects),
and the "no longer holds" table's counts were current only until §A23/§A24
resolved their root cause. The genuinely current numbers are 342/342 tests and
33/35 `verify_all.py` claims, given in the status line at the top of this
document.

*Still holds on the honest curved-road model, as of this point:*

* **The headline string-stability result: error gain 1.048 -> 0.980**, ACC
  unstable and CACC stable. This is the project's principal finding and it
  survives.
* **Phase 1 closed-loop control: 8/8 criteria**, mean gap error 0.027 m on the
  curve.
* The perception estimator itself: **gap RMS 0.03 m, 100% association**.

*No longer holds, and must not be cited:*

| claim | previously | on the honest model |
|---|---|---|
| full suite green | 328/328 | 327/329 |
| `phase2_steady_cruise` | 6/6 | **3/6** |
| association >99% | 100% | **95.1%** |
| `phase3_steady_cruise` | 5/5 | **3/5** |
| V2V outage | 6/6 | **3/6** |
| phase5 FSM baseline | 4/4 | **3/4** |
| phase5 cut-in | 5/5 | **2/5** |

Every one of those was validated against a straight line. They are recorded as
**failing**, not quietly relaxed.

**The likely common cause is calibration, not architecture.** In Phase 2 the
*estimate* is excellent (0.03 m RMS, 100% association) while the *control* error
is 3.8 m with 5.2 m/s^3 of jerk. A good estimate feeding poor control points
downstream of perception: the PID gains were fitted by `tune_gains.py` against a
straight-line vehicle model and have never been re-derived for a road with
curvature. Re-running the calibration is the first thing to try, and it is a
tuning exercise rather than a redesign.

### A23. A shared lap-disambiguation hint corrupted by an unrelated scan

Found while auditing the offline fixture rather than from a live trace: a fresh
`VehicleFactory` spawning a 4-vehicle platoon at the auto-selected spawn point
(index 2, arc length `s=100`) placed the leader **3241.6 m** away from where the
followers were walked back from — 100 m plus one full lap of the fixture's
closed test loop (`2*pi*500 = 3141.6 m`). Every downstream gap came out wrong by
the same offset, and the specific value depended on which spawn point the
auto-selector happened to examine last.

The cause: `Map._arc_hint` (added with the curved-road rewrite, §A12, to
disambiguate a position that is periodic in arc length once a caller has gone
around the loop) is a single field on the shared `Map` instance, updated by
*every* call to `get_waypoint()`. `VehicleFactory._find_usable_spawn_point`
scans all 40 spawn points once at start-up to find a usable stretch, leaving the
hint pointing at whichever candidate it examined last — and the very next call,
resolving the spawn point actually chosen, silently inherited that stale hint
and could fold onto the wrong lap. The design comment for `_arc_hint` states its
own precondition plainly: "there is one leader per run querying the map each
tick" — true for the in-run lateral-path tracking it was built for, false for
this one-off, many-candidate scan that runs before any of that tracking starts.

Fixed by gating the disambiguation itself rather than trying to keep every
caller's hint pristine: lap correction only activates once the hint **already
exceeds one full lap**. Below that, every position is unambiguous on its own —
`atan2` already unwraps a full `[0, 2*pi)` turn — so no hint is needed at all,
and the one legitimate multi-lap use (a leader that has genuinely driven around
more than once) is untouched, since by then its own hint has long since crossed
the threshold. Verified directly: resolving spawn point 2 immediately after a
scan that last touched spawn point 39 (`s=1950`) now returns `s=100.0`, not
`s=3241.6`.

This single defect was masking four other test failures, all in
`test_simulation_integration.py` — spawn geometry, pinned-spawn-point handling,
and the earlier §A10/§A11-era regression tests for exactly this class of bug —
because every one of them exercises the default `spawn_point_index: -1`
auto-selection path.

### A24. A clamp that discarded the lane behind a platoon's own origin

With A23 fixed, one case remained broken: a platoon spawned at index 0 (arc
length `s=0`) could not be placed at all — `_measure_stretch` reported **0.0 m**
of usable lane behind it, immediately, even though `Waypoint.previous()`'s own
contract promises up to 2000 m behind any point ("the lane is finite; beyond its
start no waypoint exists" — a boundary enforced 2000 m out, not at the origin).

The cause: `road_arc_length`'s straight-section branch computed
`candidate = max(0.0, x)`, clamping every negative `x` — i.e. every position
behind the road's nominal start — back onto the origin. The very first backward
step from `s=0` therefore asked for a waypoint at `x=-2.0`, got one whose
resolved arc length had been silently snapped to `s=0.0` (identical to where it
started), measured zero progress, and reported the stretch as unusable. Because
`road_pose(s)` already handles negative `s` correctly on the straight section
(it is a plain, unbounded line for `s <= ROAD_STRAIGHT_M`), the clamp was
pure liability with no case it protected.

Fixed by removing it: `candidate = x`, unclamped, on the straight branch.
Verified: `_find_usable_spawn_point` now rates spawn point 0 identically to its
neighbours instead of excluding it outright.

### A25. The withdrawn string-stability result: the third fix was never wired in

`docs/REPORT.md` §7.1 already recorded that a prior investigation had found and
fixed two defects behind the withdrawn Phase 4 headline result (a `NameError`
silently disabling the leader's own lane path, and the offline map projecting
positions by discarding their lateral coordinate) and had identified a third —
a non-finite gap error, produced whenever a follower's radar loses its
predecessor, poisoning the single-bin DFT `analyse_platoon` uses and turning
every amplitude and verdict to `NaN`.

That third fix was never actually applied. `analysis/string_stability.py`
already contained a `_finite()` helper with a docstring naming this exact
failure mode, but no call to it existed anywhere in the module or its callers —
dead code, written and documented but never exercised, which is the same shape
of defect this project has found in itself repeatedly (an unconsumed config
key, a comment mistaken for a TODO). It went unnoticed because `NaN` only
appears when a run actually hits a sustained dropout, and the two Phase 4 tests
this affects were correctly left **failing** rather than silently adjusted —
exactly the discipline that caught it: re-running the suite after A23/A24
surfaced the `NaN` directly.

Fixed with the one-line call `harmonic_amplitude()` was always missing. The
re-measurement this unblocks, and what it now shows, is recorded in
`docs/REPORT.md` §7.1: the qualitative finding holds (CACC reduces both the
propagation gain and the absolute spacing error relative to ACC), but the
strict "worst-pairwise-gain under 1.0" criterion still does not clear on this
fixture, for a newly-understood and separate reason — the ≥8-period measurement
window is longer than one lap of the offline road's closed test loop, so every
run crosses the lap join, and whichever follower is crossing it at the time
absorbs a real, curvature-driven transient the gains were never re-tuned for.
That is left as open work (§5.1), not disguised as a pass.

### Vehicle asset

The platoon now uses `vehicle.carlamotors.carlacola`, a box truck. The firetruck
was originally chosen only because it is the longest truck asset; an emergency
vehicle misrepresents a freight platoon, and its length gains nothing the
configured gap does not already control. It remains the last fallback.

### What this means for the reported results

**Every offline result in PHASE1-PHASE6 still reproduces**, and the ablation
*orderings* should hold. But they were obtained against a model that could not
express map geometry, sensor-population statistics, or actor-publication timing,
and three of those omissions were load-bearing. The reports' numbers should be
read as **characterising the controller against a known model**, not as
predictions of live CARLA behaviour, until re-measured on a live simulator with
the three calibrations of §5.1 redone.

One criterion changed rather than being re-hit: cut-in detection is now
**750 ms**, not 500 ms. The 500 ms figure was mine, not the brief's, and it was
met at exactly 0.50 s with the firetruck. The latency is set by the associator's
re-target margin and is 0.60 s with a normal truck. Stating that is better than
tuning a gate radius to preserve a round number.

## 5. Technical debt, limitations and assumptions

Consolidated from all seven phases. Measured limitations are separated from
assumptions, because the two require different responses.

### 5.1 The dominant limitation

**Nothing has been run against a real CARLA simulator.** Every number in every
report comes from an in-memory vehicle model — a kinematic bicycle with a
nonlinear, speed-dependent longitudinal response, deliberately mismatched from
the controller's own model so calibration and estimation are not tautological.

The *orderings* should transfer: CACC beats ACC, time headway beats constant
distance, perception costs accuracy. The *magnitudes* will not. Three
calibrations must be redone first, each documented in its own phase:

1. the actuator model (`scripts/calibrate_throttle.py`),
2. the longitudinal gains (`scripts/tune_gains.py`),
3. the radar's measured noise (`sensors.radar.range_noise_std`), which drives
   the clustering bias correction — a wrong value makes the bias *worse* than
   leaving it uncorrected (PHASE2 §3.2).

`scripts/run_phase0_smoke.py` exists to close the first gap: it validates
connection, determinism, spawning and teardown against a live server.

### 5.2 Measured limitations

* **Map geometry is a hard precondition, not a detail.** The platoon requires a
  straight, junction-free lane at least `(size-1) x (gap + vehicle length)`
  long. This is now handled automatically (§2.13): `spawn_point_index: -1`
  measures the map and selects a usable point. `scripts/diagnose_spawn.py
  --scan` shows the measurements if the automatic choice needs checking.
  Confirmed again live (`docs/REPORT.md` §5.8, 2026-08-09 session): pinning
  `--scan`'s recommended index for a full drive rather than leaving
  `spawn_point_index: -1` to also validate the *forward* lane produced a
  leader crash 15.6 s in. `--scan` validates placement only.
* **A low-throttle physics stall exists on at least one hardware/CARLA-build
  combination, uncharacterized.** `docs/REPORT.md` §5.8 (2026-08-09 session)
  reports a five-variable isolated A/B investigation (warm-up duration,
  substepping, a wake pulse, a `set_simulate_physics` reset, session
  freshness) against raw `carla`, none of which reliably predicted a stall
  that reproduced identically across two full server restarts. Three further
  attempts to run `scripts/calibrate_throttle.py` (each immediately after a
  fresh restart) all failed identically with zero coast-down samples — the
  leader never exceeded 2 m/s across a full 60 s of *full* throttle, not just
  the 0.35 used in Phase 0. The third attempt was the first action taken on a
  confirmed-fresh, already-correctly-mapped session, ruling out both session
  staleness and map-switch overhead as the explanation. This sharpens but does
  not resolve the "GPU/driver-level rendering fallback" hypothesis in §10
  (README): the failure is real, reproducible on that hardware, and not
  explained by anything this project's code controls. **No live calibration
  data has been obtained on this hardware.**
* **The offline fake models CARLA's interface, not any build's map data.**
  It always advances along its straight lane, so no offline test could have
  caught the stalled lane walk in §2.10. Spawn geometry, lane topology and
  map-specific behaviour can only be validated against a live simulator; run
  `scripts/diagnose_spawn.py` on the target build before trusting a scenario.
* **Verification has only ever been executed on Linux (and now, partially, on
  Windows).** The leaked log handle in §2.9 was invisible on POSIX and broke 35
  tests on Windows. Other platform-dependent assumptions may remain — path
  handling, file locking, line endings in the telemetry CSV. Running the suite
  on each target platform is the only way to find them; a CI matrix would do
  it automatically and is not configured.

* **Residual jerk amplification at the throttle/brake crossover** (~27%). The
  cause was isolated to the pedal transition rather than the inner loop —
  reducing `mapper.inner_kp` from 0.30 to 0.08 moved p99 the wrong way
  (1.27 → 1.36). Compensated by a scenario-scoped command margin; a smoother
  crossover would remove the need. (PHASE5 §5)
* **Bootstrap intervals under-cover at small n** — 87.8% measured against a
  nominal 95% on Gumbel peaks at n=8. Bootstrap intervals reported here are
  somewhat optimistic. BCa would address it and is not implemented.
  (PHASE6 §2.2)
* **n = 5 is marginal for small effects.** The governor's minimum-gap
  improvement (2.63 → 3.07 m) is not statistically resolved. That is a sample
  size limitation, not evidence of no effect.
* **String stability is measured at one operating point** — 80 km/h, 0.6 s
  headway, four followers. The `h > 2·τ·(1 − kff)` relation predicts a
  headway/`kff` trade-off surface that is not mapped.
* **`kff = 0.55` sits at 0.98 of the jerk KPI** at the binding frequency. That
  margin is thin, and is why `kff` is not pushed higher despite better gains at
  0.7.
* **The string-stability estimate needs ≥ 8 excitation periods.** At six, the
  same configuration reads 1.001 versus 0.973 — the difference between "stable"
  and "not". (PHASE6 §3.4)

### 5.3 Scope boundaries — deliberate, not oversights

* **Ego pose is simulator-derived.** GNSS and IMU are wired, logged and used
  for ego acceleration and yaw rate, but full ego-state estimation is a
  dead-reckoning problem whose drift would confound the *spacing* measurement
  the project exists to characterise. (PHASE2 §2.6)
* **LiDAR is configured but not implemented.** Cut-in is detected on radar
  alone. A second modality was scoped for occlusion handling, which is also not
  modelled.
* **Only the predecessor's V2V messages are fused.** The `leader_predecessor`
  topology delivers and counts leader broadcasts, but the leader's acceleration
  is not used as an additional feedforward — a known further improvement.
* **No V2V security.** A spoofed message would be trusted. The cross-check
  residual would catch a grossly inconsistent position, but ETSI TS 103 097 is
  out of scope.
* **The channel model is first-order** — Gaussian latency, two-state burst
  loss. No distance-dependent path loss, interference or congestion.
* **Ablations are one-factor-at-a-time.** Interactions — whether the FSM
  matters *more* when perception is degraded — are not measured.
* **No multiple-comparison correction** across 7 metrics × 5 studies. The large
  effects are far beyond any correction threshold; a marginal single result
  should not be read as confirmatory.
* **No general ambient traffic, and no traffic-density-based disengagement.**
  Every scenario runs with the platoon alone on the road, except the one
  deliberate, narrow exception of the scripted cut-in vehicle (§A-series
  above, `docs/REPORT.md` §5.7). A platoon operating in real traffic would need
  a way to sense local traffic density and a policy for refusing to engage, or
  disengaging, outside its validated conditions — an operational-design-domain
  boundary, the same shape as production ADAS systems declare. Not
  implemented: this project has no traffic to sense in the first place, and
  adding a threshold with nothing real behind it would be worse than not
  having one. `docs/REPORT.md` §1 records the reasoning.

### 5.4 Remaining technical debt

* **`FollowerAgent.tick` is a 202-line method** running the whole per-tick
  chain in one scope: comms, estimation, planning, longitudinal control,
  lateral control, actuator mapping, safety governing and telemetry. It should
  be composed of per-stage adapters. Several defects found in Phase 7 hid there
  because the stages cannot be tested independently. Principal structural debt.
* **Two of the six original hysteresis sites keep bespoke logic.** The
  `CommAwarePlanner` does so deliberately — it is a permanent Phase 6 control
  condition and must stay byte-identical to what Phase 3 measured — but the
  mapper's standstill latch has no such justification and could move to
  `utils/hysteresis.py`.
* **Some scenario configs duplicate values** that could be inherited. The
  `includes:` chain is four deep in places and the effective value of a key can
  require reading four files; `ConfigManager.sources` reports the resolution
  order, which mitigates but does not remove this.
* **No CI configuration is committed.** The suite is CI-ready — dependency-free,
  deterministic, 70 seconds — but no workflow file exists.
* **Test runtime is dominated by integration tests.** 313 tests take 71 s, of
  which the great majority is a handful of full-simulation tests. Fine now;
  worth watching.

### 5.5 Assumptions carried from the brief

Recorded because they were never independently confirmed:

* **The five architecture questions posed in Phase A were never answered.**
  Defaults were encoded as *config values* so each can be changed without code:
  spacing policy (time headway), primary sensor (radar), lateral scope (full
  Pure Pursuit), timeline, and the fuel-KPI reframing.
* **The fuel-efficiency KPI was reframed** as a control-smoothness and energy
  proxy, because CARLA models no aerodynamic drafting — the mechanism by which
  platooning actually saves fuel. This reframing was proposed in the
  architecture review and has not been explicitly confirmed.
* **Matched vehicle physics is enforced, not assumed.** The brief lists it as a
  precondition; `VehicleFactory` copies the leader's `VehiclePhysicsControl`
  onto every follower so it is guaranteed rather than hoped for.

---

## 6. Final repository state

| | measured |
|---|---|
| source modules | 64 files, 13 967 lines |
| tests | 18 files, ~5 530 lines, **328 tests** |
| scripts | 13 files, ~4 000 lines |
| configurations | 17 (1 base + 16 scenarios) |
| documentation | 9 reports, 5 figures |
| comment and docstring density | 16% of non-blank source lines |
| packages | `agents` `analysis` `comms` `config` `control` `core` `estimation` `scenarios` `sensors` `simulation` `telemetry` `utils` `vehicles` |

Independently verified from a clean extraction:

| check | result |
|---|---|
| test suite | 325/325 pass, 51.3 s |
| verification | 35/35 claims, 204 s |
| all 10 scenarios, Phases 1–5 | every exit criterion met |
| all 17 configurations | load and validate |
| unconsumed config keys | 0 |
| undocumented config keys | 0 |
| broken doc references | 0 |
| stale artefacts in the package | 0 |

---

## 7. Report structure

| document | content |
|---|---|
| `README.md` | orientation, quick start, architecture, results summary |
| `docs/REPORT.md` | the project report: design, methodology, results, deviations from the brief |
| `docs/REPRODUCE.md` | the single procedure: setup, seeds, expected results |
| `docs/development/PHASE0.md` … `PHASE6.md` | per-phase engineering records: decisions with rationale, defects with measurements, validation, limitations |
| `docs/development/PHASE7.md` | this audit, technical debt and assumptions |
| `docs/development/WHAT_TO_EXPECT.md` | what each scenario should look like in the CARLA window, and which observations indicate a genuine fault |
| `docs/development/README.md` | index and purpose of this directory |

Each phase report follows the same structure — scope, decisions and rationale,
defects found and fixed, results, known limitations, next-phase plan — so a
reader can compare phases directly, and each records what was *measured*
separately from what was *assumed*.

The defects are documented as prominently as the successes. That is deliberate:
across seven phases **75** were found and fixed, and three remain open (§A13), several of them
subtle enough to have survived multiple phases — a config key validated but
never read, a clustering bias of 9 cm invisible to RMS validation, sensor noise
seeded so that repetitions measured nothing. How they were found is a more
useful record than a list of things that worked.
