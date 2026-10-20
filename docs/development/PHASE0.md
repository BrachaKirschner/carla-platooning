# Phase 0 — Foundation and Infrastructure

**Status: complete and validated.** The Phase 0 suite is 105 tests, all passing (part of a 162-test suite once Phase 1 landed); the full pipeline
runs end to end offline. No control logic is active — that is Phase 1.

> **Note on figures in this report.** Counts and measurements are as of the
> completion of this phase. Later phases add tests and can shift measured
> values; `README.md` and `scripts/verify_all.py` carry the current totals,
> and every claim here remains reproducible by the scripts it cites.

---

## 1. Scope

Phase 0 delivers the substrate every later phase depends on, built so that
nothing here needs replacing later:

| Deliverable | Module | Purpose |
|---|---|---|
| Domain types | `core/types.py` | Frozen, validated data passed between stages |
| Interfaces | `core/interfaces.py` | `Protocol` for every swappable stage |
| Configuration | `config/` | Typed schema, validation, merging, hashing |
| CARLA connection | `simulation/carla_client.py` | Retry, version check, map load |
| Synchronous world | `simulation/world_manager.py` | Fixed timestep, guaranteed restoration |
| Determinism | `simulation/clock.py` | Detects timestep divergence and frame skips |
| Vehicle management | `vehicles/`, `simulation/vehicle_factory.py` | Spawning, physics matching, cleanup |
| Lifecycle | `simulation/simulation_manager.py` | Composition root, ordered teardown |
| Telemetry | `telemetry/` | Run artefacts, diagnostics, time-series |
| Reproducibility | `utils/seeding.py` | Single master seed for the whole system |

---

## 2. Decisions and their rationale

### 2.1 Nothing imports `carla` directly

All CARLA access goes through `simulation/carla_api.py`. This is dependency
inversion applied to a third-party library, and it buys three things: the
codebase imports and tests on any machine; a fake can be injected so the entire
stack is validated in CI without a simulator; and a missing client produces one
actionable error instead of an `ImportError` deep in a call stack.

The cost is one indirection per call site. The benefit is that Phase 0's exit
criteria are checkable by anyone, on any hardware, in under a second.

### 2.2 Determinism is verified, not assumed

CARLA's documented recipe — synchronous mode, fixed timestep, seeded traffic
manager — is necessary but not sufficient. It fails silently when a second
client ticks the same server, when the RPC timeout is exceeded, or when the
substep budget is misconfigured. All three corrupt every time-derived KPI
(jerk, reaction time, TTC) by a factor that varies through the run.

`SimClock` therefore validates frame continuity and the server-reported
timestep on every tick and raises `DeterminismError` on violation. The config
schema separately rejects a substep budget smaller than the timestep, which is
the misconfiguration CARLA reports no error for.

Simulation time is computed as `tick × dt`, never accumulated from float
deltas, so it stays exact over a 100 000-tick run.

### 2.3 Configuration errors are experiment errors

A misspelt key in a sweep file silently leaves the default in force and
produces a run whose parameters do not match its label. This is the most
damaging class of experiment bug because the results look fine. The loader
therefore **rejects unknown keys** with a closest-match suggestion, and rejects
float-to-int truncation.

Beyond typing, the schema encodes physical constraints checked before the
server is even contacted:

- substep budget ≥ timestep (else CARLA silently loses determinism)
- V2V send rate ≤ tick rate (a tick-driven transmitter cannot emit between ticks)
- V2V latency ≥ one timestep (else it quantises to zero delay)
- spawn gap outside the safety envelope (else the monitor fires on tick 1 and
  the run measures recovery instead of cruise)
- degraded headway ≥ nominal headway (dropping the feedforward requires *more*
  headway, not less)
- at least one ranging sensor enabled (the V2V-loss fallback needs something to
  fall back to)

### 2.4 Teardown order is load-bearing

```
telemetry close → destroy actors (still synchronous) → tick → restore settings → finalise metadata
```

Restoring settings before destroying actors switches the server to
asynchronous mode with destruction commands still queued; the actors leak into
the next run as phantom traffic. The `SimulationManager` context manager runs
this sequence on normal exit, on exception and on `SIGINT`.

### 2.5 The telemetry schema is complete from day one

All 46 columns — including every Phase 5 and 6 signal — are declared now.
Unpopulated fields are empty. A schema that grew each phase would mean logs
from Phase 1 could not be loaded by the same analysis code as Phase 5, and
every plotting script would need version branches.

Format is **long**: one row per vehicle per tick. Comparing a signal across
platoon indices — which is exactly what string-stability analysis does — then
becomes a groupby rather than a column-name parse.

### 2.6 The gap is bumper-to-bumper, at the type level

CARLA reports actor centre transforms. With 8–12 m trucks, using centre
distance would inflate every reported gap by roughly a vehicle length — larger
than the entire 2 m gap-error budget. `bumper_to_bumper_gap()` projects onto
the follower's heading before subtracting both extents, so the result stays a
true longitudinal clearance on curves, and preserves negative values so an
overlap cannot be hidden from the safety metrics.

### 2.7 Spawn geometry is measured, not assumed

Bounding-box extents are only knowable once an actor exists, so the factory
spawns with a nominal extent, then **re-places** each follower using its true
half-length and verifies the achieved gap. Followers are positioned by walking
backwards along the lane graph in 2 m steps, preferring branches on the same
road and lane, so a junction cannot silently divert the platoon onto a slip
road — and a fixed offset cannot put it off the road on a curve.

Measured result: all followers spawn at 20.00 m against a 20.00 m target
(error +0.00 m).

---

## 3. Validation

### 3.1 Automated suite — 105 Phase 0 tests

| File | Tests | Covers |
|---|---|---|
| `test_types.py` | 19 | Type validation, TTC, headway, immutability, enum serialisation |
| `test_geometry.py` | 10 | Gap definition, heading projection, overlap, angle wrapping |
| `test_config.py` | 27 | Typing, unknown keys, physical constraints, overlays, hashing |
| `test_infrastructure.py` | 14 | Seed derivation, determinism guards, profiling |
| `test_telemetry.py` | 16 | Schema, streaming writes, crash recovery, run metadata |
| `test_simulation_integration.py` | 19 | Full lifecycle against the fake CARLA |

Notable behaviours verified rather than assumed:

- **Crash recovery** — a run killed without `close()` still yields every row up
  to the last flush.
- **Failure is recorded** — an exception mid-run still finalises metadata with
  `status: error`, so a partial run can never be mistaken for a good one.
- **Settings always restore** — verified including when the run body raises.
- **Fault injection** — an injected frame skip raises `DeterminismError`; an
  occupied spawn point produces an error message naming `reload_map`.
- **Reproducibility** — two runs with the same config and seed produce
  bit-identical leader trajectories.
- **Blueprint portability** — the fallback chain is exercised against a
  simulated CARLA build that lacks the preferred truck asset.

### 3.2 Offline pipeline run

```
status                   complete       determinism_violations   0
ticks                    201            telemetry_rows           534
initial gaps (m)         [20.0, 20.0]   wall_clock_seconds       0.161
artefacts                config.yaml, metadata.json, telemetry.csv, events.jsonl, run.log
```

### 3.3 Live acceptance test

`scripts/run_phase0_smoke.py` checks all Phase 0 criteria against a real
server, including running twice with the same seed and comparing trajectories
bit for bit. It must be run once on the target machine to confirm the CARLA
build behaves as the schema expects.

### 3.4 Corrections applied during Phase 1

Two Phase 0 defects were found when Phase 1 built on this layer. Both are fixed
in the shipped code; they are recorded here so this report describes what the
repository actually does.

* **CARLA's frame is left-handed: +y is the vehicle's *right*.** The
  `signed_lateral_offset` and `world_to_body` docstrings stated the opposite.
  Uncorrected this would have inverted the Pure Pursuit steering sign, which
  presents as an unstable controller rather than as a sign error.
* **`strict_frame_check` split from `strict_timestep_check`.** A benign
  frame-numbering quirk on a given CARLA build can now be relaxed without also
  abandoning timestep verification.

A third, latent since Phase 0, surfaced in Phase 1: eager `__init__.py`
re-exports created an import cycle (`carla_api` -> `simulation` ->
`vehicle_factory` -> `vehicles` -> `carla_api`). The module graph was already a
DAG; the cycle existed only in the package initialisers, and all ten were
converted to PEP 562 lazy re-exports.

---

## 4. Known limitations

- **Real CARLA is untested here.** The environment used to build Phase 0 has no
  simulator, so the CARLA-specific paths are validated against a faithful fake.
  The smoke script exists precisely to close that gap on your machine.
- **The fake's vehicle model is a first-order integrator.** It exists to make
  the control loop observable in tests, never to stand in for CARLA physics,
  and is never used for results.
- **Phase 0 produces no control behaviour.** The leader is driven by a constant
  throttle in the smoke test purely to generate motion; followers do not react.
  Gaps therefore open, which is the expected Phase 0 result.

---

## 5. Open questions carried into Phase 1

Five architecture questions were left unanswered. Phase 0 encodes the
recommended defaults as **configuration values**, so answers change a YAML file
rather than any code. Two of them do affect Phase 1's scope:

1. **Spacing policy** — default: constant time headway (`h = 0.6 s`).
   Constant-distance 30 m is available as `spacing.policy: constant_distance`.
2. **Primary sensor** — default: radar. LiDAR config exists and is disabled.
3. **Lateral scope** — full Pure Pursuit on a predecessor breadcrumb path
   (assumed) versus highway lane-keeping. *This changes what Phase 1 builds.*
4. **Timeline** — determines how far into Phase 6 the evaluation can go.
5. **Fuel KPI** — reframed as a control-smoothness/energy proxy, since CARLA
   models no aerodynamic drafting. Needs confirming for the report.

---

## 6. Phase 1 plan

**Goal:** a leader and one follower maintaining a stable gap on a straight
highway, using ground truth only.

| Component | Module |
|---|---|
| Spacing policy | `control/spacing.py` — constant time headway and constant distance |
| Longitudinal control | `control/longitudinal.py` — PID on gap error with anti-windup |
| Control mapping | `control/mapper.py` — calibrated throttle/brake inverse map |
| Path provider | `control/path.py` — predecessor breadcrumb buffer |
| Lateral control | `control/lateral.py` — Pure Pursuit with speed-scaled lookahead |
| Leader behaviour | `scenarios/leader.py` — scripted speed profiles |
| Run loop | `scripts/run_phase1.py` — sense → plan → act per tick |

**The one genuinely hard part** is the control mapper. CARLA's
throttle-to-acceleration relation is nonlinear and speed- and gear-dependent, so
a proportional mapping produces sluggish response at low speed and overshoot at
high speed. Phase 1 will calibrate an inverse map by sweeping throttle at fixed
speeds and fitting `a = f(throttle, v)`, then close an inner loop on the
acceleration error. This is the detail most commonly skipped, and it is why gap
control in student CARLA projects usually oscillates.

**Exit criteria:** steady-state gap error < 0.5 m at constant leader speed;
< 2 m peak during a leader speed change; no oscillation; acceleration within
±1.5 m/s²; and the full telemetry schema populated through the control columns.
