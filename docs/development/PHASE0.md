# Phase 0: Simulation Infrastructure

## Purpose

Phase 0 established the CARLA connection, synchronous stepping, configuration,
vehicle spawning, telemetry, and cleanup. It contains no follower control.

## Main decisions

- The CARLA import is isolated in `simulation/carla_api.py`, which permits the
  same code to run against the test substitute.
- The world uses fixed-step synchronous mode. Frame continuity and timestep are
  checked on every tick.
- Configuration is loaded into typed dataclasses. Unknown keys and inconsistent
  values fail before a run starts.
- Actors are destroyed before world settings are restored.
- Physical gaps are bumper-to-bumper and account for vehicle bounding boxes.
- Spawn locations are found by following the lane graph rather than subtracting
  a fixed world coordinate.

## Validation

The smoke test checks connection, map loading, deterministic frames, spawn
geometry, run artifacts, actor cleanup, and world-setting restoration. Live
testing later showed that map topology differs enough between CARLA builds that
spawn geometry must be measured on the target server. Automatic spawn selection
and `diagnose_spawn.py --scan` were added for that reason.

A low-throttle watchdog was also added after one CARLA 0.9.16 setup occasionally
failed to accelerate a vehicle. The run aborts rather than producing invalid
telemetry.

## Limitations carried forward

The offline CARLA substitute checks interfaces and lifecycle behaviour, but it
cannot reproduce a real map, rendering load, or full vehicle physics. Live
Phase 0 remains a required check before other scenarios.
