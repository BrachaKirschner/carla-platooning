# Phase 5: Tactical Behaviour and Safety

## Purpose

Phase 5 added a finite-state behaviour planner and evaluated normal following,
cut-in response, and emergency braking.

## Behaviour

The planner includes states for joining, normal following, gap opening and
closing, degraded communication, cut-in response, emergency braking, abort, and
standstill. Entry and exit thresholds differ where a control action changes the
quantity being tested. Minimum dwell times prevent tick-to-tick state changes.

Cut-in detection allows a nearer in-lane target to replace the existing
predecessor track. The follower then opens its gap. Emergency braking has higher
priority than normal gap control.

The TTC safety governor is downstream of the ordinary controller and may replace
its pedal command. It uses a constant-deceleration collision estimate, holds an
intervention for a minimum time, and releases braking gradually.

## Results

The offline baseline passed 4/4 criteria. The cut-in and emergency scenarios
each passed 5/5. Cut-in detection occurred 0.50 s after lane entry, and the
emergency-braking reaction met the 300 ms target.

Final live CARLA 0.9.16 runs also passed:

| Scenario | Selected live result |
|---|---|
| normal following | minimum gap 20.72 m; jerk p99 0.98 m/s³ |
| cut-in | detection 0.35 s; minimum gap 4.50 m |
| emergency braking | reaction 250 ms; minimum gap 9.30 m |

## Important fixes

Testing exposed mapper integral windup during safety overrides, a standstill
threshold without hysteresis, abrupt governor release, and feedforward being
added after the jerk limiter. The current pipeline prevents the mapper from
learning from commands replaced by the safety layer and applies command limits
after feedforward composition.
