# Phase 7: Final Review and Live Testing

## Purpose

The final phase checked configuration use, documentation, Windows behaviour,
live CARLA map geometry, and the difference between offline and simulator
results.

## Main corrections

Live testing found several assumptions that the straight offline road could not
exercise:

- some CARLA lane-graph calls returned a waypoint without moving;
- a valid spawn area did not always provide enough road ahead for the scenario;
- Euclidean chord distance was inaccurate on bends;
- predecessor velocity was projected in the wrong heading for curved roads;
- the follower breadcrumb search could lose the correct segment after its
  buffer wrapped;
- a cut-in actor transform could be stale in its spawn frame;
- a Windows log handle remained open during cleanup.

Automatic spawn selection now measures space behind the leader and route length
ahead. Gap diagnostics compare against lane arc distance when map data is
available. The cut-in scenario selects a real adjacent driving lane and uses
the lane waypoint's yaw.

## Final live acceptance

CARLA 0.9.16 / Town04 runs on 21-22 October 2026 passed infrastructure, Phase 1
steady cruise, Phase 3 radar/V2V, normal Phase 5 behaviour, cut-in, and emergency
braking. The exact artifacts and measurements are listed in the main report.

The live Phase 4 frequency-response run did not satisfy its experiment
conditions. ACC and CACC gains were 1.241 and 1.480, but pedal saturation was
15.9% and 18.2%, and the Town04 route introduced a large interchange
disturbance. A reduced-amplitude probe still failed saturation and input-gain
checks. These values are kept as invalid live trials, not used as the reported
string-stability result.

A live actuator calibration was rejected because held-out error became slightly
worse. The saved coefficients therefore remain an offline fit.

## Current limitations

- The valid Phase 4 result is offline.
- A reportable live sweep needs a long straight map and less than 1% saturation.
- The controller is not stable at the exploratory 0.05 Hz point.
- LiDAR is connected through a selectable Phase 2 scenario. Its live range
  estimate passed, while its comfort-jerk result missed the target; see the
  final report for the radar/LiDAR comparison.
- Ego pose and lateral breadcrumbs use simulator state.
- General traffic, V2V security, radio interference, and adverse weather are
  outside the evaluated scope.
- Some CARLA sessions on one machine showed a low-throttle physics stall. The
  Phase 0 watchdog detects this condition, but its simulator-level cause was not
  identified.

The final submission documents are [../REPORT.md](../REPORT.md) and
[../REPRODUCE.md](../REPRODUCE.md). These notes retain only the development
details needed to explain the final design.
