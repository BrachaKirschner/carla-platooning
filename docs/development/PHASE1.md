# Phase 1: Closed-Loop Control

## Purpose

Phase 1 added longitudinal gap control, actuator mapping, leader speed profiles,
Pure Pursuit steering, and the first closed-loop scenarios.

## Control choices

The PID controller outputs acceleration rather than throttle. This keeps the
spacing controller independent of the selected vehicle and leaves the nonlinear
pedal mapping in one module.

For time headway, the controller uses the analytic derivative

```text
de/dt = range_rate - headway * ego_acceleration
```

instead of differencing the gap. The implementation also includes anti-windup,
acceleration limits, jerk limiting, and a follower speed cap.

The lateral controller follows a breadcrumb path recorded from the predecessor.
Copying its steering command would not make a follower at a different position
trace the same path.

## Calibration and tuning

`calibrate_throttle.py` fits rolling resistance, aerodynamic drag, available
tractive acceleration, specific power, and brake authority. `tune_gains.py`
compares gain sets using the same scenario and seed.

The tuned offline controller uses `kp=0.6`, `ki=0.02`, and `kd=1.4`.
Under the leader-step test, peak gap errors were 1.784 m and 1.571 m for the two
followers.

## Lessons from testing

Important fixes included speed-governor anti-windup, excluding the launch
transient from KPIs, and keeping steering tests on a curved road. Later live
testing also found that a Euclidean gap and a velocity projection in the
follower heading are inaccurate on bends; the current implementation uses lane
arc distance where available.

The 30 m constant-distance policy remained in the project as the assignment
baseline. Its poor disturbance response motivated the time-headway default.
