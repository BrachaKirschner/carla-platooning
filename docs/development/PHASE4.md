# Phase 4: CACC and String Stability

## Purpose

Phase 4 added predecessor-acceleration feedforward and measured how spacing
disturbances propagate along the platoon.

String stability is evaluated with the worst adjacent-follower amplitude ratio:

```text
gain_i = amplitude(error_i) / amplitude(error_(i-1))
```

The platoon meets the criterion only if every tested gain is at most 1.0 across
the required frequency band. A sinusoidal input is used because it permits an
amplitude measurement at a known frequency.

## Controller

CACC adds `kff * predecessor_acceleration` to the PID output. The term is
available only when fresh V2V data contributed to the estimate. A low-pass
filter limits communicated acceleration noise, and the combined command still
passes through the controller's acceleration and jerk limits.

The final offline setting is `kff=0.58` with a 2.0 Hz feedforward filter.

## Measurement corrections

The first Phase 4 measurement reported gain 4.418 and jerk 6.84 m/s³. Review of
the experiment found three causes:

- the long analysis window crossed the seam of the offline looped road;
- the leader realized only part of the requested sinusoidal speed amplitude;
- the high-frequency response was too close to the sensor-noise level.

The final experiment uses a 10 km straight road, analytic sine-acceleration
feedforward in the leader controller, and an excitation amplitude limited by
acceleration and jerk headroom. Each point is rejected unless input gain is
0.90-1.10 and command and pedal saturation are below 1%. Failed points cannot
be omitted from the band result. Physical gap truth is used for scoring while
the controller continues to use its fused estimate.

## Results

| Controller | Worst pairwise gain | Worst comfort jerk |
|---|---:|---:|
| ACC, `kff=0` | 1.074 | below 1.0 m/s³ |
| CACC, `kff=0.58` | 0.993 | 0.71 m/s³ |

A three-seed robustness check found worst gain 0.996 and jerk 0.76 m/s³. An
exploratory 0.05 Hz point remains mildly unstable at about 1.03; it is outside
the tested 0.0667-0.25 Hz band.

These are offline measurements. The Town04 live run failed the route-disturbance
and actuator-saturation validity checks and is documented separately in the
main report.
