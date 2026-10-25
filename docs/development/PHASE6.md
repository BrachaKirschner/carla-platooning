# Phase 6: Evaluation and Ablations

## Purpose

Phase 6 added paired experiments, confidence intervals, effect sizes, and
one-factor ablations.

Each repetition uses the same derived seed across conditions. Mean differences
use Student's t intervals. Peak metrics use a percentile bootstrap. Coverage
tests measured 94.6% for the t interval at `n=5` and 87.8% for the peak
bootstrap, so conclusions from small peak differences remain cautious.

## Main results

Five repetitions were used per condition.

### Perception

This study uses a dedicated steady-cruise base. On the disturbed base,
estimator noise made the safety governor activate at different times, which
confounded perception with emergency control.

| Metric | Ground truth | Radar | Radar + V2V |
|---|---:|---:|---:|
| gap-estimate RMS | 0.0000 m | 0.0086 m | 0.0086 m |
| mean absolute gap error | 0.0072 m | 0.0495 m | 0.0495 m |
| peak absolute gap error | 0.0133 m | 0.0867 m | 0.0867 m |
| peak comfort jerk | 0.0004 m/s³ | 0.1373 m/s³ | 0.1373 m/s³ |

V2V did not change the constant-speed result with feedforward disabled. Gap
remains radar-derived and predecessor acceleration is nearly zero in this
condition; the separate feedforward study applies a disturbance.

### Feedforward

| Metric | ACC | CACC |
|---|---:|---:|
| mean absolute gap error | 16.12 m | 0.746 m |
| peak absolute gap error | 65.90 m | 13.04 m |
| minimum gap | -5.73 m | 13.36 m |
| safety interventions | 140.8 | 3.8 |
| peak comfort jerk | 0.863 m/s³ | 0.748 m/s³ |

CACC reduced peak gap error by about five times in this leader-step experiment.
The paired comfort-jerk difference was not statistically detectable.

### Spacing policy

| Metric | Constant distance | Time headway |
|---|---:|---:|
| mean absolute gap error | 30.30 m | 0.746 m |
| peak absolute gap error | 84.92 m | 13.04 m |
| minimum gap | -2.71 m | 13.36 m |
| safety interventions | 274.4 | 3.8 |

### Planner and safety

The fixed planner and FSM behaved almost identically during a benign leader
step because no tactical transition was required. The FSM is evaluated more
directly by the Phase 5 cut-in and emergency scenarios.

Under hard braking, the TTC governor increased mean minimum gap from -0.75 m to
2.98 m. That safety margin came with a larger mean gap error (10.43 m to
13.93 m), and the no-governor minimum-gap interval was wide at five
repetitions.

## Limitations

The studies use one disturbance per comparison, five repetitions, and vary one
factor at a time. Interactions between degraded perception, communication, and
tactical behaviour were not measured.
