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

| Metric | Ground truth | Radar |
|---|---:|---:|
| mean absolute gap error | 0.222 m | 0.294 m |
| peak absolute gap error | 2.496 m | 2.648 m |
| peak comfort jerk | 0.561 m/s³ | 0.595 m/s³ |

### Feedforward

| Metric | ACC | CACC |
|---|---:|---:|
| mean absolute gap error | 0.294 m | 0.098 m |
| peak absolute gap error | 2.648 m | 0.627 m |
| peak comfort jerk | 0.595 m/s³ | 0.794 m/s³ |

CACC reduced peak gap error by about 4.2 times in this leader-step experiment,
with a measurable increase in jerk.

### Spacing policy

| Metric | Constant distance | Time headway |
|---|---:|---:|
| peak absolute gap error | 117.75 m | 0.627 m |
| minimum gap | 3.00 m | 17.56 m |
| safety interventions | 310.2 | 0 |

### Planner and safety

The fixed planner and FSM behaved almost identically during a benign leader
step because no tactical transition was required. The FSM is evaluated more
directly by the Phase 5 cut-in and emergency scenarios.

Under hard braking, the TTC governor increased mean minimum gap from 2.63 m to
3.07 m, but the confidence interval was wide at five repetitions.

## Limitations

The studies use one disturbance per comparison, five repetitions, and vary one
factor at a time. Interactions between degraded perception, communication, and
tactical behaviour were not measured.
