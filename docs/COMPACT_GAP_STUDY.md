# Compact-gap policy study

## Question

Can the normal 80 km/h bumper gap be reduced from 21.3 m to approximately
12-15 m without weakening the existing gap-control, safety, comfort, V2V-loss,
or string-stability criteria?

The current policy is `8.0 m + 0.60 s * speed`. The study retained 10 Hz V2V,
50 ms nominal latency, the TTC governor, the same truck model, and every
existing acceptance threshold.

## Policies screened

| Policy | Gap at 80 km/h | Finding |
|---|---:|---|
| 6 m + 0.40 s | 14.9 m | rejected: no tested feedforward gain from 0.58-0.70 met both string stability and comfort |
| 5 m + 0.35 s | 12.8 m | passed simple offline steady/emergency cases but was more aggressive than the already unstable 0.40 s policy |
| 5 m + 0.45 s | 15.0 m | rejected: sensitive to excitation; worst gain moved from 0.981 to 1.032, and one sweep reached 1.11 m/s³ jerk |
| 4 m + 0.50 s | 15.1 m | rejected: worst gain 1.035 and worst comfort jerk 1.11 m/s³ |
| 3 m + 0.55 s | 15.2 m | only candidate to pass the controlled offline band after limiting the jerk command to 0.75 |

For the 0.55 s candidate, the valid controlled frequency points from
0.0667-0.25 Hz had a worst adjacent-pair gain of 0.991 and worst comfort jerk
of 0.93 m/s³. The 0.15 Hz point used a 2.5 km/h input because the 3 km/h input
was not realized within the unchanged 90-110% leader-tracking validity range.

## Live CARLA results

CARLA 0.9.16 ran Town04 with the low-resource rendering settings. The candidate
used a true 15.2 m initial bumper gap and was compared with the retained 21.3 m
baseline from the same completion campaign.

| Scenario | Current 21.3 m policy | Compact 15.2 m candidate | Decision |
|---|---|---|---|
| steady cruise | worst mean absolute error 0.444 m; peak 0.929 m; p99 comfort jerk 0.919 m/s³ | 0.458 m; 0.970 m; 0.981 m/s³; minimum gap 15.03 m | candidate passes, with less comfort margin |
| total V2V outage | 6/6; minimum gap 21.30 m; peak comfort jerk 0.94 m/s³ | 6/6; minimum gap 15.14 m; peak comfort jerk 0.88 m/s³ | candidate passes and opens toward the retained 1.4 s degraded headway |
| emergency braking | 5/5; 9.30 m minimum gap; 1.35 s TTC; 250 ms reaction; 0.99 m/s³ comfort | 4/5; 7.89 m minimum gap; 1.93 s TTC; 250 ms reaction; **1.12 m/s³ comfort** | candidate fails comfort |
| physical cut-in | 5/5; 0.35 s detection; 2.43 s TTC; no collision | 1/5 after collision evaluation fix; **1.65 s detection; 0.75 s TTC; collision sensor hit; 4.58 m/s³ comfort** | candidate fails collision, TTC, detection, and comfort |
| five-truck frequency response | invalid on Town04 for the current policy | invalid: 0.829 input gain, 9% command saturation, 15-17% pedal saturation, over 3.3 m/s³ jerk | no live stability conclusion; controlled offline evidence used |

Saved candidate runs:

- `20261025-191753_phase3_steady_cruise_be4f229b`
- `20261025-192102_phase3_v2v_loss_a1859af5`
- `20261025-191919_phase5_emergency_brake_3ea5a4b6`
- `20261025-192731_phase5_cutin_88574fef`
- `20261025-192147_phase4_string_stability_3a343df7` (ACC, invalid)
- `20261025-192434_phase4_string_stability_30c579ea` (CACC, invalid)

## Decision

The default remains `8.0 m + 0.60 s * speed`, or 21.3 m at 80 km/h. The compact
candidate looked convincing and controlled the gap well in nominal operation,
but it did not preserve the complete safety and comfort envelope. In particular,
the physical cut-in produced an actual collision-sensor event and TTC below the
original 1 s requirement.

A future compact-gap design would need extra tactical behaviour, such as holding
or opening the target gap during braking and reserving insertion space when a
cut-in is detected. Adding that machinery only to obtain a shorter-looking gap
would exceed the scope of this university project and would require a new safety
campaign. The current default is therefore retained.
