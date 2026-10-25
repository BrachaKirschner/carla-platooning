# Visual Guide to the CARLA Scenarios

The steady-cruise scenarios in Phases 1, 2, 3, and 5 look similar: a leader and
two followers drive at about 80 km/h with gaps near 21 m. The difference is the
source of the follower state and the enabled control features.

| Phase | Main change |
|---|---|
| 0 | connection, spawning, timing, and cleanup only |
| 1 | control using simulator ground truth |
| 2 | selectable radar or LiDAR perception |
| 3 | radar and V2V fusion |
| 4 | ACC compared with CACC under sinusoidal excitation |
| 5 | tactical states for cut-ins, outages, and emergencies |

The first 15 seconds are a settling period and are excluded from the KPIs.
Brief gap or jerk transients during initialization are therefore expected.

## Scenarios

### Phase 0

`run_phase0_smoke.py` tests infrastructure. It does not run the platoon
controller. The leader receives a simple command and the followers may remain
stationary.

### Phase 1

`run_phase1.py` should show three trucks holding formation and staying in lane.
With `phase1_leader_step.yaml`, the leader slows from 80 to 60 km/h and each
follower closes to the smaller time-headway gap.

With `phase1_sine.yaml`, the leader oscillates. The disturbance grows toward
the rear with the ACC baseline.

### Phase 2

The motion should be close to Phase 1, but the controller uses measured range.
The default uses radar; `phase2_lidar_steady_cruise.yaml` selects the LiDAR path.
The useful console values are gap-estimate RMS error, range-rate RMS error, and
association rate. LiDAR range rate is derived from consecutive scans rather than
measured directly.

### Phase 3

Steady cruise again looks similar. With `phase3_v2v_loss.yaml --outage 40 55`,
the followers gradually open their gaps during the outage and close them after
communication returns.

### Phase 4

Five vehicles run the same sinusoidal input with and without feedforward. The
reported result comes from the frequency-response calculation, not visual
judgement. A valid run must also pass the input-gain and saturation checks.

### Phase 5

In the cut-in scenario, another vehicle enters the gap ahead of follower 1.
Follower 1 should identify it and open space. In the emergency scenario, the
leader brakes and the followers should react without overlap.

## Diagnostics

```bash
python scripts/diagnose_spawn.py --scan
python scripts/diagnose_run.py
python scripts/diagnose_full.py
```

A negative physical gap indicates overlap. Very large acceleration or jerk can
be a collision impulse, so inspect the earliest negative gap or collision event
instead of treating the largest later value as the cause. A persistent
association failure points to perception; full-throttle operation with growing
gap points to actuator calibration or insufficient vehicle authority.
