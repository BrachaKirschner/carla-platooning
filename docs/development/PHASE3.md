# Phase 3: V2V Communication and Fusion

## Purpose

Phase 3 added V2V messages, latency and loss models, radar/V2V fusion, and
degraded operation.

## Design

The gap remains radar-derived. V2V supplies predecessor speed, acceleration,
and message age. A message is extrapolated from its source timestamp to the
current tick, but never beyond the staleness threshold.

The channel models transmission rate, Gaussian latency and jitter, independent
loss, burst loss, and scripted outages. All vehicles transmit before any
follower update, so a same-tick message cannot bypass latency.

When communication is lost, the planner increases the target headway. The
transition is limited in metres per second of gap change because a headway rate
would produce different physical motion at different speeds.

## Results

Information age was 50-150 ms with a mean near 99 ms. In the total outage test,
the platoon changed from 0.6 s to 1.4 s headway and recovered without a
collision. Under 30% burst loss, V2V was available on 90.9% and 93.4% of
follower ticks.

The experiments also showed that V2V has little effect on the radar-derived gap
when feedforward is disabled. Its main value in this project is predecessor
acceleration for CACC.
