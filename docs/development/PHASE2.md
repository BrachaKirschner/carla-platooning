# Phase 2: Perception and State Estimation

## Purpose

Phase 2 replaced direct simulator gap measurements with radar target association
and a Kalman filter.

## Association and filtering

Radar processing applies clutter rejection, a lane-relative gate, clustering,
and track continuity. These stages are ordered so that roadside objects are
removed before a predecessor track is selected.

Using the nearest point in a noisy cluster underestimates range. The
implementation estimates the expected minimum of the cluster's samples and
corrects that bias. Sensor noise and Kalman measurement noise are configured
separately and checked for consistency.

A constant-velocity Kalman filter estimates gap and range rate. IMU data
provides ego acceleration and yaw rate. The controller receives only the
estimated relative state; simulator truth is kept for scoring.

## Results

In the reported offline scenario, predecessor association was 100%, gap RMS
error was 0.0245 m, and bias was +0.0230 m. Mean absolute control error changed
from 0.011 m with ground truth to 0.015 m with radar.

## Limitations

The final controller uses radar even though the brief specifies LiDAR. LiDAR
association code exists, but it is not wired into the follower estimator. Ego
pose also remains simulator-derived.
