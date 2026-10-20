"""Scripted leader speed profiles.

The leader is deliberately **not** driven by CARLA's TrafficManager. Repeated
experiments need a leader whose velocity trajectory is bit-identical across
repetitions and across experimental conditions; the TrafficManager offers no
such guarantee, and any variation in the leader's motion would appear in the
results as if it were a property of the follower's controller.

Each profile is an explicit function of simulation time, so the leader's
trajectory is reproducible by construction and describable in one line in the
report.

``sine`` is the one that matters most. String stability is measured by exciting
the leader sinusoidally and comparing the amplitude of the resulting spacing
error at successive platoon positions; a gain below 1 means disturbances decay
down the string. That experiment is the centrepiece of Phase 6, and this is the
input that drives it.
"""

from __future__ import annotations

import math
from typing import Optional

from platoon.config.schema import LeaderConfig

__all__ = ["LeaderProfile"]


class LeaderProfile:
    """Maps simulation time to the leader's target speed in m/s."""

    def __init__(self, config: LeaderConfig, start_time: float = 0.0) -> None:
        """
        Args:
            config: Profile selection and parameters.
            start_time: Simulation time treated as t=0 for the profile, so
                ``event_time_s`` is measured from the end of warm-up rather
                than from the start of the simulation.
        """
        self._cfg = config
        self._start = start_time
        self._cruise = config.cruise_speed_kmh / 3.6
        self._step = config.step_speed_kmh / 3.6
        self._amplitude = config.sine_amplitude_kmh / 3.6

    def target_speed(self, sim_time: float) -> float:
        """Target speed at ``sim_time``, m/s."""
        t = sim_time - self._start
        profile = self._cfg.profile

        if profile == "constant":
            return self._cruise

        if profile == "step":
            return self._cruise if t < self._cfg.event_time_s else self._step

        if profile == "sine":
            if t < self._cfg.event_time_s:
                return self._cruise
            phase = 2.0 * math.pi * (t - self._cfg.event_time_s) / self._cfg.sine_period_s
            return max(0.0, self._cruise + self._amplitude * math.sin(phase))

        if profile == "brake":
            if t < self._cfg.event_time_s:
                return self._cruise
            elapsed = t - self._cfg.event_time_s
            if elapsed < self._cfg.brake_duration_s:
                # A linearly falling speed target realises the requested
                # constant deceleration through the leader's speed loop.
                return max(0.0, self._cruise - self._cfg.brake_decel * elapsed)
            return max(
                0.0, self._cruise - self._cfg.brake_decel * self._cfg.brake_duration_s
            )

        if profile == "ramp":
            return max(0.0, min(self._cruise, self._cfg.ramp_accel * t))

        raise ValueError(f"unknown leader profile {profile!r}")

    def target_accel(self, sim_time: float) -> Optional[float]:
        """Directly commanded acceleration, or ``None`` to use the speed loop.

        Only the ``brake`` profile commands acceleration directly. A
        proportional speed controller tracking a ramp of rate ``r`` carries a
        steady-state error of ``r / kp`` -- at 4 m/s^2 and kp=0.6 that is
        6.7 m/s, so the leader delivered almost no deceleration for the first
        second and never reached the commanded rate. An emergency-braking
        scenario whose leader does not actually brake at the configured rate is
        measuring the leader's tracking lag, not the platoon's response.

        The other profiles are speed *setpoints* by nature and are correctly
        realised through the speed loop.
        """
        if self._cfg.profile != "brake":
            return None
        t = sim_time - self._start
        if t < self._cfg.event_time_s:
            return None
        if t < self._cfg.event_time_s + self._cfg.brake_duration_s:
            return -self._cfg.brake_decel
        return None

    def is_braking(self, sim_time: float) -> bool:
        """Whether a braking event is in progress, for event annotation."""
        if self._cfg.profile != "brake":
            return False
        t = sim_time - self._start
        return (
            self._cfg.event_time_s
            <= t
            < self._cfg.event_time_s + self._cfg.brake_duration_s
        )

    def event_time(self) -> Optional[float]:
        """Absolute simulation time of the manoeuvre, if the profile has one."""
        if self._cfg.profile in ("step", "sine", "brake"):
            return self._start + self._cfg.event_time_s
        return None

    @property
    def cruise_speed(self) -> float:
        return self._cruise

    @property
    def name(self) -> str:
        return self._cfg.profile

    def __repr__(self) -> str:  # pragma: no cover - diagnostic
        return f"LeaderProfile({self._cfg.profile}, cruise={self._cruise:.1f} m/s)"
