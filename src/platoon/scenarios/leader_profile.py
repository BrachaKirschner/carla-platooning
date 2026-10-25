"""Scripted leader speed profiles."""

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
        """Directly commanded acceleration, or ``None`` to use the speed loop."""
        t = sim_time - self._start
        if self._cfg.profile == "sine":
            if t < self._cfg.event_time_s:
                return None
            phase = 2.0 * math.pi * (
                t - self._cfg.event_time_s
            ) / self._cfg.sine_period_s
            omega = 2.0 * math.pi / self._cfg.sine_period_s
            return self._amplitude * omega * math.cos(phase)
        if self._cfg.profile == "brake":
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
