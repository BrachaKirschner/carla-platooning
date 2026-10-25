"""Hysteresis and dwell latching."""

from __future__ import annotations

from typing import Optional

__all__ = ["Hysteresis", "DwellLatch"]


class Hysteresis:
    """A latching threshold comparator with distinct entry and exit levels."""

    __slots__ = ("_enter", "_exit", "_falling", "_active")

    def __init__(self, enter: float, exit_: float, initial: bool = False) -> None:
        if enter == exit_:
            raise ValueError(
                "enter and exit thresholds must differ; equal thresholds are "
                "the single-threshold case this class exists to replace"
            )
        self._enter = enter
        self._exit = exit_
        #: True when the guard trips on a *falling* value (exit above entry).
        self._falling = exit_ > enter
        self._active = initial

    def update(self, value: float) -> bool:
        """Feed an observation and return the latched state."""
        if self._falling:
            if not self._active and value < self._enter:
                self._active = True
            elif self._active and value > self._exit:
                self._active = False
        else:
            if not self._active and value > self._enter:
                self._active = True
            elif self._active and value < self._exit:
                self._active = False
        return self._active

    @property
    def active(self) -> bool:
        return self._active

    def reset(self, initial: bool = False) -> None:
        self._active = initial

    def __repr__(self) -> str:  # pragma: no cover - diagnostic
        direction = "falling" if self._falling else "rising"
        return (
            f"Hysteresis({direction}, enter={self._enter}, exit={self._exit}, "
            f"active={self._active})"
        )


class DwellLatch:
    """A condition that must persist to engage, and is held once engaged."""

    __slots__ = ("_engage_after", "_release_after", "_active",
                 "_true_since", "_false_since")

    def __init__(
        self,
        engage_after: float,
        release_after: Optional[float] = None,
        initial: bool = False,
    ) -> None:
        """
        Args:
            engage_after: Seconds the condition must hold before engaging.
            release_after: Seconds it must be absent before releasing.
                Defaults to ``engage_after``; set it larger to make release the
                conservative direction.
        """
        if engage_after < 0:
            raise ValueError("engage_after must be non-negative")
        release = engage_after if release_after is None else release_after
        if release < 0:
            raise ValueError("release_after must be non-negative")
        self._engage_after = engage_after
        self._release_after = release
        self._active = initial
        self._true_since: Optional[float] = None
        self._false_since: Optional[float] = None

    def update(self, condition: bool, now: float) -> bool:
        """Feed the raw condition and the current time; return the latched state."""
        if condition:
            self._false_since = None
            if self._true_since is None:
                self._true_since = now
            if not self._active and now - self._true_since >= self._engage_after:
                self._active = True
        else:
            self._true_since = None
            if self._false_since is None:
                self._false_since = now
            if self._active and now - self._false_since >= self._release_after:
                self._active = False
        return self._active

    @property
    def active(self) -> bool:
        return self._active

    def held_for(self, now: float) -> float:
        """How long the current raw condition has held, seconds."""
        since = self._true_since if self._true_since is not None else self._false_since
        return 0.0 if since is None else now - since

    def reset(self, initial: bool = False) -> None:
        self._active = initial
        self._true_since = None
        self._false_since = None

    def __repr__(self) -> str:  # pragma: no cover - diagnostic
        return (
            f"DwellLatch(engage={self._engage_after}s, "
            f"release={self._release_after}s, active={self._active})"
        )
