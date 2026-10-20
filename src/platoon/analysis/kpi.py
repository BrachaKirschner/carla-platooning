"""Shared acceptance thresholds.

Defined once so the scripts cannot drift apart. A criterion duplicated across
five scripts is a criterion that will eventually mean five different things.
"""

from __future__ import annotations

#: Minimum bumper-to-bumper clearance for a run to count as collision-free,
#: metres.
#:
#: A merely positive gap is not a safety result: a live cut-in run passed the
#: "no collisions" criterion with a minimum gap of 0.39 m and a worst time to
#: collision of 0.04 s, which is a near-miss reported as a success. One metre is
#: the smallest clearance at which two 8 m trucks can be said to have not
#: touched, given the centimetre-level noise on the measurement itself.
MIN_SAFE_CLEARANCE_M = 1.0

#: Minimum time to collision during normal operation, seconds. Taken from the
#: project brief. Emergency braking is evaluated separately, because safety may
#: require violating a comfort-derived margin.
MIN_SAFE_TTC_S = 1.0

__all__ = ["MIN_SAFE_CLEARANCE_M", "MIN_SAFE_TTC_S"]
