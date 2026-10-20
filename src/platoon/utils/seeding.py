"""Deterministic seed derivation.

One master seed in the config reproduces every stochastic component in the
system. Component seeds are *derived* from it by hashing the component name,
rather than being configured independently, which gives three properties:

* One number in the run metadata reproduces the entire run.
* Adding a new stochastic component later cannot perturb the seeds of the
  existing ones -- so results from earlier phases stay reproducible.
* Repetition *r* of an experiment is ``master_seed`` offset by *r*, giving
  independent-but-reproducible replicates for the Phase 6 statistics.

The derivation uses BLAKE2b rather than Python's ``hash()``, which is salted
per process and would silently break reproducibility across runs.
"""

from __future__ import annotations

import hashlib
from typing import Dict, Optional

import numpy as np

__all__ = ["SeedManager", "derive_seed"]

_MAX_SEED = 2**32 - 1


def derive_seed(master_seed: int, component: str) -> int:
    """Derive a stable 32-bit seed for a named component."""
    digest = hashlib.blake2b(
        f"{master_seed}:{component}".encode("utf-8"), digest_size=8
    ).digest()
    return int.from_bytes(digest, "big") % _MAX_SEED


class SeedManager:
    """Issues per-component RNGs derived from a single master seed."""

    def __init__(self, master_seed: int, repetition: int = 0) -> None:
        if master_seed < 0:
            raise ValueError(f"master_seed must be non-negative, got {master_seed}")
        if repetition < 0:
            raise ValueError(f"repetition must be non-negative, got {repetition}")
        self._master_seed = master_seed
        self._repetition = repetition
        #: Replicates are distinct seeds, not distinct code paths.
        self._effective_seed = derive_seed(master_seed, f"repetition:{repetition}")
        self._issued: Dict[str, int] = {}

    @property
    def master_seed(self) -> int:
        return self._master_seed

    @property
    def repetition(self) -> int:
        return self._repetition

    @property
    def effective_seed(self) -> int:
        """Master seed combined with the repetition index."""
        return self._effective_seed

    def seed_for(self, component: str) -> int:
        """Stable seed for ``component`` within this repetition."""
        if component not in self._issued:
            self._issued[component] = derive_seed(self._effective_seed, component)
        return self._issued[component]

    def rng(self, component: str) -> np.random.Generator:
        """A dedicated NumPy generator for ``component``.

        Each component gets its own stream, so enabling V2V dropout cannot
        shift the sensor-noise sequence and confound an ablation.
        """
        return np.random.default_rng(self.seed_for(component))

    def issued(self) -> Dict[str, int]:
        """All seeds issued so far, for archival in the run metadata."""
        return dict(self._issued)

    def traffic_manager_seed(self, override: Optional[int] = None) -> int:
        """Seed for CARLA's TrafficManager.

        CARLA determinism requires synchronous mode, a fixed timestep *and* a
        TrafficManager random seed; omitting the third makes ambient traffic
        diverge between otherwise identical runs.
        """
        return override if override is not None else self.seed_for("traffic_manager")

    def __repr__(self) -> str:  # pragma: no cover - diagnostic
        return (
            f"SeedManager(master_seed={self._master_seed}, "
            f"repetition={self._repetition}, effective={self._effective_seed})"
        )
