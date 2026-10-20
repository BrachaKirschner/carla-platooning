"""Simulated V2V communication.

CARLA models no communication, so the channel, its impairments and the message
schedule are all defined here. Every stochastic element is seeded from the
master seed, so a degradation sweep is reproducible.
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

_EXPORTS = {
    "ChannelStatistics": "channel",
    "V2VChannelModel": "channel",
    "V2VTransmitter": "transmitter",
    "build_topology": "transmitter",
}

__all__ = list(_EXPORTS)


def __getattr__(name: str) -> Any:
    try:
        module = _EXPORTS[name]
    except KeyError:
        raise AttributeError(
            f"module {__name__!r} has no attribute {name!r}"
        ) from None
    return getattr(importlib.import_module(f".{module}", __name__), name)


def __dir__() -> list[str]:
    return sorted(__all__)


if TYPE_CHECKING:  # pragma: no cover - static analysers only
    from platoon.comms.channel import ChannelStatistics, V2VChannelModel
    from platoon.comms.transmitter import V2VTransmitter, build_topology
