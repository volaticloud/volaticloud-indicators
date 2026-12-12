"""volaticloud-indicators: look-ahead-tested building blocks for Freqtrade strategies.

import volaticloud_indicators as vci
out = vci.compute(dataframe, "RSI", {"period": 14})
dataframe["rsi"] = out["rsi"]
"""

from . import blocks as _blocks  # noqa: F401  (registers every block)
from . import registry  # internal: not covered by the 1.0 promise (README, Stability)
from ._version import __version__
from .catalog import catalog, counts, export_catalog
from .compute import compute
from .errors import BuildingBlockError, ParameterError, UnknownBlockError


def block_ids() -> list[str]:
    return [b.id for b in registry.all_blocks()]


__all__ = [
    "BuildingBlockError",
    "ParameterError",
    "UnknownBlockError",
    "__version__",
    "block_ids",
    "catalog",
    "compute",
    "counts",
    "export_catalog",
]
