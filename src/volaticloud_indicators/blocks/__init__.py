"""Every building block. Importing this registers them, in palette order."""

from . import (
    community,  # noqa: F401
    divergence,  # noqa: F401
    momentum,  # noqa: F401
    patterns,  # noqa: F401
    qfl,  # noqa: F401
    sessions,  # noqa: F401
    smc,  # noqa: F401
    trend,  # noqa: F401  (first: the palette lists trend first)
    volatility,  # noqa: F401
    volume,  # noqa: F401
)
