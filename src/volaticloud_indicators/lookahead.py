"""The look-ahead property check.

compute(df[:k]) must equal compute(df)[:k] for every prefix length k: values
within tolerance and NaN masks exactly. A block that fails it reads candles
after the one it reports on.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .compute import resolve_params
from .registry import Block


def find_lookahead(block: Block, df: pd.DataFrame, params: dict, rtol: float = 1e-9) -> list[str]:
    """Return one message per (prefix, output) where the block saw the future."""
    resolved = resolve_params(block.entry, params, df.columns)
    full = block.fn(df, resolved)
    violations = []
    for k in range(1, len(df) + 1):
        part = block.fn(df.iloc[:k], resolved)
        for col in full.columns:
            want = full[col].to_numpy(dtype=float)[:k]
            got = part[col].to_numpy(dtype=float)
            if not np.array_equal(np.isnan(want), np.isnan(got)):
                violations.append(f"prefix {k}: {col} NaN mask differs from the full series")
            elif not np.allclose(got, want, rtol=rtol, atol=0, equal_nan=True):
                violations.append(f"prefix {k}: {col} values differ from the full series")
    return violations
