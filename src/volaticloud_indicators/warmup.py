"""Convergence: how much history a block needs before its value no longer
depends on where that history starts (volaticloud-indicators #11).

A recursive block (an EMA, Wilder's RSI and ATR, MACD, ADX, Supertrend) has a
value as soon as its first window fills, but that value still carries the
seed it started from: a live bot that loads 200 candles and a backtest that
loads two years compute different EMAs for a while. The difference decays
geometrically, so after enough candles it is below any tolerance. A block's
declared convergence (Entry.convergence; its lookback is only the first value)
is that many candles: from it on, a frame that starts
anywhere gives the value a frame with all of history gives, within TOLERANCE.

The tolerance is relative to the output's typical size (its median absolute
value over the frame) plus the value itself, so an output that crosses zero
(MACD, momentum) is judged against its usual magnitude, not against zero.
It never falls below NOISE_FLOOR times the price scale (the frame's median
close): float noise in a running sum is not a start-point difference.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .compute import resolve_params
from .registry import Block

TOLERANCE = 1e-6
NOISE_FLOOR = 1e-9


def _unconverged(sub: np.ndarray, full: np.ndarray, typical: float, floor: float) -> np.ndarray:
    nan_differs = np.isnan(sub) != np.isnan(full)
    with np.errstate(invalid="ignore"):
        far = np.abs(sub - full) > np.maximum(TOLERANCE * (np.abs(full) + typical), floor)
    return nan_differs | np.nan_to_num(far, nan=False).astype(bool)


def measure_convergence(block: Block, df: pd.DataFrame, params: dict, starts, diff: bool = False) -> int:
    """The candles after which every output of a frame starting at each of
    starts equals the full frame's, within TOLERANCE: the largest over starts.

    diff compares first differences instead of values, for a cumulative block
    (OBV, A/D) whose level is a running total from wherever the data starts and
    only whose changes can converge."""
    resolved = resolve_params(block.entry, params, df.columns)
    full = block.fn(df, resolved)
    floor = NOISE_FLOOR * float(np.nanmedian(np.abs(df["close"].to_numpy(dtype=float))))
    need = 0
    for s in starts:
        sub = block.fn(df.iloc[s:].reset_index(drop=True), resolved)
        bad = np.zeros(len(sub), dtype=bool)
        for col in full.columns:
            want = full[col].to_numpy(dtype=float)[s:]
            got = sub[col].to_numpy(dtype=float)
            if diff:
                want, got = np.diff(want, prepend=np.nan), np.diff(got, prepend=np.nan)
            typical = float(np.nanmedian(np.abs(want))) if np.isfinite(want).any() else 0.0
            bad |= _unconverged(got, want, typical, floor)
        late = np.flatnonzero(bad)
        if late.size:
            need = max(need, int(late[-1]) + 1)
    return need
