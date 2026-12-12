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
(MACD, momentum) is judged against its usual magnitude, not against zero. It
never falls below a noise floor: NOISE_FLOOR times the price scale (the
frame's median close) for an output on the price pane, NOISE_FLOOR times the
output's own typical size for one on its own pane. Float noise in a running
sum is not a start-point difference.

An output whose values are whole numbers (a signal, a trend direction) is
compared exactly: a direction that differs is a different decision, however
small the number.

A Market event's levels (role "level") hold the value of the latest event
that set them, so a frame that starts later knows a level only from an event
it saw. That is a property of the data, not of the block: live and backtest
may read a different level until the next event sets it. Convergence covers
the signal and the lines; each level is compared from the first event that
sets it once those have converged, and must agree from there.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .compute import resolve_params
from .registry import Block

TOLERANCE = 1e-6
NOISE_FLOOR = 1e-9


def _unconverged(sub: np.ndarray, full: np.ndarray, typical: float, floor: float, exact: bool) -> np.ndarray:
    nan_differs = np.isnan(sub) != np.isnan(full)
    with np.errstate(invalid="ignore"):
        if exact:
            far = sub != full
        else:
            far = np.abs(sub - full) > np.maximum(TOLERANCE * (np.abs(full) + typical), floor)
    return nan_differs | np.nan_to_num(far, nan=False).astype(bool)


def _whole(values: np.ndarray) -> bool:
    finite = values[np.isfinite(values)]
    return finite.size > 0 and bool(np.all(finite == np.round(finite)))


def _last_unconverged(full, sub, s: int, outputs, diff: bool, price_scale: float, known_from: int = 0) -> int:
    """One past the last candle of sub where an output differs from full (which
    starts s candles earlier); candles before known_from are not compared."""
    bad = np.zeros(len(sub), dtype=bool)
    for o in outputs:
        want = full[o.key].to_numpy(dtype=float)[s:]
        got = sub[o.key].to_numpy(dtype=float)
        if diff:
            want, got = np.diff(want, prepend=np.nan), np.diff(got, prepend=np.nan)
        typical = float(np.nanmedian(np.abs(want))) if np.isfinite(want).any() else 0.0
        floor = NOISE_FLOOR * (price_scale if o.pane == "price" else typical)
        bad |= _unconverged(got, want, typical, floor, exact=not diff and _whole(want))
    bad[:known_from] = False
    late = np.flatnonzero(bad)
    return int(late[-1]) + 1 if late.size else 0


def measure_convergence(block: Block, df: pd.DataFrame, params: dict, starts, diff: bool = False) -> int:
    """The candles after which every output of a frame starting at each of
    starts equals the full frame's (as the module says): the largest over
    starts.

    diff compares first differences instead of values, for a cumulative block
    (OBV, A/D) whose level is a running total from wherever the data starts and
    only whose changes can converge."""
    resolved = resolve_params(block.entry, params, df.columns)
    full = block.fn(df, resolved)
    price_scale = float(np.nanmedian(np.abs(df["close"].to_numpy(dtype=float))))
    levels = [o for o in block.entry.outputs if o.role == "level"]
    others = [o for o in block.entry.outputs if o.role != "level"]
    need = 0
    for s in starts:
        sub = block.fn(df.iloc[s:].reset_index(drop=True), resolved)
        settled = _last_unconverged(full, sub, s, others, diff, price_scale)
        for level in levels:
            # The first candle at or after the rest settles where an event sets
            # this level (a level may belong to one direction): the wait for
            # it is the data's; a level that still differs after it is the
            # block's.
            v = sub[level.key].to_numpy(dtype=float)
            before = np.r_[np.nan, v[:-1]]
            set_here = ~np.isnan(v) & ((v != before) | np.isnan(before))
            set_here[:settled] = False
            first = int(np.argmax(set_here)) if set_here.any() else len(sub)
            settled = max(settled, _last_unconverged(full, sub, s, [level], diff, price_scale, known_from=first))
        need = max(need, settled)
    return need
