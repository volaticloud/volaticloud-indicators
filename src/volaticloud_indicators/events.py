"""The Market event contract check.

A Market event's signal reads +1 (bullish) or -1 (bearish) on the candle that
confirms an event, in a direction the block declares, and 0 on every other
candle: never NaN, so a condition never fires on a missing signal. The signal
is stamped on the confirmation candle, confirmation_delay candles after the
event; stamping it on the event candle would read the candles that confirm it,
which find_lookahead reports.

Each level (every output other than the signal) holds the value the latest
event that set it gave, from that event's confirmation candle until a later
event replaces it: NaN before the first, never cleared in between. A level
therefore changes only on a candle where the signal fires. A level may belong
to one direction (a swing low's price is set by bullish events only).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .compute import resolve_params
from .registry import SIGNAL, Block

_SIGN = {"bullish": 1.0, "bearish": -1.0}


def find_event_violations(block: Block, df: pd.DataFrame, params: dict) -> list[str]:
    """Return one message per way the block's output breaks the contract."""
    entry = block.entry
    out = block.fn(df, resolve_params(entry, params, df.columns))
    signal = out[SIGNAL].to_numpy(dtype=float)
    violations = []
    if np.isnan(signal).any():
        violations.append(f"{SIGNAL} is NaN on {int(np.isnan(signal).sum())} candles; it reads 0 where nothing fired")
    allowed = {0.0} | ({_SIGN[d] for d in entry.directions} if entry.directions else {1.0})
    stray = sorted(set(signal[~np.isnan(signal)].tolist()) - allowed)
    if stray:
        violations.append(f"{SIGNAL} reads {stray}, outside its directions {list(entry.directions)}")
    fired = np.nan_to_num(signal) != 0
    for level in entry.levels():
        values = out[level.key].to_numpy(dtype=float)
        before = np.r_[np.nan, values[:-1]]
        same = (values == before) | (np.isnan(values) & np.isnan(before))
        moved = np.flatnonzero(~same & ~fired)
        if moved.size:
            violations.append(f"{level.key} changes on candles {moved[:5].tolist()} where no event fired")
    return violations
