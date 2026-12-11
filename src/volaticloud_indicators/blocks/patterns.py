"""Candle Patterns: TA-Lib's candlestick recognition, one signal each.

TA-Lib reads +100 (or +80 for a weaker form) on the candle that completes a
bullish pattern and -100 (-80) on a bearish one, from that candle and the ones
before it only. A Pattern's signal is its sign: +1 bullish, -1 bearish, 0 none;
a pattern with no direction (Doji) reads +1 where it is detected.
"""

import numpy as np
import pandas as pd
import talib

from ..registry import SIGNAL, Entry, Lookback, Output, block
from ._order import ORDER


def _pattern(block_id: str, function: str, directions: tuple, lookback: int, source: str):
    """Register the Pattern block_id, computed by TA-Lib's function.

    lookback is the candles TA-Lib reads before the function's first
    detection (its averages of body and shadow sizes), TA-Lib's own
    lookback, which tests/test_patterns.py holds it to."""
    entry = Entry(
        id=block_id,
        order=ORDER[block_id],
        kind="pattern",
        category="patterns",
        params=(),
        outputs=(Output(SIGNAL, "", range=(-1, 1)),),
        directions=directions,
        lookback=Lookback(candles=lookback),
        source=source,
    )
    detect = getattr(talib, function)

    def compute(df: pd.DataFrame, p: dict) -> pd.DataFrame:
        ohlc = [df[c].to_numpy(dtype=float) for c in ("open", "high", "low", "close")]
        return pd.DataFrame({SIGNAL: np.sign(detect(*ohlc)).astype(float)}, index=df.index)

    block(entry)(compute)


_pattern("CDL_ENGULFING", "CDLENGULFING", ("bullish", "bearish"), 2, "TA-Lib CDLENGULFING (Nison)")
_pattern("CDL_HAMMER", "CDLHAMMER", ("bullish",), 11, "TA-Lib CDLHAMMER (Nison)")
_pattern("CDL_SHOOTING_STAR", "CDLSHOOTINGSTAR", ("bearish",), 11, "TA-Lib CDLSHOOTINGSTAR (Nison)")
_pattern("CDL_MORNING_STAR", "CDLMORNINGSTAR", ("bullish",), 12, "TA-Lib CDLMORNINGSTAR, penetration 0.3 (Nison)")
_pattern("CDL_EVENING_STAR", "CDLEVENINGSTAR", ("bearish",), 12, "TA-Lib CDLEVENINGSTAR, penetration 0.3 (Nison)")
_pattern("CDL_DOJI", "CDLDOJI", (), 10, "TA-Lib CDLDOJI (Nison)")
