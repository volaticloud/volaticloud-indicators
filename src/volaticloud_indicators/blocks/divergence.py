"""Divergence: price and an oscillator disagree at two consecutive swings
(VolatiCloud #5115).

Definitions as Murphy (Technical Analysis of the Financial Markets, 1999,
ch. 10) and Brown (Technical Analysis for the Trading Professional, 1999)
state them, on swing points (blocks/_structure.py):

- regular bullish: a lower swing low in price, a higher oscillator there;
- hidden bullish: a higher swing low in price, a lower oscillator there;
- regular bearish: a higher swing high, a lower oscillator;
- hidden bearish: a lower swing high, a higher oscillator.

Each swing is compared with the one of its kind before it, when the two are at
most max_gap candles apart and the oscillator has a value at both. The event is
the later swing; it is known, and the signal fires, on its confirmation candle,
right candles later (+1 bullish, -1 bearish). On a candle that confirms both
a bullish and a bearish divergence the signal reads 0 and no level moves.
Levels: low, the price of the latest bullish divergence's swing low; high,
the latest bearish one's swing high, each held until the next of its
direction.
"""

import numpy as np
import pandas as pd
import talib

from ..registry import SIGNAL, ConfirmationDelay, Entry, Lookback, Output, Param, block
from ._order import ORDER
from ._params import period
from ._structure import confirmed_swings
from .momentum import chande_momentum

# CMO is TA-Lib's CMO, which smooths as RSI does (2 * RSI - 100), not the CMO
# block; its values are published, so it stays (#29). CMO_CHANDE (1.4.0) is
# the CMO block, Chande's original unsmoothed oscillator.
OSCILLATORS = ("RSI", "MFI", "CCI", "MOM", "ROC", "WILLR", "CMO", "CMO_CHANDE")


def oscillator(df: pd.DataFrame, name: str, n: int) -> np.ndarray:
    h, low, c, v = (df[k].to_numpy(dtype=float) for k in ("high", "low", "close", "volume"))
    if name == "MFI":
        return talib.MFI(h, low, c, v, timeperiod=n)
    if name == "CMO_CHANDE":
        return chande_momentum(df, {"period": n})["cmo"].to_numpy(dtype=float)
    if name in ("CCI", "WILLR"):
        return getattr(talib, name)(h, low, c, timeperiod=n)
    return getattr(talib, name)(c, timeperiod=n)


# Oscillator values this close are equal: TA-Lib's running sums differ in the
# last bits with where the data starts, and a tie (CCI over 2 candles reads
# +-66.67 on every candle) must not flip with them.
_TIE = 1e-9


def _compare_with_tie(a: float, b: float) -> tuple[bool, bool]:
    """Whether a is lower than b, and whether it is higher, ties being neither."""
    if abs(a - b) <= _TIE * max(abs(a), abs(b), 1.0):
        return False, False
    return a < b, a > b


@block(
    Entry(
        id="DIVERGENCE",
        order=ORDER["DIVERGENCE"],
        kind="market_event",
        category="market_events",
        params=(
            Param("oscillator", "select", "RSI", options=OSCILLATORS, optimisable=True),
            period("osc_period", 14, 2, 100),
            Param("form", "select", "regular", options=("regular", "hidden"), optimisable=True),
            period("left", 5, 1, 50),
            period("right", 5, 1, 50),
            period("max_gap", 60, 5, 500),
        ),
        outputs=(
            Output(SIGNAL, "", range=(-1, 1)),
            Output("low", "low", pane="price"),
            Output("high", "high", pane="price"),
        ),
        directions=("bullish", "bearish"),
        confirmation_delay=ConfirmationDelay(param="right"),
        # The oscillator's first value, then a swing's candles each side.
        lookback=Lookback(stages=(("osc_period",), ("left",), ("right",))),
        # Measured (tests/test_convergence.py, every oscillator, joint
        # corners, ten frames): the comparisons settle before a Wilder-smoothed
        # oscillator's value does, within about six of its periods (593
        # candles at RSI 100 on a calm trending frame). A swing is compared
        # with the one before it, up to max_gap candles back, which must be in
        # the history too: a worst case, as rarely as swings are that far apart.
        convergence=Lookback(
            stages=(("osc_period",), ("left",), ("max_gap",), ("right",)), scales=((7,), (1,), (1,), (1,))
        ),
        source=(
            "Regular and hidden divergence (Murphy 1999, ch. 10; Brown 1999) between consecutive confirmed "
            "swing lows or highs (Williams fractals of left and right candles) and an oscillator: TA-Lib's RSI, "
            "MFI, CCI, MOM, ROC or WILLR; CMO, which is TA-Lib's CMO, smoothed as RSI is (2 * RSI - 100), not the "
            "CMO block; or CMO_CHANDE (1.4.0), the CMO block, Chande and Kroll's unsmoothed original"
        ),
    )
)
def divergence(df: pd.DataFrame, p: dict) -> pd.DataFrame:
    n = len(df)
    low, high = df["low"].to_numpy(dtype=float), df["high"].to_numpy(dtype=float)
    osc = oscillator(df, p["oscillator"], p["osc_period"])
    right, hidden = p["right"], p["form"] == "hidden"
    lows, highs = confirmed_swings(low, high, p["left"], right)
    signal = np.zeros(n)
    level_low = np.full(n, np.nan)
    level_high = np.full(n, np.nan)
    prev_low = prev_high = None  # (candle, price, oscillator)
    held_low = held_high = np.nan
    for c in range(n):
        bull = bear = False
        if lows[c]:
            t = c - right
            cur = (t, low[t], osc[t])
            if prev_low is not None and t - prev_low[0] <= p["max_gap"] and not np.isnan([cur[2], prev_low[2]]).any():
                lower_price, higher_price = cur[1] < prev_low[1], cur[1] > prev_low[1]
                lower_osc, higher_osc = _compare_with_tie(cur[2], prev_low[2])
                bull = (higher_price and lower_osc) if hidden else (lower_price and higher_osc)
            prev_low = cur
        if highs[c]:
            t = c - right
            cur = (t, high[t], osc[t])
            if (
                prev_high is not None
                and t - prev_high[0] <= p["max_gap"]
                and not np.isnan([cur[2], prev_high[2]]).any()
            ):
                lower_price, higher_price = cur[1] < prev_high[1], cur[1] > prev_high[1]
                lower_osc, higher_osc = _compare_with_tie(cur[2], prev_high[2])
                bear = (lower_price and higher_osc) if hidden else (higher_price and lower_osc)
            prev_high = cur
        if bull != bear:
            signal[c] = 1.0 if bull else -1.0
            if bull:
                held_low = low[c - right]
            else:
                held_high = high[c - right]
        level_low[c], level_high[c] = held_low, held_high
    return pd.DataFrame({SIGNAL: signal, "low": level_low, "high": level_high}, index=df.index)
