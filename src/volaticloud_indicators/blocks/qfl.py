"""QFL base cracks and drawdown from the high (VolatiCloud #5118).

Demand: Gainium offers both, 3Commas runs a QFL bot and Bitsgap a QFL grid
(research/21-INDICATOR-CATALOG-2026-12.md in the VolatiCloud spec workspace).

- QFL ("Quickfingers Luc" base trading, as 3Commas and Gainium describe it): a
  base is a swing low (blocks/_structure.py) from which price then bounced at
  least `bounce` %; it becomes the active base on the candle whose high
  completes that bounce, replacing the one before. A close more than `crack`
  % below the active base cracks it: a bullish Market event (QFL buys the
  panic below a base), stamped on the cracking candle; each base cracks once.
  Level base: the latest cracked base, held.
- ATH_DRAWDOWN: how far the close is below the highest high of the last
  `period` candles, in percent (0 at a new high): research/21's "ATH (or
  N-bar high) drawdown %". A true all-time high would depend on where the
  loaded history starts, which no host controls, so the window is a
  parameter.
"""

import numpy as np
import pandas as pd
import talib

from ..registry import PERCENTILE_METHOD, SIGNAL, ConfirmationDelay, Entry, Lookback, Output, block
from ._order import ORDER
from ._params import factor, period
from ._structure import confirmed_swings


@block(
    Entry(
        id="QFL",
        order=ORDER["QFL"],
        kind="market_event",
        category="market_events",
        params=(
            period("left", 5, 1, 50),
            period("right", 5, 1, 50),
            factor("bounce", 3.0, 0.5, 20.0, decimals=1),
            factor("crack", 3.0, 0.5, 20.0, decimals=1),
        ),
        outputs=(Output(SIGNAL, "", range=(-1, 1)), Output("base", "base", pane="price")),
        directions=("bullish",),
        confirmation_delay=ConfirmationDelay(candles=0),
        lookback=Lookback(stages=(("left",), ("right",))),
        # The active base comes from earlier swings and holds until price
        # bounces off it by bounce percent, then until a close cracks it, so
        # how long it persists depends on the market's volatility and on
        # bounce and crack, which no formula in the periods bounds: a
        # percentile, not a bound (PERCENTILE_METHOD). p98 822 candles at left
        # 5, right 1, bounce and crack 20 (worst 959); at bounce 3 and crack
        # 20 the tail is the heaviest, p98 46, p99 2107, worst 5391.
        convergence=Lookback(stages=(("left",), ("right",)), candles=900),
        convergence_kind="percentile",
        source=(
            "QFL base crack (Quickfingers Luc, as 3Commas and Gainium describe it): a swing low price then "
            "bounced `bounce` % from becomes the base; a close `crack` % below it cracks the base, once. Its "
            "convergence is a percentile, not a bound: the 98th of " + PERCENTILE_METHOD
        ),
    )
)
def qfl(df: pd.DataFrame, p: dict) -> pd.DataFrame:
    low, high, close = (df[k].to_numpy(dtype=float) for k in ("low", "high", "close"))
    right = p["right"]
    lows, _ = confirmed_swings(low, high, p["left"], right)
    bounce, crack = 1 + p["bounce"] / 100, 1 - p["crack"] / 100
    n = len(df)
    signal = np.zeros(n)
    out = np.full(n, np.nan)
    held = np.nan
    candidate = np.nan  # the latest swing low, until it bounces
    peak = np.nan  # the highest high since that swing low
    base = np.nan  # the active base
    for c in range(n):
        if lows[c]:
            t = c - right
            # The candles after the swing up to this one (confirmed_swings
            # refuses right below 1).
            candidate, peak = low[t], np.nanmax(high[t + 1 : c + 1])
        elif not np.isnan(candidate):
            peak = high[c] if np.isnan(peak) else max(peak, high[c])
        if not np.isnan(candidate) and peak >= candidate * bounce:
            base, candidate = candidate, np.nan
        if not np.isnan(base) and close[c] < base * crack:
            signal[c], held, base = 1.0, base, np.nan
        out[c] = held
    return pd.DataFrame({SIGNAL: signal, "base": out}, index=df.index)


@block(
    Entry(
        id="ATH_DRAWDOWN",
        order=ORDER["ATH_DRAWDOWN"],
        kind="indicator",
        category="volatility",
        params=(period("period", 500, 2, 2000),),
        outputs=(Output("drawdown", "", range=(-100, 0)),),
        lookback=Lookback(stages=(("period",),)),
        source="Drawdown from the high: (close / highest high of the last `period` candles - 1) * 100",
    )
)
def ath_drawdown(df: pd.DataFrame, p: dict) -> pd.DataFrame:
    top = talib.MAX(df["high"].to_numpy(dtype=float), timeperiod=p["period"])
    with np.errstate(divide="ignore", invalid="ignore"):
        drawdown = (df["close"].to_numpy(dtype=float) / top - 1) * 100
    return pd.DataFrame({"drawdown": drawdown}, index=df.index)
