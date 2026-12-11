"""Smart-money-concepts Market events, never looking ahead (VolatiCloud #5116).

Written from the concepts' published definitions (market structure as Murphy,
Technical Analysis of the Financial Markets, 1999, ch. 4, defines a trend by
its swing highs and lows; the fair-value gap as ICT's three-candle imbalance),
not from any library: smartmoneyconcepts 0.0.27 stamps a swing on the swing
candle and a gap on its middle candle, which reads later candles (MEASURED,
research/21). Each event here is stamped on the candle that confirms it.

- SWING: a swing low (bullish) or swing high (bearish), blocks/_structure.py,
  confirmed `right` candles after it.
- STRUCTURE: a close beyond the latest confirmed swing high (bullish) or
  swing low (bearish), each swing broken at most once. A break in the
  direction of the last break, or the first break, is a break of structure
  (BOS); a break against it a change of character (CHOCH). Stamped on the
  breaking candle itself.
- FVG: three candles where the third's low is above the first's high
  (bullish) or its high below the first's low (bearish), the gap at least
  min_size % of the middle candle's close. The middle candle is the event;
  the third confirms it.

A candle that confirms both directions reads 0 and moves no level.
"""

import numpy as np
import pandas as pd

from ..registry import SIGNAL, ConfirmationDelay, Entry, Lookback, Output, Param, block
from ._order import ORDER
from ._params import period
from ._structure import confirmed_swings

PRICE_LEVELS = (Output("low", "low", pane="price"), Output("high", "high", pane="price"))


def _signal():
    return Output(SIGNAL, "", range=(-1, 1))


@block(
    Entry(
        id="SWING",
        order=ORDER["SWING"],
        kind="market_event",
        category="market_events",
        params=(period("left", 5, 1, 50), period("right", 5, 1, 50)),
        # low: the latest swing low's price; high: the latest swing high's.
        outputs=(_signal(), *PRICE_LEVELS),
        directions=("bullish", "bearish"),
        confirmation_delay=ConfirmationDelay(param="right"),
        lookback=Lookback(stages=(("left",), ("right",))),
        source=(
            "Swing low and swing high: a low strictly below the `left` lows before it and not above the "
            "`right` lows after it, and the mirror on highs (Williams fractals of any width), confirmed "
            "`right` candles later"
        ),
    )
)
def swing(df: pd.DataFrame, p: dict) -> pd.DataFrame:
    low, high = df["low"].to_numpy(dtype=float), df["high"].to_numpy(dtype=float)
    right = p["right"]
    lows, highs = confirmed_swings(low, high, p["left"], right)
    n = len(df)
    signal = np.zeros(n)
    out_low, out_high = np.full(n, np.nan), np.full(n, np.nan)
    held_low = held_high = np.nan
    for c in range(n):
        if lows[c] != highs[c]:
            signal[c] = 1.0 if lows[c] else -1.0
            if lows[c]:
                held_low = low[c - right]
            else:
                held_high = high[c - right]
        out_low[c], out_high[c] = held_low, held_high
    return pd.DataFrame({SIGNAL: signal, "low": out_low, "high": out_high}, index=df.index)


@block(
    Entry(
        id="STRUCTURE",
        order=ORDER["STRUCTURE"],
        kind="market_event",
        category="market_events",
        params=(
            period("left", 5, 1, 50),
            period("right", 5, 1, 50),
            Param("break_type", "select", "any", options=("any", "bos", "choch"), optimisable=True),
        ),
        # high: the latest bullish break's broken swing high; low: the latest
        # bearish break's broken swing low.
        outputs=(_signal(), *PRICE_LEVELS),
        directions=("bullish", "bearish"),
        confirmation_delay=ConfirmationDelay(candles=0),
        lookback=Lookback(stages=(("left",), ("right",))),
        # The latest unbroken swing of each side and the last break's
        # direction come from earlier candles: they settle after a few swings
        # each side (measured, tests/test_convergence.py).
        convergence=Lookback(stages=(("left",), ("right",)), scales=((4,), (6,)), candles=20),
        source=(
            "Market structure: a close above the latest confirmed swing high (bullish) or below the latest "
            "confirmed swing low (bearish), each swing broken once; a break of structure (BOS) continues the "
            "last break's direction, a change of character (CHOCH) reverses it"
        ),
    )
)
def structure(df: pd.DataFrame, p: dict) -> pd.DataFrame:
    low, high, close = (df[k].to_numpy(dtype=float) for k in ("low", "high", "close"))
    right, want = p["right"], p["break_type"]
    lows, highs = confirmed_swings(low, high, p["left"], right)
    n = len(df)
    signal = np.zeros(n)
    out_low, out_high = np.full(n, np.nan), np.full(n, np.nan)
    held_low = held_high = np.nan
    swing_high = swing_low = np.nan  # the latest unbroken swing of each side
    trend = 0  # the last break's direction
    for c in range(n):
        if highs[c]:
            swing_high = high[c - right]
        if lows[c]:
            swing_low = low[c - right]
        up = not np.isnan(swing_high) and close[c] > swing_high
        down = not np.isnan(swing_low) and close[c] < swing_low
        if up != down:
            direction = 1 if up else -1
            kind = "choch" if trend == -direction else "bos"
            trend = direction
            if up:
                broken, swing_high = swing_high, np.nan
            else:
                broken, swing_low = swing_low, np.nan
            if want in ("any", kind):
                signal[c] = float(direction)
                if up:
                    held_high = broken
                else:
                    held_low = broken
        out_low[c], out_high[c] = held_low, held_high
    return pd.DataFrame({SIGNAL: signal, "low": out_low, "high": out_high}, index=df.index)


@block(
    Entry(
        id="FVG",
        order=ORDER["FVG"],
        kind="market_event",
        category="market_events",
        # min_size is not optimisable: its default, 0 (every gap), is its
        # minimum, so a hyperopt range around it would be one-sided; a user
        # sets it.
        params=(Param("min_size", "float", 0.0, 0.0, 5.0, decimals=2),),
        outputs=(
            _signal(),
            Output("bull_top", "bull_top", pane="price"),
            Output("bull_bottom", "bull_bottom", pane="price"),
            Output("bear_top", "bear_top", pane="price"),
            Output("bear_bottom", "bear_bottom", pane="price"),
        ),
        directions=("bullish", "bearish"),
        confirmation_delay=ConfirmationDelay(candles=1),
        lookback=Lookback(candles=2),
        source=(
            "Fair-value gap (ICT): candles 1-3 where candle 3's low is above candle 1's high (bullish, the gap "
            "from that high to that low) or candle 3's high is below candle 1's low (bearish), the gap at "
            "least min_size % of candle 2's close; confirmed on candle 3"
        ),
    )
)
def fvg(df: pd.DataFrame, p: dict) -> pd.DataFrame:
    low, high, close = (df[k].to_numpy(dtype=float) for k in ("low", "high", "close"))
    n = len(df)
    first_high = np.r_[np.full(2, np.nan), high][:n]
    first_low = np.r_[np.full(2, np.nan), low][:n]
    middle = np.r_[np.nan, close][:n]
    floor = p["min_size"] / 100 * middle
    with np.errstate(invalid="ignore"):
        bull = (low > first_high) & (low - first_high >= floor)
        bear = (high < first_low) & (first_low - high >= floor)
    signal = np.where(bull, 1.0, np.where(bear, -1.0, 0.0))

    def held(values: np.ndarray, where: np.ndarray) -> np.ndarray:
        return pd.Series(np.where(where, values, np.nan)).ffill().to_numpy()

    return pd.DataFrame(
        {
            SIGNAL: signal,
            "bull_top": held(low, bull),
            "bull_bottom": held(first_high, bull),
            "bear_top": held(first_low, bear),
            "bear_bottom": held(high, bear),
        },
        index=df.index,
    )
