"""Trend building blocks.

Each block transcribes the code VolatiCloud generated for it before this
package existed (tools/legacy_snippets.json); its golden values hold it to
that code's output.
"""

import numpy as np
import pandas as pd
import talib.abstract as ta

from ..registry import Entry, Output, block
from ._order import ORDER
from ._params import factor, period, source


def _moving_average(block_id: str, fn, default_period: int, name: str):
    @block(
        Entry(
            id=block_id,
            order=ORDER[block_id],
            kind="indicator",
            category="trend",
            params=(period("period", default_period, 1, 500), source()),
            outputs=(Output(block_id.lower(), "", pane="price"),),
            source=f"TA-Lib {block_id} ({name})",
        )
    )
    def compute(df: pd.DataFrame, p: dict) -> pd.DataFrame:
        return pd.DataFrame({block_id.lower(): fn(df[p["source"]], timeperiod=p["period"])}, index=df.index)

    return compute


sma = _moving_average("SMA", ta.SMA, 20, "simple moving average")
ema = _moving_average("EMA", ta.EMA, 20, "exponential moving average")
wma = _moving_average("WMA", ta.WMA, 20, "weighted moving average")
dema = _moving_average("DEMA", ta.DEMA, 20, "double exponential moving average")
tema = _moving_average("TEMA", ta.TEMA, 20, "triple exponential moving average")
kama = _moving_average("KAMA", ta.KAMA, 10, "Kaufman adaptive moving average")


@block(
    Entry(
        id="MACD",
        order=ORDER["MACD"],
        kind="indicator",
        category="trend",
        params=(period("fast", 12, 2, 100), period("slow", 26, 2, 200), period("signal", 9, 1, 50)),
        outputs=(
            Output("macd", "macd", levels=(0,)),
            Output("signal", "signal"),
            Output("histogram", "histogram", levels=(0,)),
        ),
        source="TA-Lib MACD (Appel)",
    )
)
def macd(df: pd.DataFrame, p: dict) -> pd.DataFrame:
    m = ta.MACD(df, fastperiod=p["fast"], slowperiod=p["slow"], signalperiod=p["signal"])
    return pd.DataFrame(
        {"macd": m["macd"], "signal": m["macdsignal"], "histogram": m["macdhist"]},
        index=df.index,
    )


@block(
    Entry(
        id="ADX",
        order=ORDER["ADX"],
        kind="indicator",
        category="trend",
        params=(period("period", 14, 2, 100),),
        outputs=(
            Output("adx", "", range=(0, 100), levels=(25,)),
            Output("plus_di", "plus_di", range=(0, 100)),
            Output("minus_di", "minus_di", range=(0, 100)),
        ),
        source="TA-Lib ADX, PLUS_DI, MINUS_DI (Wilder)",
    )
)
def adx(df: pd.DataFrame, p: dict) -> pd.DataFrame:
    n = p["period"]
    return pd.DataFrame(
        {
            "adx": ta.ADX(df, timeperiod=n),
            "plus_di": ta.PLUS_DI(df, timeperiod=n),
            "minus_di": ta.MINUS_DI(df, timeperiod=n),
        },
        index=df.index,
    )


@block(
    Entry(
        id="ICHIMOKU",
        order=ORDER["ICHIMOKU"],
        kind="indicator",
        category="trend",
        params=(period("conv", 9, 1, 100), period("base", 26, 1, 200), period("span", 52, 1, 500)),
        outputs=(
            Output("tenkan", "tenkan", pane="price"),
            Output("kijun", "kijun", pane="price"),
            Output("senkou_a", "senkou_a", pane="price"),
            Output("senkou_b", "senkou_b", pane="price"),
        ),
        source="Ichimoku Kinko Hyo (Hosoda); spans shifted forward by the base period, so no look-ahead",
    )
)
def ichimoku(df: pd.DataFrame, p: dict) -> pd.DataFrame:
    high, low = df["high"], df["low"]
    tenkan = (high.rolling(p["conv"]).max() + low.rolling(p["conv"]).min()) / 2
    kijun = (high.rolling(p["base"]).max() + low.rolling(p["base"]).min()) / 2
    senkou_a = ((tenkan + kijun) / 2).shift(p["base"])
    senkou_b = ((high.rolling(p["span"]).max() + low.rolling(p["span"]).min()) / 2).shift(p["base"])
    return pd.DataFrame(
        {"tenkan": tenkan, "kijun": kijun, "senkou_a": senkou_a, "senkou_b": senkou_b},
        index=df.index,
    )


@block(
    Entry(
        id="SAR",
        order=ORDER["SAR"],
        kind="indicator",
        category="trend",
        params=(factor("acceleration", 0.02, 0.001, 0.5, decimals=3), factor("maximum", 0.2, 0.01, 1.0, decimals=2)),
        outputs=(Output("sar", "", pane="price"),),
        source="TA-Lib SAR (Wilder's parabolic stop and reverse)",
    )
)
def sar(df: pd.DataFrame, p: dict) -> pd.DataFrame:
    return pd.DataFrame(
        {"sar": ta.SAR(df, acceleration=p["acceleration"], maximum=p["maximum"])},
        index=df.index,
    )


@block(
    Entry(
        id="SUPERTREND",
        order=ORDER["SUPERTREND"],
        kind="indicator",
        category="trend",
        params=(period("period", 10, 1, 100), factor("multiplier", 3.0, 0.1, 10, decimals=1)),
        outputs=(Output("upper", "upper", pane="price"), Output("lower", "lower", pane="price")),
        source="ATR bands around the candle midpoint, without Supertrend's trailing logic or direction",
        # Frozen (ADR-0135): strategies that use it keep these bands.
        legacy=True,
        replaced_by="SUPERTREND_TRAILING",
    )
)
def supertrend(df: pd.DataFrame, p: dict) -> pd.DataFrame:
    atr = ta.ATR(df, timeperiod=p["period"])
    hl2 = (df["high"] + df["low"]) / 2
    m = p["multiplier"]
    return pd.DataFrame({"upper": hl2 + (m * atr), "lower": hl2 - (m * atr)}, index=df.index)


@block(
    Entry(
        id="SUPERTREND_TRAILING",
        order=ORDER["SUPERTREND_TRAILING"],
        kind="indicator",
        category="trend",
        params=(period("period", 10, 1, 100), factor("multiplier", 3.0, 0.1, 10, decimals=1)),
        outputs=(
            Output("line", "", pane="price"),
            Output("direction", "direction", range=(-1, 1), levels=(0,)),
        ),
        source=(
            "Supertrend (Olivier Seban), as TradingView's ta.supertrend defines it: Wilder ATR bands "
            "around (high + low) / 2 that move only toward price, and a direction (+1 up, -1 down) "
            "that turns when close crosses the band it follows"
        ),
    )
)
def supertrend_trailing(df: pd.DataFrame, p: dict) -> pd.DataFrame:
    atr = ta.ATR(df, timeperiod=p["period"]).to_numpy(dtype=float)
    high, low, close = (df[c].to_numpy(dtype=float) for c in ("high", "low", "close"))
    m = p["multiplier"]
    n = len(df)
    line = np.full(n, np.nan)
    direction = np.full(n, np.nan)
    upper = lower = np.nan
    started = False
    for i in range(n):
        if np.isnan(atr[i]):
            continue
        hl2 = (high[i] + low[i]) / 2
        basic_upper, basic_lower = hl2 + m * atr[i], hl2 - m * atr[i]
        if not started:
            # The first candle with an ATR starts down, following the upper band.
            upper, lower, d, started = basic_upper, basic_lower, -1.0, True
        else:
            # A band moves only toward price, unless the last close broke it.
            upper = basic_upper if basic_upper < upper or close[i - 1] > upper else upper
            lower = basic_lower if basic_lower > lower or close[i - 1] < lower else lower
            if direction[i - 1] == -1:
                d = 1.0 if close[i] > upper else -1.0
            else:
                d = -1.0 if close[i] < lower else 1.0
        direction[i] = d
        line[i] = lower if d == 1 else upper
    return pd.DataFrame({"line": line, "direction": direction}, index=df.index)


@block(
    Entry(
        id="PIVOT",
        order=ORDER["PIVOT"],
        kind="indicator",
        category="trend",
        params=(),
        outputs=(Output("pivot", "", pane="price"), Output("r1", "r1", pane="price"), Output("s1", "s1", pane="price")),
        source="Floor-trader pivot of the previous candle",
        # Frozen (ADR-0135): strategies that use it keep this pivot.
        legacy=True,
        replaced_by="PIVOT_SESSION",
    )
)
def pivot(df: pd.DataFrame, p: dict) -> pd.DataFrame:
    prev_high, prev_low = df["high"].shift(1), df["low"].shift(1)
    pp = (prev_high + prev_low + df["close"].shift(1)) / 3
    return pd.DataFrame({"pivot": pp, "r1": 2 * pp - prev_low, "s1": 2 * pp - prev_high}, index=df.index)
