"""Volatility building blocks (see trend.py for how they are held to their contract)."""

import pandas as pd
import talib.abstract as ta

from ..registry import Entry, Lookback, Output, block
from ._order import ORDER
from ._params import factor, period, source


@block(
    Entry(
        id="ATR",
        order=ORDER["ATR"],
        kind="indicator",
        category="volatility",
        params=(period("period", 14, 1, 100),),
        outputs=(Output("atr", ""),),
        lookback=Lookback(stages=(("period",),)),
        source="TA-Lib ATR (Wilder's average true range)",
    )
)
def atr(df: pd.DataFrame, p: dict) -> pd.DataFrame:
    return pd.DataFrame({"atr": ta.ATR(df, timeperiod=p["period"])}, index=df.index)


@block(
    Entry(
        id="BB",
        order=ORDER["BB"],
        kind="indicator",
        category="volatility",
        params=(period("period", 20, 2, 200), factor("std_dev", 2.0, 0.1, 5.0, decimals=1)),
        outputs=(
            Output("upper", "upper", pane="price"),
            Output("middle", "middle", pane="price"),
            Output("lower", "lower", pane="price"),
            Output("width", "width"),
        ),
        lookback=Lookback(stages=(("period",),)),
        source="TA-Lib BBANDS over a simple moving average (Bollinger); width is (upper - lower) / middle",
    )
)
def bollinger(df: pd.DataFrame, p: dict) -> pd.DataFrame:
    sd = p["std_dev"]
    b = ta.BBANDS(df, timeperiod=p["period"], nbdevup=sd, nbdevdn=sd, matype=0)
    return pd.DataFrame(
        {
            "upper": b["upperband"],
            "middle": b["middleband"],
            "lower": b["lowerband"],
            "width": (b["upperband"] - b["lowerband"]) / b["middleband"],
        },
        index=df.index,
    )


@block(
    Entry(
        id="KC",
        order=ORDER["KC"],
        kind="indicator",
        category="volatility",
        params=(
            period("period", 20, 1, 200),
            factor("multiplier", 2.0, 0.1, 5.0, decimals=1),
            period("atr_period", 10, 1, 100),
            source(),
        ),
        outputs=(
            Output("upper", "upper", pane="price"),
            Output("middle", "middle", pane="price"),
            Output("lower", "lower", pane="price"),
        ),
        lookback=Lookback(stages=(("period", "atr_period"),)),
        source="Keltner channels: an EMA of the source with TA-Lib ATR bands",
    )
)
def keltner(df: pd.DataFrame, p: dict) -> pd.DataFrame:
    mid = ta.EMA(df[p["source"]], timeperiod=p["period"])
    atr = ta.ATR(df, timeperiod=p["atr_period"])
    m = p["multiplier"]
    return pd.DataFrame({"upper": mid + (m * atr), "middle": mid, "lower": mid - (m * atr)}, index=df.index)
