"""Volatility building blocks (see trend.py for how they are held to their contract)."""

import numpy as np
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
        convergence=Lookback(stages=(("period",),), scales=((17,),)),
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
        convergence=Lookback(stages=(("period", "atr_period"),), scales=((10, 16),)),
        source="Keltner channels: an EMA of the source with TA-Lib ATR bands",
    )
)
def keltner(df: pd.DataFrame, p: dict) -> pd.DataFrame:
    mid = ta.EMA(df[p["source"]], timeperiod=p["period"])
    atr = ta.ATR(df, timeperiod=p["atr_period"])
    m = p["multiplier"]
    return pd.DataFrame({"upper": mid + (m * atr), "middle": mid, "lower": mid - (m * atr)}, index=df.index)


# --- Wave 1 (VolatiCloud #5113) ------------------------------------------------------


@block(
    Entry(
        id="NATR",
        order=ORDER["NATR"],
        kind="indicator",
        category="volatility",
        params=(period("period", 14, 1, 100),),
        outputs=(Output("natr", ""),),
        lookback=Lookback(stages=(("period",),)),
        # Wilder's ATR over the close: it settles as the ATR does, a little
        # later where the close moves (measured), so with its own headroom.
        convergence=Lookback(stages=(("period",),), scales=((18,),)),
        source=(
            "TA-Lib NATR: Wilder's average true range as a percent of the close. At period 1 the "
            "average is the true range itself, 100 * TRANGE / close: TA-Lib's NATR returns the raw "
            "true range there, in price units"
        ),
    )
)
def normalized_atr(df: pd.DataFrame, p: dict) -> pd.DataFrame:
    if p["period"] == 1:
        # TA-Lib's NATR(1) is TRANGE, not normalised; Wilder's average of
        # one true range is that true range, as a percent of the close.
        natr = 100 * ta.TRANGE(df) / df["close"].to_numpy(dtype=float)
    else:
        natr = ta.NATR(df, timeperiod=p["period"])
    return pd.DataFrame({"natr": natr}, index=df.index)


@block(
    Entry(
        id="STDDEV",
        order=ORDER["STDDEV"],
        kind="indicator",
        category="volatility",
        params=(period("period", 20, 2, 500), source()),
        outputs=(Output("stddev", ""),),
        lookback=Lookback(stages=(("period",),)),
        source=(
            "The population standard deviation of the source over the period, computed two-pass per "
            "window. Not TA-Lib's STDDEV: its running sums cancel at crypto prices, "
            "5% off on a near-flat window of BTC near 94,000"
        ),
    )
)
def standard_deviation(df: pd.DataFrame, p: dict) -> pd.DataFrame:
    _, std = _rolling_mean_std(df[p["source"]], p["period"])
    return pd.DataFrame({"stddev": std}, index=df.index)


def _rolling_mean_std(x: pd.Series, n: int) -> tuple[np.ndarray, np.ndarray]:
    """Mean and population standard deviation over the last n values,
    two-pass per window: each window's own mean, then the mean of the squared
    deviations from it, so a window is computed from its own values alone.
    Running sums (TA-Lib's STDDEV) and online updates (pandas' rolling std)
    both lose digits where the values are large and close together, BTC near
    94,000 two cents apart, and lose different digits on x86 and arm. A
    window holding a missing value has none. A flat window (every value the
    same) reads exactly 0: its mean, a sum divided, can sit an ulp off the
    value, and the deviation from it would read 1e-12 and a z-score +-1.
    Rows are taken in chunks so memory stays at a few _CHUNK * n values."""
    v = x.to_numpy(dtype=float)
    mean = np.full(len(v), np.nan)
    std = np.full(len(v), np.nan)
    if len(v) >= n:
        windows = np.lib.stride_tricks.sliding_window_view(v, n)
        for start in range(0, len(windows), _CHUNK):
            w = windows[start : start + _CHUNK]
            m = w.mean(axis=1, keepdims=True)
            dev = w - m
            flat = w.max(axis=1) == w.min(axis=1)
            at = slice(start + n - 1, start + n - 1 + len(w))
            mean[at] = np.where(flat, w[:, 0], m[:, 0])
            std[at] = np.where(flat, 0.0, np.sqrt((dev * dev).mean(axis=1)))
    return mean, std


# Rows per chunk of _rolling_mean_std: 2048 windows of 500 values is 8 MB
# per temporary (the deviations and their squares), about 16 MB at the peak.
_CHUNK = 2048


@block(
    Entry(
        id="ZSCORE",
        order=ORDER["ZSCORE"],
        kind="indicator",
        category="volatility",
        # From 3: over two values the source is always one deviation from
        # their mean, so a z-score of period 2 reads +-1 and nothing else.
        params=(period("period", 20, 3, 500), source()),
        outputs=(Output("zscore", "", levels=(-2, 2)),),
        lookback=Lookback(stages=(("period",),)),
        source=(
            "Z-score: the source's distance from its simple average over the period, in population "
            "standard deviations, the deviation as STDDEV computes it; 0 where the window is flat"
        ),
    )
)
def zscore(df: pd.DataFrame, p: dict) -> pd.DataFrame:
    source = df[p["source"]]
    x = source.to_numpy(dtype=float)
    mean, std = _rolling_mean_std(source, p["period"])
    # A flat window reads 0: the source sits on its mean.
    with np.errstate(divide="ignore", invalid="ignore"):
        z = np.where(std == 0, 0.0, (x - mean) / std)
    return pd.DataFrame({"zscore": z}, index=df.index)
