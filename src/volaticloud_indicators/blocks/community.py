"""PMAX, SSL channel, VFI and Laguerre RSI (VolatiCloud #5119).

Every average's period starts at 2: an average of one candle is the price
itself, and TA-Lib 0.6 (Freqtrade 2025.10) refuses it.

Indicators Freqtrade's community strategies use (demand: research/21 in the
VolatiCloud spec workspace, Wave 2 row 21, "strategies ported from freqtrade
community"), written clean-room from their published formulas (decision 36 of
#5081): never from GPL code, each block's source citing the publication it
follows.
"""

import numpy as np
import pandas as pd
import talib

from ..registry import Entry, Lookback, Output, Param, block
from ._order import ORDER
from ._params import factor, period, source
from .trend import MA_TYPES


@block(
    Entry(
        id="LAGUERRE_RSI",
        order=ORDER["LAGUERRE_RSI"],
        kind="indicator",
        category="momentum",
        params=(factor("gamma", 0.5, 0.0, 0.9, decimals=2), source()),
        outputs=(Output("rsi", "", range=(0, 1), levels=(0.2, 0.8)),),
        # The first value needs a candle before it; the four filters start at
        # the first price and forget it at the rate gamma sets. gamma is not a
        # period, so the convergence is the worst gamma's, measured: 220
        # candles at 0.9 (31 at the default 0.5). gamma stops at 0.9 because
        # 0.95 doubles that.
        lookback=Lookback(candles=1),
        convergence=Lookback(candles=300),
        source=(
            "Laguerre RSI, Ehlers, Cybernetic Analysis for Stocks and Futures (2004), ch. 14: "
            "L0 = (1 - g) p + g L0[1]; Lk = -g L(k-1) + L(k-1)[1] + g Lk[1] for k = 1..3; "
            "RSI = CU / (CU + CD) over the three differences, held where CU + CD = 0; the filters start at "
            "the first price"
        ),
    )
)
def laguerre_rsi(df: pd.DataFrame, p: dict) -> pd.DataFrame:
    price = df[p["source"]].to_numpy(dtype=float)
    g = p["gamma"]
    n = len(price)
    out = np.full(n, np.nan)
    if n == 0:
        return pd.DataFrame({"rsi": out}, index=df.index)
    filters = np.full(4, price[0])
    held = np.nan
    for i in range(1, n):
        prev = filters.copy()
        filters[0] = (1 - g) * price[i] + g * prev[0]
        for k in range(1, 4):
            filters[k] = -g * filters[k - 1] + prev[k - 1] + g * prev[k]
        diff = filters[:3] - filters[1:]
        cu, cd = diff[diff > 0].sum(), -diff[diff < 0].sum()
        if cu + cd != 0:
            held = cu / (cu + cd)
        out[i] = held
    return pd.DataFrame({"rsi": out}, index=df.index)


@block(
    Entry(
        id="SSL",
        order=ORDER["SSL"],
        kind="indicator",
        category="trend",
        params=(period("period", 10, 2, 200),),
        outputs=(
            Output("up", "up", pane="price"),
            Output("down", "down", pane="price"),
            Output("direction", "direction", range=(-1, 1), levels=(0,)),
        ),
        lookback=Lookback(stages=(("period",),)),
        # The direction holds until a close leaves the channel: it reads 0
        # until the first such close, and depends on it after. Measured up to
        # 30 candles at period 2 (a 60-walk stress); about 20% over that.
        convergence=Lookback(stages=(("period",),), scales=((1.5,),), candles=40),
        source=(
            "SSL channel, Beckers (TradingView, 2016): the SMAs of the highs and the lows over period; the "
            "direction turns up on a close above the high SMA and down on a close below the low SMA, else "
            "holds (0 until the first such close); up is the high SMA and down the low SMA, swapped while the "
            "direction is down"
        ),
    )
)
def ssl(df: pd.DataFrame, p: dict) -> pd.DataFrame:
    sma_high = talib.SMA(df["high"].to_numpy(dtype=float), timeperiod=p["period"])
    sma_low = talib.SMA(df["low"].to_numpy(dtype=float), timeperiod=p["period"])
    close = df["close"].to_numpy(dtype=float)
    n = len(close)
    direction = np.full(n, np.nan)
    state = 0.0
    for i in range(n):
        if np.isnan(sma_high[i]) or np.isnan(sma_low[i]):
            continue
        if close[i] > sma_high[i]:
            state = 1.0
        elif close[i] < sma_low[i]:
            state = -1.0
        direction[i] = state
    up = np.where(direction < 0, sma_low, sma_high)
    down = np.where(direction < 0, sma_high, sma_low)
    return pd.DataFrame({"up": up, "down": down, "direction": direction}, index=df.index)


# Katsanos's fixed window for the volatility of the typical price.
VFI_VOLATILITY_WINDOW = 30
# Katsanos smooths the raw VFI with a 3-candle EMA.
VFI_SMOOTHING = 3


@block(
    Entry(
        id="VFI",
        order=ORDER["VFI"],
        kind="indicator",
        category="volume",
        params=(
            period("length", 130, VFI_VOLATILITY_WINDOW, 500),
            factor("coef", 0.2, 0.0, 1.0, decimals=2),
            factor("vcoef", 2.5, 1.0, 10.0, decimals=1),
            period("ma_length", 5, 2, 50),
        ),
        outputs=(Output("vfi", "", levels=(0,)), Output("ma", "ma", levels=(0,))),
        # The volume average over length ends a candle back (length at least
        # the 30-candle volatility window); the flows it caps are summed over
        # length more; then the 3-candle smoothing and the EMA.
        lookback=Lookback(stages=(("length",), ("length",), ("ma_length",)), candles=VFI_SMOOTHING),
        # Measured: the EMAs settle at about 8 of their periods each, over the
        # two length windows and the 30-candle volatility (1019 candles at
        # length 500); the windows carry about 20% headroom.
        convergence=Lookback(
            stages=(("length",), ("length",), ("ma_length",)),
            scales=((1.2,), (1.2,), (8,)),
            candles=VFI_VOLATILITY_WINDOW,
        ),
        source=(
            "Volume Flow Indicator, Katsanos, 'Using Money Flow to Stay with the Trend', Technical Analysis of "
            "Stocks & Commodities, June 2004: typical price tp = (H + L + C) / 3; cutoff = coef * stdev(ln tp - "
            "ln tp[1], 30) * C; vave = SMA(V, length)[1]; vc = min(V, vcoef * vave); vcp = vc if tp - tp[1] > "
            "cutoff, -vc if < -cutoff, else 0; VFI = EMA(sum(vcp, length) / vave, 3). ma = EMA(VFI, ma_length) is "
            "not Katsanos's: the signal line common platform ports add"
        ),
    )
)
def vfi(df: pd.DataFrame, p: dict) -> pd.DataFrame:
    high, low, close, volume = (df[k].to_numpy(dtype=float) for k in ("high", "low", "close", "volume"))
    tp = (high + low + close) / 3
    with np.errstate(divide="ignore", invalid="ignore"):
        inter = np.log(tp) - np.log(np.r_[np.nan, tp[:-1]])
    vinter = talib.STDDEV(inter, timeperiod=VFI_VOLATILITY_WINDOW, nbdev=1)
    cutoff = p["coef"] * vinter * close
    vave = np.r_[np.nan, talib.SMA(volume, timeperiod=p["length"])[:-1]]
    vc = np.minimum(volume, p["vcoef"] * vave)
    mf = tp - np.r_[np.nan, tp[:-1]]
    with np.errstate(invalid="ignore"):
        vcp = np.where(mf > cutoff, vc, np.where(mf < -cutoff, -vc, 0.0))
    vcp[np.isnan(cutoff) | np.isnan(vc) | np.isnan(mf)] = np.nan
    with np.errstate(divide="ignore", invalid="ignore"):
        raw = talib.SUM(vcp, timeperiod=p["length"]) / vave
    smooth = talib.EMA(raw, timeperiod=VFI_SMOOTHING)
    return pd.DataFrame({"vfi": smooth, "ma": talib.EMA(smooth, timeperiod=p["ma_length"])}, index=df.index)


# The averages Ozbilgic's PMax offers that TA-Lib computes, from MA's map.
PMAX_MA_TYPES = ("EMA", "SMA", "WMA")


@block(
    Entry(
        id="PMAX",
        order=ORDER["PMAX"],
        kind="indicator",
        category="trend",
        params=(
            period("length", 10, 2, 200),
            Param("ma_type", "select", "EMA", options=PMAX_MA_TYPES, optimisable=True),
            period("period", 10, 1, 100),
            factor("multiplier", 3.0, 0.1, 10.0, decimals=1),
        ),
        outputs=(
            Output("pmax", "", pane="price"),
            Output("mavg", "mavg", pane="price"),
            Output("direction", "direction", range=(-1, 1), levels=(0,)),
        ),
        lookback=Lookback(stages=(("length", "period"),)),
        # Wilder's ATR and the EMA settle like ATR's and EMA's own; the
        # trailing stop carries its state until it flips, a first-passage time,
        # heavy-tailed, which a wide multiplier on a trending market makes rare.
        # No formula bounds it, so the declaration is a percentile, not a
        # bound: twice the worst seen over 200 seeds with dense starts and the
        # review's 60-walk stress (266 candles at the defaults; worst 6837 at
        # length 200, period 50, multiplier 10; 3842 at length 50, period 10).
        # A rarer history can settle later.
        convergence=Lookback(stages=(("length",), ("period",)), scales=((40,), (16,)), candles=5600),
        source=(
            "PMax (Profit Maximizer), Ozbilgic (TradingView, 2020): MAvg = MA(hl2, length); long stop = MAvg - "
            "multiplier * ATR(period), raised only while MAvg stays above the previous one; short stop = MAvg + "
            "multiplier * ATR, lowered only while MAvg stays below the previous one; the direction starts long "
            "and turns short when MAvg falls below the previous long stop, long when it rises above the previous "
            "short stop; PMax is the stop of the current direction"
        ),
    )
)
def pmax(df: pd.DataFrame, p: dict) -> pd.DataFrame:
    high, low, close = (df[k].to_numpy(dtype=float) for k in ("high", "low", "close"))
    mavg = talib.MA((high + low) / 2, timeperiod=p["length"], matype=MA_TYPES[p["ma_type"]])
    atr = talib.ATR(high, low, close, timeperiod=p["period"])
    n = len(close)
    line = np.full(n, np.nan)
    direction = np.full(n, np.nan)
    long_stop = short_stop = np.nan
    state = np.nan
    for i in range(n):
        if np.isnan(mavg[i]) or np.isnan(atr[i]):
            continue
        band = p["multiplier"] * atr[i]
        prev_long = long_stop if not np.isnan(long_stop) else mavg[i] - band
        prev_short = short_stop if not np.isnan(short_stop) else mavg[i] + band
        long_stop = max(mavg[i] - band, prev_long) if mavg[i] > prev_long else mavg[i] - band
        short_stop = min(mavg[i] + band, prev_short) if mavg[i] < prev_short else mavg[i] + band
        if np.isnan(state):
            state = 1.0
        elif state == -1 and mavg[i] > prev_short:
            state = 1.0
        elif state == 1 and mavg[i] < prev_long:
            state = -1.0
        direction[i] = state
        line[i] = long_stop if state == 1 else short_stop
    return pd.DataFrame({"pmax": line, "mavg": mavg, "direction": direction}, index=df.index)
