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

from ..registry import PERCENTILE_MAX_CANDLES, PERCENTILE_METHOD, Entry, Lookback, Output, Param, block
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
        # until the first such close, and depends on it after, so how long it
        # persists is a first-passage time: a percentile, not a bound
        # (PERCENTILE_METHOD). p98 450 candles at period 2 (worst 552), 121 at
        # period 10, 249 at period 200.
        convergence=Lookback(stages=(("period",),), scales=((2,),), candles=1000),
        convergence_kind="percentile",
        source=(
            "SSL channel, Beckers (TradingView, 2016): the SMAs of the highs and the lows over period; the "
            "direction turns up on a close above the high SMA and down on a close below the low SMA, else "
            "holds (0 until the first such close); up is the high SMA and down the low SMA, swapped while the "
            "direction is down. Its convergence is a percentile, not a bound: the 98th of " + PERCENTILE_METHOD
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
# An average volume at or below this fraction of the largest volume seen so
# far is none: TA-Lib's running SMA of a stretch with no volume leaves a
# residue (about 1e-17 of the volume) where it should give 0.
VFI_NO_VOLUME = 1e-9


def _ema_where_defined(x: np.ndarray, period: int) -> np.ndarray:
    """TA-Lib's EMA over the defined values of x, NaN where x is: a stretch
    where x is undefined is skipped, the EMA carrying on after it, where
    TA-Lib's EMA would stay NaN for good."""
    out = np.full(len(x), np.nan)
    defined = ~np.isnan(x)
    if defined.sum() >= period:
        out[defined] = talib.EMA(x[defined], timeperiod=period)
    return out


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
            "cutoff, -vc if < -cutoff, else 0; VFI = EMA(sum(vcp, length) / vave, 3), undefined where no volume "
            "traded over the window. The 3-candle EMA is Katsanos's; freqtrade's technical.vfi leaves VFI "
            "unsmoothed by default. ma = EMA(VFI, ma_length) is not Katsanos's: the signal line common platform "
            "ports add"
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
    # No volume over the window: each candle's volume is capped at 0, and the
    # flow per average volume is undefined. The scale is the largest volume
    # up to the candle, never a later one.
    seen = np.fmax.accumulate(np.r_[np.nan, volume[:-1]])
    with np.errstate(invalid="ignore"):
        none = vave <= VFI_NO_VOLUME * seen
    vave[none] = 0.0
    vc = np.minimum(volume, p["vcoef"] * vave)
    mf = tp - np.r_[np.nan, tp[:-1]]
    with np.errstate(invalid="ignore"):
        vcp = np.where(mf > cutoff, vc, np.where(mf < -cutoff, -vc, 0.0))
    vcp[np.isnan(cutoff) | np.isnan(vc) | np.isnan(mf)] = np.nan
    with np.errstate(divide="ignore", invalid="ignore"):
        raw = talib.SUM(vcp, timeperiod=p["length"]) / vave
    raw[none] = np.nan
    smooth = _ema_where_defined(raw, VFI_SMOOTHING)
    return pd.DataFrame({"vfi": smooth, "ma": _ema_where_defined(smooth, p["ma_length"])}, index=df.index)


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
        # The averages and Wilder's ATR settle like their own; the trailing
        # stop carries its state until it flips, a first-passage time, which a
        # wide multiplier on a calm market makes rare. The declaration is a
        # percentile, not a bound (PERCENTILE_METHOD, every ma_type, which
        # measured alike): p98 266 candles at the defaults, 11255 at length
        # 10, period 10, multiplier 10, and no flip within the 12,000 candles
        # at length 200, period 100, multiplier 10. The 98th percentile is
        # past PERCENTILE_MAX_CANDLES at every multiplier-10 corner, so PMAX
        # declares the cap.
        convergence=Lookback(candles=PERCENTILE_MAX_CANDLES),
        convergence_kind="percentile",
        source=(
            "PMax (Profit Maximizer), Ozbilgic (TradingView, 2020): MAvg = MA(hl2, length); long stop = MAvg - "
            "multiplier * ATR(period), raised only while MAvg stays above the previous one; short stop = MAvg + "
            "multiplier * ATR, lowered only while MAvg stays below the previous one; the direction starts long "
            "and turns short when MAvg falls below the previous long stop, long when it rises above the previous "
            "short stop; PMax is the stop of the current direction. Its convergence is a percentile, not a bound: "
            "the 98th of " + PERCENTILE_METHOD + ", every MA type alike, capped at 5000 candles; a calm market "
            "with a wide multiplier can carry the stop longer. Ozbilgic's script is published under the Mozilla "
            "Public License 2.0, as it states; this is written from the formula, not from the script"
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
