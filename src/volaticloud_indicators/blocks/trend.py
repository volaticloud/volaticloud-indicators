"""Trend building blocks.

Each block transcribes the code VolatiCloud generated for it before this
package existed (tools/legacy_snippets.json); its golden values hold it to
that code's output.
"""

import numpy as np
import pandas as pd
import talib.abstract as ta
from talib import MA_Type

from ..registry import Entry, Lookback, Output, Param, block
from ._order import ORDER
from ._params import factor, period, source


def _moving_average(block_id: str, fn, default_period: int, name: str, chained: int = 1, convergence=None):
    """chained is how many of the period's windows run one after another
    (DEMA smooths an EMA once more, TEMA twice). convergence is a recursive
    average's, measured (tests/test_convergence.py).

    Each is legacy since 0.7.0 (decision 35 of VolatiCloud #5081): the Moving
    Average family, MA, computes all six with a type, so pickers offer that
    one block. These keep computing exactly as published for the strategies
    that use them."""

    @block(
        Entry(
            id=block_id,
            order=ORDER[block_id],
            kind="indicator",
            category="trend",
            params=(period("period", default_period, 1, 500), source()),
            outputs=(Output(block_id.lower(), "", pane="price"),),
            lookback=Lookback(stages=(("period",),) * chained),
            convergence=convergence,
            source=f"TA-Lib {block_id} ({name})",
            legacy=True,
            replaced_by="MA",
        )
    )
    def compute(df: pd.DataFrame, p: dict) -> pd.DataFrame:
        return pd.DataFrame({block_id.lower(): fn(df[p["source"]], timeperiod=p["period"])}, index=df.index)

    return compute


# The measured convergence of each recursive average (tests/test_convergence.py),
# shared by the legacy blocks and MA's types. KAMA's smoothing adapts between
# fixed fast and slow constants, so its settling grows ever more slowly with
# the period (about 15 periods at 20, under 4 at 500): it declares the line
# that is safe at every period, with about 20% headroom over the worst
# measured, as every formula here has. T3 chains six EMAs of the period.
_P = ("period",)
MA_CONVERGENCE = {
    "EMA": Lookback(stages=(_P,), scales=((11,),)),
    "DEMA": Lookback(stages=(_P, _P), scales=((6,), (6,))),
    "TEMA": Lookback(stages=(_P, _P, _P), scales=((5,), (5,), (4,))),
    "KAMA": Lookback(stages=(_P,), scales=((16,),), candles=120),
    "T3": Lookback(stages=(_P,) * 6, scales=((3,),) * 3 + ((2,),) * 3),
}

sma = _moving_average("SMA", ta.SMA, 20, "simple moving average")
ema = _moving_average("EMA", ta.EMA, 20, "exponential moving average", convergence=MA_CONVERGENCE["EMA"])
wma = _moving_average("WMA", ta.WMA, 20, "weighted moving average")
dema = _moving_average(
    "DEMA", ta.DEMA, 20, "double exponential moving average", chained=2, convergence=MA_CONVERGENCE["DEMA"]
)
tema = _moving_average(
    "TEMA", ta.TEMA, 20, "triple exponential moving average", chained=3, convergence=MA_CONVERGENCE["TEMA"]
)
kama = _moving_average("KAMA", ta.KAMA, 10, "Kaufman adaptive moving average", convergence=MA_CONVERGENCE["KAMA"])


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
        ordered=(("fast", "slow"),),
        lookback=Lookback(stages=(("fast", "slow"), ("signal",))),
        # Measured at joint corners: a slow signal over fast averages settles
        # on its own (about 8 signal periods), so both stages carry a scale;
        # about 20% over the worst measured.
        convergence=Lookback(stages=(("fast", "slow"), ("signal",)), scales=((13, 13), (10,))),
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
        lookback=Lookback(stages=(("period",), ("period",))),
        # Measured up to about 18 periods, and up to 191 candles at period 2
        # where DX reads 0 or 100 for long runs: about 20% over both.
        convergence=Lookback(stages=(("period",), ("period",)), scales=((11,), (10,)), candles=200),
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
        lookback=Lookback(stages=(("conv", "base", "span"), ("base",))),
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
        lookback=Lookback(candles=1),
        # SAR settles at a trend reversal, not after a period: its settle time
        # is a first-passage time, heavy-tailed, so no formula bounds it and
        # the declaration is a percentile, not a bound. Over 200 seeds with
        # dense starts and the reviewer's 60-walk stress, about 30 candles at
        # its defaults and at most 1696 at its slowest acceleration (99th
        # percentile about 1100); it declares twice the worst seen, 3400, for
        # every setting. A rarer history can settle later.
        convergence=Lookback(candles=3400),
        convergence_kind="percentile",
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
        lookback=Lookback(stages=(("period",),)),
        # The ATR's start error scales with the multiplier: 15 periods at 10.
        convergence=Lookback(stages=(("period",),), scales=((18,),)),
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
        lookback=Lookback(stages=(("period",),)),
        # Its trailing line carries state from before the period too, until
        # the line flips: a first-passage time, heavy-tailed, and a wide
        # multiplier flips rarely, so no formula bounds it and the declaration
        # is a percentile, not a bound. Over 200 seeds with dense starts and
        # the reviewer's 60-walk stress, at most 1276 candles at period 10 and
        # multiplier 10, 1907 at period 100; it declares twice the worst seen
        # at each, 16 x period + 2400. A rarer history can settle later.
        convergence=Lookback(stages=(("period",),), scales=((16,),), candles=2400),
        convergence_kind="percentile",
        source=(
            "Supertrend (Olivier Seban), computed as TradingView's ta.supertrend computes it, warm-up "
            "included: true range and Wilder's RMA seeded as Pine seeds them, bands around (high + low) / 2 "
            "that move only toward price, and the line following the band of the current trend. direction "
            "is +1 in an uptrend and -1 in a downtrend: the inverse of Pine's sign"
        ),
    )
)
def supertrend_trailing(df: pd.DataFrame, p: dict) -> pd.DataFrame:
    """Pine's ta.supertrend, line by line (see tests/test_wave0.py for the Pine
    source). Pine's direction is -1 up; this block's is +1 up, so a condition
    `direction > 0` reads "uptrend". Before the ATR exists Pine's direction is
    already defined (down) while the line is missing; so is this block's."""
    n_period, m = int(p["period"]), float(p["multiplier"])
    high, low, close = (df[c].to_numpy(dtype=float) for c in ("high", "low", "close"))
    n = len(df)
    # The recursion is sequential, so it runs over Python floats: indexing a
    # numpy array one element at a time took about 8.6 times as long, and
    # hyperopt computes this block once per candidate (#5187). The arithmetic
    # is the same IEEE double arithmetic, so the values are bit-identical to
    # 1.0's (tests/test_supertrend_fast_path.py). x != x is a NaN test.
    atr = _pine_atr(high, low, close, n_period).tolist()
    hs, ls, cs = high.tolist(), low.tolist(), close.tolist()
    nan = float("nan")
    line = [nan] * n
    direction = [nan] * n
    upper = [nan] * n
    lower = [nan] * n
    prev_atr = prev_ub = prev_lb = prev_line = prev_close = nan
    for i in range(n):
        a, c = atr[i], cs[i]
        ub = lb = nan
        if a == a:
            hl2 = (hs[i] + ls[i]) / 2
            ub, lb = hl2 + m * a, hl2 - m * a
            # nz(): a previous band that does not exist counts as 0. A
            # comparison with NaN is false, as one with Pine's na is.
            nz_ub = 0.0 if prev_ub != prev_ub else prev_ub
            nz_lb = 0.0 if prev_lb != prev_lb else prev_lb
            lb = lb if lb > nz_lb or prev_close < nz_lb else nz_lb
            ub = ub if ub < nz_ub or prev_close > nz_ub else nz_ub
            lower[i], upper[i] = lb, ub
        if prev_atr != prev_atr:
            d = -1.0
        elif prev_line == (0.0 if prev_ub != prev_ub else prev_ub):
            # Following the upper band: turn up when close breaks above it.
            d = 1.0 if c > ub else -1.0
        else:
            # Following the lower band: turn down when close breaks below it.
            d = -1.0 if c < lb else 1.0
        direction[i] = d
        ln = lb if d == 1 else ub
        line[i] = ln
        prev_atr, prev_ub, prev_lb, prev_line, prev_close = a, ub, lb, ln, c
    return pd.DataFrame({"line": line, "direction": direction}, index=df.index)


def _pine_atr(high: np.ndarray, low: np.ndarray, close: np.ndarray, length: int) -> np.ndarray:
    """Pine's ta.atr: ta.rma(ta.tr(true), length). The true range of the first
    candle is high - low; the RMA is seeded with the simple mean of the first
    `length` true ranges (so it exists from candle length - 1, one candle
    before TA-Lib's ATR), and re-seeded that way after any missing value, as
    the documented pine_rma equivalent does. The reference says the built-in
    ignores na sources; whether it re-seeds after a hole is unverified (#30)."""
    n = len(high)
    tr = high - low
    if n > 1:
        prev = close[:-1]
        tr[1:] = np.maximum(np.maximum(high[1:] - low[1:], np.abs(high[1:] - prev)), np.abs(low[1:] - prev))
        # Pine's max with na is na; numpy's maximum propagates NaN the same way.
        # But ta.tr(true) handles na: after a candle with no close, the true
        # range is high - low, as on the first candle.
        tr[1:] = np.where(np.isnan(prev), high[1:] - low[1:], tr[1:])
    # Over Python floats, as supertrend_trailing's loop. A seed keeps numpy's
    # sum (pairwise, not Python's left-to-right), so its bits are 1.0's.
    alpha = 1.0 / length
    trs = tr.tolist()
    atr = [float("nan")] * n
    prev = float("nan")
    for i in range(n):
        if prev == prev:
            prev = alpha * trs[i] + (1 - alpha) * prev
        elif i + 1 >= length:
            prev = float(tr[i - length + 1 : i + 1].sum() / length)
        atr[i] = prev
    return np.array(atr, dtype=float)


@block(
    Entry(
        id="PIVOT",
        order=ORDER["PIVOT"],
        kind="indicator",
        category="trend",
        params=(),
        outputs=(Output("pivot", "", pane="price"), Output("r1", "r1", pane="price"), Output("s1", "s1", pane="price")),
        lookback=Lookback(candles=1),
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


# --- Wave 1 (VolatiCloud #5111) ------------------------------------------------------

# TA-Lib's classic moving averages that share a period and a source, by the
# option id a strategy stores. MAMA (matype 7) is not one: it has no period,
# and its second line (FAMA) does not fit the family's one output; it is a
# block of its own.
MA_TYPES = {
    "SMA": MA_Type.SMA,
    "EMA": MA_Type.EMA,
    "WMA": MA_Type.WMA,
    "DEMA": MA_Type.DEMA,
    "TEMA": MA_Type.TEMA,
    "TRIMA": MA_Type.TRIMA,
    "KAMA": MA_Type.KAMA,
    "T3": MA_Type.T3,
}

# How many windows of the period each type chains: DEMA smooths an EMA once
# more, TEMA twice, and Tillson's T3 is six EMAs deep.
_MA_CHAINED = {"DEMA": 2, "TEMA": 3, "T3": 6}


@block(
    Entry(
        id="MA",
        order=ORDER["MA"],
        kind="indicator",
        category="trend",
        params=(
            # Period 1 is the price itself for every type, not an average.
            period("period", 20, 2, 500),
            Param("type", "select", "SMA", options=tuple(MA_TYPES), optimisable=True),
            source(),
        ),
        outputs=(Output("ma", "", pane="price"),),
        lookback=Lookback(
            param="type",
            options=tuple((t, Lookback(stages=(("period",),) * _MA_CHAINED.get(t, 1))) for t in MA_TYPES),
        ),
        # The windows (SMA, WMA, TRIMA) have converged at their lookback.
        convergence=Lookback(
            param="type",
            options=tuple(
                (t, MA_CONVERGENCE.get(t, Lookback(stages=(("period",),) * _MA_CHAINED.get(t, 1)))) for t in MA_TYPES
            ),
        ),
        source=(
            "TA-Lib MA: simple, exponential, weighted, double and triple exponential (Mulloy), triangular, "
            "Kaufman adaptive and T3 (Tillson; volume factor 0.7)"
        ),
    )
)
def moving_average(df: pd.DataFrame, p: dict) -> pd.DataFrame:
    values = ta.MA(df[p["source"]], timeperiod=p["period"], matype=MA_TYPES[p["type"]])
    return pd.DataFrame({"ma": values}, index=df.index)


@block(
    Entry(
        id="AROON",
        order=ORDER["AROON"],
        kind="indicator",
        category="trend",
        params=(period("period", 14, 2, 200),),
        outputs=(
            Output("up", "up", range=(0, 100), levels=(30, 70)),
            Output("down", "down", range=(0, 100), levels=(30, 70)),
            Output("oscillator", "oscillator", range=(-100, 100), levels=(0,)),
        ),
        # TA-Lib reads period + 1 candles: the window and the one it is measured from.
        lookback=Lookback(stages=(("period",),), candles=1),
        source="TA-Lib AROON and AROONOSC (Chande, 1995)",
    )
)
def aroon(df: pd.DataFrame, p: dict) -> pd.DataFrame:
    a = ta.AROON(df, timeperiod=p["period"])
    return pd.DataFrame(
        {"up": a["aroonup"], "down": a["aroondown"], "oscillator": ta.AROONOSC(df, timeperiod=p["period"])},
        index=df.index,
    )


@block(
    Entry(
        id="LINREG",
        order=ORDER["LINREG"],
        kind="indicator",
        category="trend",
        params=(period("period", 14, 2, 500), source()),
        outputs=(
            Output("line", "", pane="price"),
            Output("slope", "slope", levels=(0,)),
            Output("forecast", "forecast", pane="price"),
        ),
        lookback=Lookback(stages=(("period",),)),
        source=(
            "TA-Lib LINEARREG, LINEARREG_SLOPE and TSF: the least-squares line through the last period "
            "values (the least squares moving average), its slope per candle, and its value one candle ahead"
        ),
    )
)
def linear_regression(df: pd.DataFrame, p: dict) -> pd.DataFrame:
    x, n = df[p["source"]], p["period"]
    return pd.DataFrame(
        {
            "line": ta.LINEARREG(x, timeperiod=n),
            "slope": ta.LINEARREG_SLOPE(x, timeperiod=n),
            "forecast": ta.TSF(x, timeperiod=n),
        },
        index=df.index,
    )
