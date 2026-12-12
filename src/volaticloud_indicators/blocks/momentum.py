"""Momentum building blocks (see trend.py for how they are held to their contract)."""

import pandas as pd
import talib
import talib.abstract as ta
from talib import MA_Type

from ..registry import Entry, Lookback, Output, block
from ._order import ORDER
from ._params import period


@block(
    Entry(
        id="RSI",
        order=ORDER["RSI"],
        kind="indicator",
        category="momentum",
        params=(period("period", 14, 2, 100),),
        outputs=(Output("rsi", "", range=(0, 100), levels=(30, 70)),),
        lookback=Lookback(stages=(("period",),)),
        convergence=Lookback(stages=(("period",),), scales=((17,),)),
        source="TA-Lib RSI (Wilder, 1978)",
    )
)
def rsi(df: pd.DataFrame, p: dict) -> pd.DataFrame:
    return pd.DataFrame({"rsi": ta.RSI(df, timeperiod=p["period"])}, index=df.index)


@block(
    Entry(
        id="STOCH",
        order=ORDER["STOCH"],
        kind="indicator",
        category="momentum",
        params=(period("k", 14, 1, 100), period("d", 3, 1, 50), period("smooth", 3, 1, 50)),
        outputs=(
            Output("k", "k", range=(0, 100), levels=(20, 80)),
            Output("d", "d", range=(0, 100), levels=(20, 80)),
        ),
        lookback=Lookback(stages=(("k",), ("smooth",), ("d",))),
        source="TA-Lib STOCH, slow %K and %D with simple moving averages (Lane)",
    )
)
def stoch(df: pd.DataFrame, p: dict) -> pd.DataFrame:
    s = ta.STOCH(
        df,
        fastk_period=p["k"],
        slowk_period=p["smooth"],
        slowk_matype=0,
        slowd_period=p["d"],
        slowd_matype=0,
    )
    return pd.DataFrame({"k": s["slowk"], "d": s["slowd"]}, index=df.index)


@block(
    Entry(
        id="STOCH_RSI",
        order=ORDER["STOCH_RSI"],
        kind="indicator",
        category="momentum",
        params=(period("period", 14, 2, 100), period("k", 3, 1, 50), period("d", 3, 1, 50)),
        outputs=(
            Output("k", "k", range=(0, 100), levels=(20, 80)),
            Output("d", "d", range=(0, 100), levels=(20, 80)),
        ),
        lookback=Lookback(stages=(("period",), ("k",), ("d",))),
        convergence=Lookback(stages=(("period",), ("k",), ("d",)), scales=((22,), (1,), (1,))),
        source="TA-Lib STOCHRSI (Chande and Kroll)",
    )
)
def stoch_rsi(df: pd.DataFrame, p: dict) -> pd.DataFrame:
    """Stochastic of RSI: where RSI sits in its range over the last k candles.

    When RSI does not move over those k candles (price flat long enough), the
    range is zero and %K is 0 on Freqtrade 2026.11 (TA-Lib 0.8). On 2025.10
    (TA-Lib 0.6) RSI wobbled in its last bit on a flat stretch, so %K read
    that noise and came out 0 or 100 seemingly at random. The 2026.11 value
    is the published one; see CHANGELOG.md.
    """
    s = ta.STOCHRSI(df, timeperiod=p["period"], fastk_period=p["k"], fastd_period=p["d"], fastd_matype=0)
    return pd.DataFrame({"k": s["fastk"], "d": s["fastd"]}, index=df.index)


def _single(block_id: str, fn, default: int, lo: int, hi: int, name: str, **output):
    key = block_id.lower()

    @block(
        Entry(
            id=block_id,
            order=ORDER[block_id],
            kind="indicator",
            category="momentum",
            params=(period("period", default, lo, hi),),
            outputs=(Output(key, "", **output),),
            lookback=Lookback(stages=(("period",),)),
            source=f"TA-Lib {block_id} ({name})",
        )
    )
    def compute(df: pd.DataFrame, p: dict) -> pd.DataFrame:
        return pd.DataFrame({key: fn(df, timeperiod=p["period"])}, index=df.index)

    return compute


cci = _single("CCI", ta.CCI, 20, 2, 200, "commodity channel index, Lambert", levels=(-100, 100))
willr = _single("WILLR", ta.WILLR, 14, 2, 100, "Williams %R", range=(-100, 0), levels=(-80, -20))
mom = _single("MOM", ta.MOM, 10, 1, 100, "momentum", levels=(0,))
roc = _single("ROC", ta.ROC, 10, 1, 100, "rate of change, percent", levels=(0,))


# --- Wave 1 (VolatiCloud #5112) ------------------------------------------------------


@block(
    Entry(
        id="ULTOSC",
        order=ORDER["ULTOSC"],
        kind="indicator",
        category="momentum",
        # 2 and up: at 1 TA-Lib reads a previous close the first candle does not
        # have, and what it reads there differs between x86 and arm.
        params=(period("fast", 7, 2, 100), period("medium", 14, 2, 100), period("slow", 28, 2, 200)),
        outputs=(Output("ultosc", "", range=(0, 100), levels=(30, 70)),),
        # The windows run side by side, after the one candle a true range
        # reads before it.
        # The windows mean their order (#5204): the host refuses a value out of it.
        ordered=(("fast", "medium", "slow"),),
        lookback=Lookback(stages=(("fast", "medium", "slow"),), candles=1),
        source=(
            "TA-Lib ULTOSC (Larry Williams' Ultimate Oscillator, 1985); TA-Lib sorts the three windows, "
            "so the shortest is weighted 4 and the longest 1 whatever order they are given in"
        ),
    )
)
def ultimate_oscillator(df: pd.DataFrame, p: dict) -> pd.DataFrame:
    u = ta.ULTOSC(df, timeperiod1=p["fast"], timeperiod2=p["medium"], timeperiod3=p["slow"])
    return pd.DataFrame({"ultosc": u}, index=df.index)


@block(
    Entry(
        id="PPO",
        order=ORDER["PPO"],
        kind="indicator",
        category="momentum",
        params=(period("fast", 12, 2, 100), period("slow", 26, 2, 200), period("signal", 9, 2, 50)),
        outputs=(
            Output("ppo", "", levels=(0,)),
            Output("signal", "signal"),
            Output("histogram", "histogram", levels=(0,)),
        ),
        # The windows mean their order (#5204): the host refuses a value out of it.
        ordered=(("fast", "slow"),),
        lookback=Lookback(stages=(("fast", "slow"), ("signal",))),
        # PPO is MACD over EMAs, as a percentage: it settles like MACD
        # (measured, tests/test_convergence.py), its signal stage at 8 (still
        # about 20% over the worst measured, where 10 would declare more than
        # twice what a signal-dominant setting needs).
        convergence=Lookback(stages=(("fast", "slow"), ("signal",)), scales=((13, 13), (8,))),
        source=(
            "TA-Lib PPO over exponential averages, with an EMA signal line and histogram: Appel's MACD "
            "as a percentage of the slow average, as StockCharts defines it. TA-Lib takes the shorter "
            "period as the fast one whatever order they are given in"
        ),
    )
)
def percentage_price_oscillator(df: pd.DataFrame, p: dict) -> pd.DataFrame:
    ppo = ta.PPO(df, fastperiod=p["fast"], slowperiod=p["slow"], matype=MA_Type.EMA)
    signal = talib.EMA(ppo.to_numpy(dtype=float), timeperiod=p["signal"])
    return pd.DataFrame({"ppo": ppo, "signal": signal, "histogram": ppo - signal}, index=df.index)


@block(
    Entry(
        id="CMO",
        order=ORDER["CMO"],
        kind="indicator",
        category="momentum",
        params=(period("period", 14, 2, 100),),
        outputs=(Output("cmo", "", range=(-100, 100), levels=(-50, 50)),),
        lookback=Lookback(stages=(("period",),), candles=1),
        source=(
            "Chande Momentum Oscillator from Chande and Kroll, The New Technical Trader (1994): "
            "100 * (gains - losses) / (gains + losses), summed over the period; 0 where price did not "
            "move. Not TA-Lib's CMO, which smooths as RSI does (2 * RSI - 100)"
        ),
    )
)
def chande_momentum(df: pd.DataFrame, p: dict) -> pd.DataFrame:
    n = p["period"]
    change = df["close"].astype(float).diff()
    gains = change.clip(lower=0).rolling(n).sum()
    losses = (-change).clip(lower=0).rolling(n).sum()
    total = gains + losses
    # 0 where price did not move; before the window is full, still no value
    # (NaN != 0, so where() keeps it).
    cmo = (100 * (gains - losses) / total.where(total != 0)).where(total != 0, 0.0)
    return pd.DataFrame({"cmo": cmo}, index=df.index)


@block(
    Entry(
        id="TRIX",
        order=ORDER["TRIX"],
        kind="indicator",
        category="momentum",
        params=(period("period", 15, 2, 100),),
        outputs=(Output("trix", "", levels=(0,)),),
        lookback=Lookback(stages=(("period",),) * 3, candles=1),
        # Three chained EMAs of the period: measured up to about 12 periods,
        # declared with about 20% headroom.
        convergence=Lookback(stages=(("period",),) * 3, scales=((5,), (5,), (5,)), candles=1),
        source="TA-Lib TRIX (Hutson): the one-candle percent change of a triple exponential average",
    )
)
def trix(df: pd.DataFrame, p: dict) -> pd.DataFrame:
    return pd.DataFrame({"trix": ta.TRIX(df, timeperiod=p["period"])}, index=df.index)
