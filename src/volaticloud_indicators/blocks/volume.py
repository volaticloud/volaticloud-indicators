"""Volume building blocks (see trend.py for how they are held to their contract)."""

import numpy as np
import pandas as pd
import talib.abstract as ta

from ..registry import Entry, Lookback, Output, block
from ._order import ORDER
from ._params import period


@block(
    Entry(
        id="OBV",
        order=ORDER["OBV"],
        kind="indicator",
        category="volume",
        params=(),
        outputs=(Output("obv", ""),),
        lookback=Lookback(),
        cumulative=True,
        source="TA-Lib OBV (Granville's on-balance volume)",
    )
)
def obv(df: pd.DataFrame, p: dict) -> pd.DataFrame:
    return pd.DataFrame({"obv": ta.OBV(df)}, index=df.index)


@block(
    Entry(
        id="MFI",
        order=ORDER["MFI"],
        kind="indicator",
        category="volume",
        params=(period("period", 14, 2, 100),),
        outputs=(Output("mfi", "", range=(0, 100), levels=(20, 80)),),
        lookback=Lookback(stages=(("period",),)),
        source="TA-Lib MFI (money flow index)",
    )
)
def mfi(df: pd.DataFrame, p: dict) -> pd.DataFrame:
    return pd.DataFrame({"mfi": ta.MFI(df, timeperiod=p["period"])}, index=df.index)


# The rolling window the legacy VWAP block used; it has no parameter.
VWAP_WINDOW = 200


@block(
    Entry(
        id="VWAP",
        order=ORDER["VWAP"],
        kind="indicator",
        category="volume",
        params=(),
        outputs=(Output("vwap", "", pane="price"),),
        lookback=Lookback(candles=VWAP_WINDOW - 1),
        source=(
            "Rolling volume-weighted average of the typical price (high + low + close) / 3 over "
            f"{VWAP_WINDOW} candles; not anchored to a session"
        ),
        # Frozen (ADR-0135): strategies that use it keep this rolling VWAP.
        legacy=True,
        replaced_by="VWAP_SESSION",
    )
)
def vwap(df: pd.DataFrame, p: dict) -> pd.DataFrame:
    typical = (df["high"] + df["low"] + df["close"]) / 3
    volume = df["volume"]
    value = (volume * typical).rolling(VWAP_WINDOW).sum() / volume.rolling(VWAP_WINDOW).sum()
    # As qtpylib.rolling_vwap, which the legacy block called: a window with no
    # volume divides by zero, and the last VWAP carries forward through it.
    # The forward fill only reads earlier candles.
    value = value.replace([np.inf, -np.inf], np.nan).ffill()
    return pd.DataFrame({"vwap": value}, index=df.index)


@block(
    Entry(
        id="CMF",
        order=ORDER["CMF"],
        kind="indicator",
        category="volume",
        params=(period("period", 20, 1, 100),),
        outputs=(Output("cmf", "", range=(-1, 1), levels=(0,)),),
        lookback=Lookback(stages=(("period",),)),
        source="Chaikin money flow: money-flow volume summed over the period, divided by volume summed",
    )
)
def cmf(df: pd.DataFrame, p: dict) -> pd.DataFrame:
    high, low, close, volume = df["high"], df["low"], df["close"], df["volume"]
    mfv = ((close - low) - (high - close)) / (high - low) * volume
    n = p["period"]
    return pd.DataFrame({"cmf": mfv.rolling(n).sum() / volume.rolling(n).sum()}, index=df.index)


@block(
    Entry(
        id="AD",
        order=ORDER["AD"],
        kind="indicator",
        category="volume",
        params=(),
        outputs=(Output("ad", ""),),
        lookback=Lookback(),
        cumulative=True,
        source="TA-Lib AD (Chaikin accumulation/distribution line)",
    )
)
def ad(df: pd.DataFrame, p: dict) -> pd.DataFrame:
    return pd.DataFrame({"ad": ta.AD(df)}, index=df.index)


# --- Wave 1 (VolatiCloud #5113) ------------------------------------------------------


@block(
    Entry(
        id="ADOSC",
        order=ORDER["ADOSC"],
        kind="indicator",
        category="volume",
        params=(period("fast", 3, 2, 50), period("slow", 10, 2, 100)),
        outputs=(Output("adosc", "", levels=(0,)),),
        # The windows mean their order (#5204): the host refuses a value out of it.
        ordered=(("fast", "slow"),),
        lookback=Lookback(stages=(("fast", "slow"),)),
        # The difference of two EMAs of A/D: the running total's offset cancels,
        # the EMAs' start does not (measured up to about 9.2 periods of the
        # slower), declared with about 20% headroom.
        convergence=Lookback(stages=(("fast", "slow"),), scales=((11, 11),)),
        source=(
            "TA-Lib ADOSC (Chaikin oscillator): the fast minus the slow EMA of the accumulation/"
            "distribution line, each seeded with the line's first value. The shorter period is the fast "
            "one whatever order they are given in: TA-Lib subtracts as given, so a swap would flip the sign"
        ),
    )
)
def chaikin_oscillator(df: pd.DataFrame, p: dict) -> pd.DataFrame:
    # Hyperopt samples fast and slow from overlapping ranges; ordered here so
    # a sample with fast > slow never computes the oscillator upside down.
    fast, slow = sorted((p["fast"], p["slow"]))
    return pd.DataFrame({"adosc": ta.ADOSC(df, fastperiod=fast, slowperiod=slow)}, index=df.index)
