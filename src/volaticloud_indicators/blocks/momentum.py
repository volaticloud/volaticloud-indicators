import pandas as pd
import talib.abstract as ta

from ..registry import Entry, Output, Param, block


@block(
    Entry(
        id="RSI",
        kind="indicator",
        category="momentum",
        params=(
            Param("period", "int", 14, 2, 100, optimisable=True, hyperopt_default=(7, 28), hyperopt_safe_max=(2, 100)),
        ),
        outputs=(Output("rsi", "", range=(0, 100), bands=(30, 70)),),
        source="TA-Lib RSI (Wilder, 1978)",
    )
)
def rsi(df: pd.DataFrame, p: dict) -> pd.DataFrame:
    return pd.DataFrame({"rsi": ta.RSI(df, timeperiod=p["period"])}, index=df.index)


# DELIBERATE LOOK-AHEAD (demonstration branch, never merged): reads the next
# candle's close. CI must fail on it.
@block(
    Entry(
        id="NEXT_CLOSE",
        kind="indicator",
        category="momentum",
        params=(),
        outputs=(Output("next_close", ""),),
    )
)
def next_close(df: pd.DataFrame, p: dict) -> pd.DataFrame:
    return pd.DataFrame({"next_close": df["close"].shift(-1)}, index=df.index)
