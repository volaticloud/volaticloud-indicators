"""Session-anchored building blocks: VWAP and Pivot points (VolatiCloud #5110).

A session is the UTC day, week (from Monday) or month a candle opens in. A
block reads only the candles of the current session and of sessions already
over, so it never uses a future candle. A session the data starts inside is
only partly known: what it would give is missing (NaN), never wrong.
"""

import pandas as pd

from ..errors import BuildingBlockError
from ..registry import Entry, Output, Param, block
from ._order import ORDER

ANCHORS = ("day", "week", "month")


def anchor(default: str = "day") -> Param:
    """The session a block restarts with."""
    return Param("anchor", "select", default, options=ANCHORS)


def sessions(df: pd.DataFrame, anchor: str) -> tuple[pd.Series, pd.Series]:
    """Each candle's session start, and whether the data holds that session
    from its start."""
    if "date" not in df.columns:
        raise BuildingBlockError("a session block needs the candles' date column")
    date = pd.to_datetime(df["date"], utc=True)
    day = date.dt.normalize()
    if anchor == "week":
        start = day - pd.to_timedelta(date.dt.day_of_week, unit="D")
    elif anchor == "month":
        start = day - pd.to_timedelta(date.dt.day - 1, unit="D")
    else:
        start = day
    if len(start) == 0:
        return start, pd.Series(dtype=bool, index=df.index)
    # Only the first session can have begun before the data.
    first = start.iloc[0]
    complete = ~((start == first) & (date.iloc[0] > first))
    # Group keys as naive UTC timestamps, aligned with the candles.
    return start.dt.tz_convert(None), complete


@block(
    Entry(
        id="VWAP_SESSION",
        order=ORDER["VWAP_SESSION"],
        kind="indicator",
        category="volume",
        params=(anchor(),),
        outputs=(Output("vwap", "", pane="price"),),
        source=(
            "Volume-weighted average of the typical price (high + low + close) / 3, "
            "restarting at each UTC day, week (Monday) or month"
        ),
    )
)
def vwap_session(df: pd.DataFrame, p: dict) -> pd.DataFrame:
    start, complete = sessions(df, p["anchor"])
    typical = (df["high"] + df["low"] + df["close"]) / 3
    volume = df["volume"]
    pv = (typical * volume).groupby(start).cumsum()
    v = volume.groupby(start).cumsum()
    value = (pv / v.where(v > 0)).where(complete)
    return pd.DataFrame({"vwap": value.to_numpy(dtype=float)}, index=df.index)


@block(
    Entry(
        id="PIVOT_SESSION",
        order=ORDER["PIVOT_SESSION"],
        kind="indicator",
        category="trend",
        params=(anchor(),),
        outputs=(
            Output("pivot", "", pane="price"),
            Output("r1", "r1", pane="price"),
            Output("s1", "s1", pane="price"),
            Output("r2", "r2", pane="price"),
            Output("s2", "s2", pane="price"),
            Output("r3", "r3", pane="price"),
            Output("s3", "s3", pane="price"),
        ),
        source=(
            "Classic floor-trader pivot points of the previous complete UTC day, week (Monday) or "
            "month: P = (H + L + C) / 3, R1 = 2P - L, S1 = 2P - H, R2 = P + (H - L), "
            "S2 = P - (H - L), R3 = H + 2(P - L), S3 = L - 2(H - P)"
        ),
    )
)
def pivot_session(df: pd.DataFrame, p: dict) -> pd.DataFrame:
    start, complete = sessions(df, p["anchor"])
    keys = start
    per = pd.DataFrame(
        {
            "high": df["high"].groupby(keys).max(),
            "low": df["low"].groupby(keys).min(),
            "close": df["close"].groupby(keys).last(),
            "complete": complete.groupby(keys).all(),
        }
    )
    # Each session reads the one before it, and only when that one is whole.
    prev = per.shift(1)
    prev.loc[prev["complete"] != True, ["high", "low", "close"]] = float("nan")  # noqa: E712
    h, low, c = prev["high"], prev["low"], prev["close"]
    pp = (h + low + c) / 3
    levels = pd.DataFrame(
        {
            "pivot": pp,
            "r1": 2 * pp - low,
            "s1": 2 * pp - h,
            "r2": pp + (h - low),
            "s2": pp - (h - low),
            "r3": h + 2 * (pp - low),
            "s3": low - 2 * (h - pp),
        }
    )
    out = levels.reindex(keys.to_numpy())
    out.index = df.index
    return out.astype(float)
