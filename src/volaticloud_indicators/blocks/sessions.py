"""Session-anchored building blocks: VWAP and Pivot points (VolatiCloud #5110),
VWAP bands and session levels (#5117).

The anchor is a calendar session, not a user-chosen candle: research/21's
Wave 2 rows 2 and 3 ("anchored / session VWAP with sigma bands (day/week/month
anchor)", "previous day/week high/low/open/close"; Gainium and TradingView
offer both) are the demand.

A session is the UTC day, week (from Monday) or month a candle opens in. A
block reads only the candles of the current session and of sessions already
over, so it never uses a future candle. A session the data starts inside is
only partly known: what it would give is missing (NaN), never wrong.

A session is whole once its first candle is in the data, unless the data
starts inside it. Candles missing inside a session (an exchange outage, a
delisting pause) are not detected: a block computes over the candles that are
there, so a VWAP accumulates without them and a pivot takes the high, low and
close of the candles present. A session missing entirely is a missing session:
what reads it as the previous one is missing. tests/test_session_gaps.py pins
this; folding interior gaps into those values would change published values, so
it waits for 2.0 (#6).

From 1.4.0 each block also says whether the session it reads is gap-free
(#26), in outputs added beside the frozen ones, which do not move:
session_complete for the current session up to this candle (VWAP_SESSION,
VWAP_BANDS, SESSION_LEVELS) and prev_session_complete for the previous session
whole (PIVOT_SESSION, SESSION_LEVELS). Each reads 1 or 0. A candle counts when
its high, low and close are present. The timeframe is the smallest positive
spacing of the candle dates so far, so the first candle, with no spacing yet,
reads 0, and the value at a candle never depends on a later one. A session is
complete when it holds a candle at every timeframe step from its start (through
this candle, or to its end for the previous one), and the data did not start
inside it.
"""

import numpy as np
import pandas as pd

from ..errors import BuildingBlockError
from ..registry import Entry, Output, Param, SessionWarmup, block
from ._order import ORDER
from ._params import factor

ANCHORS = ("day", "week", "month")

# What every session block's source says a whole session is (#6).
WHOLE = (
    "; a session is whole once its first candle is in the data, unless the data starts inside it, and "
    "candles missing inside a session are not detected: it reads the candles that are there"
)


def anchor(default: str = "day") -> Param:
    """The session a block restarts with."""
    return Param("anchor", "select", default, options=ANCHORS)


# What the completeness outputs read (#26), appended to each block's source.
COMPLETE_NOW = (
    "; session_complete (1.4.0) is 1 where the session holds a priced candle (high, low and close present) "
    "at every timeframe step from its start through this candle and the data did not start inside it, else 0, "
    "the timeframe being the smallest spacing of the candle dates so far"
)
COMPLETE_PREV = (
    "; prev_session_complete (1.4.0) is 1 where the calendar-previous session held a priced candle (high, low "
    "and close present) at every timeframe step from its start to its end and the data did not start inside "
    "it, else 0, the timeframe being the smallest spacing of the candle dates so far"
)


def previous_start(start: pd.DatetimeIndex, anchor: str) -> pd.DatetimeIndex:
    """The start of the calendar session before each session start."""
    if anchor == "month":
        return pd.DatetimeIndex([s - pd.DateOffset(months=1) for s in start])
    return start - pd.Timedelta(days=7 if anchor == "week" else 1)


def sessions(df: pd.DataFrame, anchor: str) -> tuple[pd.Series, pd.Series]:
    """Each candle's session start, and whether the data holds that session
    from its start. Only that is checked: a session with candles missing
    inside it counts as whole (see the module docstring)."""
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


def _timeframe_so_far(df: pd.DataFrame) -> pd.Series:
    """The smallest positive spacing of the candle dates up to each candle
    (NaT before there is one): the timeframe as far as the data shows it, never
    read from a later candle."""
    date = pd.to_datetime(df["date"], utc=True)
    step = date.diff()
    return step.where(step > pd.Timedelta(0)).cummin()


def _priced(df: pd.DataFrame) -> pd.Series:
    return df[["high", "low", "close"]].notna().all(axis=1)


def session_complete(df: pd.DataFrame, anchor: str) -> pd.Series:
    """1 where the current session holds a priced candle at every timeframe
    step from its start through this candle, and the data did not start inside
    it; else 0 (#26)."""
    start, whole = sessions(df, anchor)
    if len(start) == 0:
        return pd.Series(dtype=float, index=df.index)
    date = pd.to_datetime(df["date"], utc=True).dt.tz_convert(None)
    tf = _timeframe_so_far(df)
    priced = _priced(df)
    observed = priced.astype(int).groupby(start).cumsum()
    elapsed = date - start
    # Steps from the session start to this candle, this one included.
    expected = np.floor(elapsed / tf) + 1
    # A candle missing earlier in the session leaves observed short of
    # expected for the rest of it.
    ok = whole & priced & (observed.astype(float) == expected)
    return ok.astype(float)


def previous_session_complete(df: pd.DataFrame, anchor: str) -> pd.Series:
    """1 where the calendar-previous session held a priced candle at every
    timeframe step from its start to its end, and the data did not start
    inside it; else 0 (#26). Each candle measures with the timeframe known at
    it."""
    start, whole = sessions(df, anchor)
    if len(start) == 0:
        return pd.Series(dtype=float, index=df.index)
    date = pd.to_datetime(df["date"], utc=True).dt.tz_convert(None)
    priced = _priced(df)
    counted = date.where(priced)
    per = pd.DataFrame(
        {
            "count": priced.astype(int).groupby(start).sum(),
            "first": counted.groupby(start).min(),
            "last": counted.groupby(start).max(),
            "whole": whole.groupby(start).all(),
        }
    )
    per["end"] = _next_start(per.index, anchor)
    prev = per.shift(1)
    calendar_previous = pd.Series(
        per.index.to_series().shift(1).to_numpy() == previous_start(per.index, anchor), index=per.index
    )
    prev_start = pd.Series(per.index.to_series().shift(1).to_numpy(), index=per.index)
    rows = prev.reindex(start.to_numpy())
    rows.index = df.index
    p_start = prev_start.reindex(start.to_numpy())
    p_start.index = df.index
    p_cal = calendar_previous.reindex(start.to_numpy())
    p_cal.index = df.index
    tf = _timeframe_so_far(df)
    # No gap from the session start through its last priced candle ...
    steps = np.floor((rows["last"] - p_start) / tf) + 1
    gap_free = rows["count"].astype(float) == steps
    # ... at its start (its first priced candle opens it) and at its end (the
    # last one is the final step before the session after it).
    opens = rows["first"] == p_start
    closes = rows["last"] + tf >= rows["end"]
    ok = p_cal.fillna(False).astype(bool) & (rows["whole"] == True) & opens & gap_free & closes  # noqa: E712
    return ok.astype(float)


def _next_start(start: pd.DatetimeIndex, anchor: str) -> pd.Series:
    """The start of the calendar session after each session start."""
    if anchor == "month":
        nxt = [s + pd.DateOffset(months=1) for s in start]
    else:
        nxt = start + pd.Timedelta(days=7 if anchor == "week" else 1)
    return pd.Series(pd.DatetimeIndex(nxt), index=start)


@block(
    Entry(
        id="VWAP_SESSION",
        order=ORDER["VWAP_SESSION"],
        kind="indicator",
        category="volume",
        params=(anchor(),),
        outputs=(
            Output("vwap", "", pane="price"),
            Output("session_complete", "session_complete", range=(0, 1)),
        ),
        # The current session, from its start.
        warmup=SessionWarmup(sessions=1),
        source=(
            "Volume-weighted average of the typical price (high + low + close) / 3, "
            "restarting at each UTC day, week (Monday) or month" + WHOLE + COMPLETE_NOW
        ),
    )
)
def vwap_session(df: pd.DataFrame, p: dict) -> pd.DataFrame:
    start, complete = sessions(df, p["anchor"])
    typical = (df["high"] + df["low"] + df["close"]) / 3
    # A candle without a price adds neither price nor volume, and has no VWAP.
    priced = typical.notna()
    volume = df["volume"].where(priced & df["volume"].notna(), 0.0)
    pv = (typical.where(priced, 0.0) * volume).groupby(start).cumsum()
    v = volume.groupby(start).cumsum()
    value = (pv / v.where(v > 0)).where(complete & priced)
    return pd.DataFrame(
        {"vwap": value.to_numpy(dtype=float), "session_complete": session_complete(df, p["anchor"]).to_numpy()},
        index=df.index,
    )


def previous_session(df: pd.DataFrame, anchor: str) -> tuple[pd.DataFrame, pd.Series]:
    """Each session's calendar-previous session's high, low and close, one row
    per session (NaN unless the data holds that session whole: never an older
    session standing in for it), and each candle's session key."""
    start, complete = sessions(df, anchor)
    priced = df[["high", "low", "close"]].notna().all(axis=1)
    per = pd.DataFrame(
        {
            "high": df["high"].groupby(start).max(),
            "low": df["low"].groupby(start).min(),
            "close": df["close"].groupby(start).last(),
            "complete": (complete & priced).groupby(start).all(),
        }
    )
    prev = per.shift(1)
    calendar_previous = pd.Series(
        per.index.to_series().shift(1).to_numpy() == previous_start(per.index, anchor), index=per.index
    )
    prev.loc[~(calendar_previous & (prev["complete"] == True)), ["high", "low", "close"]] = float("nan")  # noqa: E712
    return prev[["high", "low", "close"]], start


def per_candle(per_session: pd.DataFrame, keys: pd.Series, index) -> pd.DataFrame:
    """Session rows spread over the candles of each session."""
    out = per_session.reindex(keys.to_numpy())
    out.index = index
    return out.astype(float)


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
            Output("prev_session_complete", "prev_session_complete", range=(0, 1)),
        ),
        # The previous session whole, and the current one begun.
        warmup=SessionWarmup(sessions=2),
        source=(
            "Classic floor-trader pivot points of the previous complete UTC day, week (Monday) or "
            "month: P = (H + L + C) / 3, R1 = 2P - L, S1 = 2P - H, R2 = P + (H - L), "
            "S2 = P - (H - L), R3 = H + 2(P - L), S3 = L - 2(H - P); missing when that session is not in "
            "the data whole" + WHOLE + COMPLETE_PREV
        ),
    )
)
def pivot_session(df: pd.DataFrame, p: dict) -> pd.DataFrame:
    prev, keys = previous_session(df, p["anchor"])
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
    out = per_candle(levels, keys, df.index)
    out["prev_session_complete"] = previous_session_complete(df, p["anchor"]).to_numpy()
    return out


@block(
    Entry(
        id="SESSION_LEVELS",
        order=ORDER["SESSION_LEVELS"],
        kind="indicator",
        category="trend",
        params=(anchor(),),
        outputs=(
            Output("open", "open", pane="price"),
            Output("high", "high", pane="price"),
            Output("low", "low", pane="price"),
            Output("prev_high", "prev_high", pane="price"),
            Output("prev_low", "prev_low", pane="price"),
            Output("prev_close", "prev_close", pane="price"),
            Output("session_complete", "session_complete", range=(0, 1)),
            Output("prev_session_complete", "prev_session_complete", range=(0, 1)),
        ),
        # The previous session whole, and the current one begun.
        warmup=SessionWarmup(sessions=2),
        source=(
            "Session levels of the UTC day, week (Monday) or month: the current session's open and its high and "
            "low so far (through this candle), and the previous complete session's high, low and close; "
            "missing for a session the data does not hold from its start" + WHOLE + COMPLETE_NOW + COMPLETE_PREV
        ),
    )
)
def session_levels(df: pd.DataFrame, p: dict) -> pd.DataFrame:
    prev, keys = previous_session(df, p["anchor"])
    _, complete = sessions(df, p["anchor"])
    out = per_candle(prev, keys, df.index).rename(
        columns={"high": "prev_high", "low": "prev_low", "close": "prev_close"}
    )
    current = pd.DataFrame(
        {
            "open": df["open"].groupby(keys).transform("first"),
            "high": df["high"].groupby(keys).cummax(),
            "low": df["low"].groupby(keys).cummin(),
        },
        index=df.index,
    ).where(complete, float("nan"))
    levels = pd.concat([current, out], axis=1)[["open", "high", "low", "prev_high", "prev_low", "prev_close"]].astype(
        float
    )
    levels["session_complete"] = session_complete(df, p["anchor"]).to_numpy()
    levels["prev_session_complete"] = previous_session_complete(df, p["anchor"]).to_numpy()
    return levels


@block(
    Entry(
        id="VWAP_BANDS",
        order=ORDER["VWAP_BANDS"],
        kind="indicator",
        category="volume",
        params=(anchor(), factor("multiplier", 2.0, 0.1, 5.0, decimals=1)),
        outputs=(
            Output("vwap", "", pane="price"),
            Output("upper", "upper", pane="price"),
            Output("lower", "lower", pane="price"),
            Output("session_complete", "session_complete", range=(0, 1)),
        ),
        warmup=SessionWarmup(sessions=1),
        source=(
            "VWAP_SESSION with bands at multiplier volume-weighted standard deviations of the typical price "
            "from the session start: sigma^2 = sum(v * tp^2) / sum(v) - vwap^2" + WHOLE + COMPLETE_NOW
        ),
    )
)
def vwap_bands(df: pd.DataFrame, p: dict) -> pd.DataFrame:
    start, complete = sessions(df, p["anchor"])
    typical = (df["high"] + df["low"] + df["close"]) / 3
    priced = typical.notna()
    volume = df["volume"].where(priced & df["volume"].notna(), 0.0)
    tp = typical.where(priced, 0.0)
    v = volume.groupby(start).cumsum().where(lambda s: s > 0)
    vwap = (tp * volume).groupby(start).cumsum() / v
    # The variance from deviations off the session's first price, known from
    # its first candle: squaring prices near 30000 directly would cancel away
    # the digits that matter.
    x = tp - tp.groupby(start).transform("first")
    mean_x = (x * volume).groupby(start).cumsum() / v
    variance = (x * x * volume).groupby(start).cumsum() / v - mean_x * mean_x
    # Rounding can leave a tiny negative where every price is the same.
    sd = variance.clip(lower=0) ** 0.5
    keep = complete & priced
    band = p["multiplier"] * sd
    return pd.DataFrame(
        {
            "vwap": vwap.where(keep).to_numpy(dtype=float),
            "upper": (vwap + band).where(keep).to_numpy(dtype=float),
            "lower": (vwap - band).where(keep).to_numpy(dtype=float),
            "session_complete": session_complete(df, p["anchor"]).to_numpy(),
        },
        index=df.index,
    )
