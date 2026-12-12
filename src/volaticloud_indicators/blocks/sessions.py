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
session_gap_free for the current session so far (VWAP_SESSION, VWAP_BANDS,
SESSION_LEVELS) and prev_session_complete for the previous session, read after
it ended (PIVOT_SESSION, SESSION_LEVELS). Each reads 1 or 0, by one rule
(_on_grid): a session is gap-free when its candles are exactly the candle grid
from the first grid point at or after the session start, stepping by the
timeframe, with none missing up to this candle (session_gap_free) or up to the
session's end (prev_session_complete). A candle counts when its high, low and
close are present. Candles offset from the session start (hourly candles at
xx:13:20) and a timeframe that does not tile the session (1w candles on a
month, 3d candles on a week) are gap-free; data that starts after a session's
first grid point leaves that session not gap-free.

The timeframe is the smallest positive spacing of the candle dates so far, so
the value at a candle never depends on a later one. The data's first candle has
no spacing yet and reads 0 even when it opens its session; from the second
candle on, a session reads 1 from its first candle when that candle is its
first grid point. session_gap_free means gap-free so far: it does not say the
session will stay so.

What these outputs cannot see: a candle a host made up for a missing one.
Freqtrade fills a missing candle between the first and last it holds with one
whose open, high, low and close are the previous close and whose volume is 0
(data/converter ohlcv_fill_up_missing_data), for backtesting and hyperopt
(history.load_data fills by default) and live (Exchange.refresh_latest_ohlcv).
That candle is priced, so it counts as present: inside Freqtrade an exchange
outage reads gap-free, and these outputs flag only missing data Freqtrade did
not fill, such as data that starts inside a session.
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
GRID = (
    "the candles (high, low and close present) being exactly the grid from the first grid point at or after "
    "the session start, stepping by the timeframe, so an offset grid or a timeframe that does not tile the "
    "session is gap-free; the timeframe is the smallest spacing of the candle dates so far, so the data's first "
    "candle reads 0; a candle a host fills in for a missing one (Freqtrade's zero-volume candle at the previous "
    "close) counts as present"
)
COMPLETE_NOW = "; session_gap_free (1.4.0) is 1 where the current session is gap-free so far, else 0, " + GRID
COMPLETE_PREV = (
    "; prev_session_complete (1.4.0) is 1 where the calendar-previous session was gap-free to its end, else 0, " + GRID
)
COMPLETE_BOTH = (
    "; session_gap_free (1.4.0) is 1 where the current session is gap-free so far, and prev_session_complete "
    "(1.4.0) 1 where the calendar-previous session was gap-free to its end, else 0, " + GRID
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
    return step.where(step > pd.Timedelta(0)).cummin().reset_index(drop=True)


def _on_grid(first, last, count, lo, hi, tf) -> np.ndarray:
    """The one rule both outputs read (#26): the priced candles of a session
    in [lo, hi), count of them from first to last, are exactly the grid of
    step tf from the first grid point at or after lo up to the last one before
    hi. The first is that first grid point when it lies within a step of lo;
    the last is the final one when hi is within a step of it; and nothing is
    missing between them when count - 1 steps span them, because tf is the
    smallest spacing of the dates, so no two candles are closer than a step.
    Missing values (no candle, no timeframe yet) read False."""
    ns = [
        pd.to_datetime(pd.Series(x).reset_index(drop=True)).to_numpy("datetime64[ns]").astype("int64")
        for x in (first, last, lo, hi)
    ]
    first, last, lo, hi = ns
    step = pd.Series(tf).reset_index(drop=True).to_numpy("timedelta64[ns]").astype("int64")
    n = pd.Series(count).reset_index(drop=True).to_numpy(dtype=float)
    nat = np.iinfo(np.int64).min
    known = (first != nat) & (last != nat) & (lo != nat) & (hi != nat) & (step != nat) & (n >= 1)
    with np.errstate(invalid="ignore"):
        span = np.where(known, (np.nan_to_num(n, nan=1).astype("int64") - 1) * step, 0)
    return known & (first - lo < step) & (hi - last <= step) & (last - first == span)


def _priced(df: pd.DataFrame) -> pd.Series:
    return df[["high", "low", "close"]].notna().all(axis=1)


def session_gap_free(df: pd.DataFrame, anchor: str) -> pd.Series:
    """1 where the current session's priced candles, through this one, are
    exactly the grid this candle sits on, from its first point at or after the
    session start; else 0 (#26)."""
    start, _ = sessions(df, anchor)
    if len(start) == 0:
        return pd.Series(dtype=float, index=df.index)
    date = pd.to_datetime(df["date"], utc=True).dt.tz_convert(None)
    priced = _priced(df)
    counted = date.where(priced)
    tf = _timeframe_so_far(df)
    ok = _on_grid(
        first=counted.groupby(start).cummin(),
        # The last priced candle so far: this one when it is priced, and only then
        # is the session's grid reached up to this candle.
        last=counted.groupby(start).cummax(),
        count=priced.astype(int).groupby(start).cumsum(),
        lo=start,
        hi=date + tf.to_numpy(),
        tf=tf,
    )
    return pd.Series(ok.astype(float), index=df.index)


def previous_session_complete(df: pd.DataFrame, anchor: str) -> pd.Series:
    """1 where the calendar-previous session's priced candles were exactly the
    grid its first one sits on, from its first point at or after the session
    start to its last before the session's end; else 0 (#26). The same rule as
    session_gap_free, read at the session's end, each candle measuring with
    the timeframe known at it."""
    start, _ = sessions(df, anchor)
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
        }
    )
    # Each candle's calendar-previous session; a session the data lacks has no row.
    prev_of = pd.Series(previous_start(per.index, anchor), index=per.index)
    prev_start = pd.Series(prev_of.reindex(start.to_numpy()).to_numpy())
    rows = per.reindex(prev_start.to_numpy())
    ok = _on_grid(
        first=rows["first"],
        last=rows["last"],
        count=rows["count"],
        lo=prev_start,
        hi=start,
        tf=_timeframe_so_far(df),
    )
    return pd.Series(ok.astype(float), index=df.index)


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
            Output("session_gap_free", "session_gap_free", range=(0, 1)),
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
        {"vwap": value.to_numpy(dtype=float), "session_gap_free": session_gap_free(df, p["anchor"]).to_numpy()},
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
            Output("session_gap_free", "session_gap_free", range=(0, 1)),
            Output("prev_session_complete", "prev_session_complete", range=(0, 1)),
        ),
        # The previous session whole, and the current one begun.
        warmup=SessionWarmup(sessions=2),
        source=(
            "Session levels of the UTC day, week (Monday) or month: the current session's open and its high and "
            "low so far (through this candle), and the previous complete session's high, low and close; "
            "missing for a session the data does not hold from its start" + WHOLE + COMPLETE_BOTH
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
    levels["session_gap_free"] = session_gap_free(df, p["anchor"]).to_numpy()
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
            Output("session_gap_free", "session_gap_free", range=(0, 1)),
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
            "session_gap_free": session_gap_free(df, p["anchor"]).to_numpy(),
        },
        index=df.index,
    )
