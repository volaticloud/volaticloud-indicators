"""session_gap_free and prev_session_complete (#26, 1.4.0).

Under 1.x a session with candles missing inside it counts as whole, and its
frozen values are computed over the candles that are there
(tests/test_session_gaps.py). 1.4.0 adds outputs that say whether the session
a block reads is gap-free, so a strategy can gate on it, and moves no
published value. Both read one rule: a session is gap-free when its priced
candles (high, low and close present) are exactly the candle grid from the
first grid point at or after the session start, stepping by the timeframe:

- session_gap_free (VWAP_SESSION, VWAP_BANDS, SESSION_LEVELS): the current
  session, up to and including this candle, on the grid this candle sits on;
- prev_session_complete (PIVOT_SESSION, SESSION_LEVELS): the
  calendar-previous session, up to its end, on the grid its own first candle
  sits on.

An offset grid (candles at xx:13:20) or a timeframe that does not tile the
session (1w candles on a month, 3d candles on a week) is gap-free. The
timeframe is the smallest positive spacing of the candle dates so far, so the
data's first candle reads 0. Expectations are computed here by brute force
from the candles, candle by candle, by building the grid and comparing sets,
never read from the package.
"""

import numpy as np
import pandas as pd
import pytest
from candles import load_candles

import volaticloud_indicators as vci

ANCHORS = ("day", "week", "month")
NOW_BLOCKS = ("VWAP_SESSION", "VWAP_BANDS", "SESSION_LEVELS")
PREV_BLOCKS = ("PIVOT_SESSION", "SESSION_LEVELS")


def _start(ts: pd.Timestamp, anchor: str) -> pd.Timestamp:
    day = ts.normalize()
    if anchor == "week":
        return day - pd.Timedelta(days=ts.day_of_week)
    if anchor == "month":
        return day.replace(day=1)
    return day


def _next(start: pd.Timestamp, anchor: str) -> pd.Timestamp:
    if anchor == "month":
        return start + pd.DateOffset(months=1)
    return start + pd.Timedelta(days=7 if anchor == "week" else 1)


def _previous(start: pd.Timestamp, anchor: str) -> pd.Timestamp:
    if anchor == "month":
        return start - pd.DateOffset(months=1)
    return start - pd.Timedelta(days=7 if anchor == "week" else 1)


def _grid(lo: pd.Timestamp, hi: pd.Timestamp, tf: pd.Timedelta, on: pd.Timestamp) -> set:
    """The grid points in [lo, hi) of the grid of step tf that on sits on."""
    g0 = lo + (on - lo) % tf
    return set(pd.date_range(g0, hi, freq=tf, inclusive="left")) if g0 < hi else set()


def _expected(df: pd.DataFrame, anchor: str) -> tuple[np.ndarray, np.ndarray]:
    dates = list(df["date"])
    priced = df[["high", "low", "close"]].notna().all(axis=1).to_numpy()
    now = np.zeros(len(df))
    prev = np.zeros(len(df))
    for t, date in enumerate(dates):
        steps = [b - a for a, b in zip(dates[: t + 1], dates[1 : t + 1], strict=False) if b > a]
        if not steps:
            continue
        tf = min(steps)
        # Priced candles so far, a date listed twice counted twice.
        seen = [d for d, p in zip(dates[: t + 1], priced[: t + 1], strict=True) if p]
        start = _start(date, anchor)
        mine = [d for d in seen if start <= d <= date]
        now[t] = float(bool(priced[t]) and sorted(mine) == sorted(_grid(start, date + tf, tf, date)))
        lo = _previous(start, anchor)
        theirs = [d for d in seen if lo <= d < start]
        if theirs:
            prev[t] = float(sorted(theirs) == sorted(_grid(lo, start, tf, min(theirs))))
    return now, prev


def _synth(freq: str, n: int, start: str = "2024-01-01") -> pd.DataFrame:
    """Gap-free candles every freq from start (a Monday)."""
    date = pd.date_range(start, periods=n, freq=freq, tz="UTC")
    x = 100 + np.arange(n, dtype=float)
    return pd.DataFrame({"date": date, "open": x, "high": x + 1, "low": x - 1, "close": x, "volume": 1.0})


def _gapped(df: pd.DataFrame, drop: list[int]) -> pd.DataFrame:
    return df.drop(df.index[drop]).reset_index(drop=True)


FRAMES = {
    "month_cross": lambda: load_candles("month_cross"),
    "btc_usdt_1h": lambda: load_candles("btc_usdt_1h").iloc[:400].reset_index(drop=True),
    # Candles dropped inside a day, at a day's start and at its end.
    "dropped": lambda: _gapped(load_candles("btc_usdt_1h").iloc[:400], [30, 48, 71, 200, 201, 202]),
    "missing_close": lambda: load_candles("missing_close").iloc[:400].reset_index(drop=True),
    # Hourly candles at xx:13:20: every session's grid starts 13:20 after it.
    "edge": lambda: load_candles("edge"),
    # Timeframes that do not tile the session: 1w candles on a month, 3d on a week.
    "weekly": lambda: _synth("7D", 40),
    "three_day": lambda: _synth("3D", 80),
    # The same, with a candle gone.
    "weekly_dropped": lambda: _gapped(_synth("7D", 40), [9]),
    "three_day_dropped": lambda: _gapped(_synth("3D", 80), [20]),
}


@pytest.mark.parametrize("frame", sorted(FRAMES))
@pytest.mark.parametrize("anchor", ANCHORS)
def test_the_outputs_match_a_brute_force_count(frame, anchor):
    df = FRAMES[frame]()
    want_now, want_prev = _expected(df, anchor)
    for block_id in NOW_BLOCKS:
        got = vci.compute(df, block_id, {"anchor": anchor})["session_gap_free"].to_numpy()
        np.testing.assert_array_equal(got, want_now, err_msg=f"{block_id} {frame} {anchor}")
    for block_id in PREV_BLOCKS:
        got = vci.compute(df, block_id, {"anchor": anchor})["prev_session_complete"].to_numpy()
        np.testing.assert_array_equal(got, want_prev, err_msg=f"{block_id} {frame} {anchor}")


# (anchor, the start of the session after the gapped one)
GAPPED = [("week", "2025-02-17"), ("month", "2025-03-01")]


@pytest.mark.parametrize(("anchor", "after"), GAPPED)
def test_month_cross_reads_0_on_its_gapped_week_and_month(anchor, after):
    """month_cross leaves out Monday 2025-02-10: the week and the month that
    hold it are not gap-free, so they and the session after them read 0."""
    df = load_candles("month_cross")
    hole = pd.Timestamp("2025-02-10", tz="UTC")
    # From the hole to the session's end; before it the month is gap-free so far.
    rows = (df["date"] >= hole) & (df["date"] < pd.Timestamp(after, tz="UTC"))
    nxt = (df["date"] >= pd.Timestamp(after, tz="UTC")) & (df["date"] < _next(pd.Timestamp(after, tz="UTC"), anchor))
    assert rows.any()
    assert (vci.compute(df, "VWAP_SESSION", {"anchor": anchor})["session_gap_free"][rows] == 0).all()
    if nxt.any():
        assert (vci.compute(df, "PIVOT_SESSION", {"anchor": anchor})["prev_session_complete"][nxt] == 0).all()


def test_a_whole_day_reads_1_and_the_day_after_reads_its_previous_as_whole():
    df = load_candles("btc_usdt_1h").iloc[:400].reset_index(drop=True)
    day = _start(df["date"].iloc[0], "day") + pd.Timedelta(days=2)
    rows = (df["date"] >= day) & (df["date"] < day + pd.Timedelta(days=1))
    after = (df["date"] >= day + pd.Timedelta(days=1)) & (df["date"] < day + pd.Timedelta(days=2))
    assert rows.sum() == 24 and after.sum() == 24
    out = vci.compute(df, "SESSION_LEVELS", {"anchor": "day"})
    assert (out["session_gap_free"][rows] == 1).all()
    assert (out["prev_session_complete"][after] == 1).all()


def test_a_dropped_candle_turns_the_rest_of_its_session_to_0():
    full = load_candles("btc_usdt_1h").iloc[:400].reset_index(drop=True)
    day = _start(full["date"].iloc[0], "day") + pd.Timedelta(days=2)
    hole = day + pd.Timedelta(hours=10)
    df = full[full["date"] != hole].reset_index(drop=True)
    out = vci.compute(df, "VWAP_SESSION", {"anchor": "day"})
    today = (df["date"] >= day) & (df["date"] < day + pd.Timedelta(days=1))
    assert (out["session_gap_free"][today & (df["date"] < hole)] == 1).all()
    assert (out["session_gap_free"][today & (df["date"] > hole)] == 0).all()


def test_the_first_candle_reads_0_with_no_timeframe_yet():
    df = load_candles("btc_usdt_1h").iloc[:50]
    for block_id in NOW_BLOCKS:
        assert vci.compute(df, block_id, {})["session_gap_free"].iloc[0] == 0


@pytest.mark.parametrize("block_id", sorted(set(NOW_BLOCKS) | set(PREV_BLOCKS)))
def test_the_outputs_are_lines_from_0_to_1(block_id):
    """An indicator's outputs are all lines (registry); these read 1 or 0."""
    outputs = {o.key: o for o in vci.registry.get(block_id).entry.outputs}
    keys = [k for k in ("session_gap_free", "prev_session_complete") if k in outputs]
    assert keys
    for key in keys:
        assert outputs[key].role == "line" and outputs[key].range == (0, 1) and outputs[key].field == key


@pytest.mark.parametrize("frame", sorted(FRAMES))
@pytest.mark.parametrize("anchor", ANCHORS)
def test_the_two_outputs_read_one_rule(frame, anchor):
    """A session's last candle that reaches its last grid point reads
    session_gap_free as the next session's first candle reads
    prev_session_complete, the timeframe being the same at both."""
    df = FRAMES[frame]()
    out = vci.compute(df, "SESSION_LEVELS", {"anchor": anchor})
    date = df["date"]
    step = date.diff()
    tf = step.where(step > pd.Timedelta(0)).cummin()
    starts = date.map(lambda d: _start(d, anchor))
    checked = 0
    for i in range(1, len(df)):
        if starts.iloc[i] == starts.iloc[i - 1] or starts.iloc[i] != _next(starts.iloc[i - 1], anchor):
            continue
        if pd.isna(tf.iloc[i - 1]) or tf.iloc[i] != tf.iloc[i - 1] or date.iloc[i - 1] + tf.iloc[i] < starts.iloc[i]:
            continue
        checked += 1
        assert out["session_gap_free"].iloc[i - 1] == out["prev_session_complete"].iloc[i], (frame, anchor, i)
    if (frame, anchor) in {
        ("edge", "day"),
        ("edge", "week"),
        ("weekly", "month"),
        ("three_day", "week"),
        ("three_day", "month"),
    }:
        assert checked > 0


@pytest.mark.parametrize(
    ("frame", "anchor"), [("edge", "day"), ("edge", "week"), ("weekly", "month"), ("three_day", "week")]
)
def test_an_offset_or_non_tiling_grid_reads_gap_free(frame, anchor):
    """Gap-free data on a grid that does not start at the session start, or
    whose step does not tile the session, reads 1 in both outputs once the
    timeframe is known and the data holds the session from its first grid
    point."""
    df = FRAMES[frame]()
    out = vci.compute(df, "SESSION_LEVELS", {"anchor": anchor})
    assert (out["session_gap_free"].iloc[1:] == 1).sum() > 0
    assert (out["prev_session_complete"] == 1).sum() > 0
    # Every 0 after the first candle is in the session the data starts inside.
    first_session = df["date"].map(lambda d: _start(d, anchor)) == _start(df["date"].iloc[0], anchor)
    assert (out["session_gap_free"].iloc[1:][~first_session.iloc[1:]] == 1).all()


def test_the_first_candle_reads_0_and_the_second_reads_its_session():
    """With no timeframe at the first candle, it reads 0 even when it opens its
    session; the second candle, in the same session, reads 1."""
    df = _synth("1h", 48)
    out = vci.compute(df, "VWAP_SESSION", {"anchor": "day"})
    assert out["session_gap_free"].iloc[0] == 0
    assert (out["session_gap_free"].iloc[1:] == 1).all()
