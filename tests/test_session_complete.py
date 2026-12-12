"""session_complete and prev_session_complete (#26, 1.4.0).

Under 1.x a session with candles missing inside it counts as whole, and its
frozen values are computed over the candles that are there
(tests/test_session_gaps.py). 1.4.0 adds outputs that say whether the session
a block reads is gap-free, so a strategy can gate on it, and moves no
published value:

- session_complete (VWAP_SESSION, VWAP_BANDS, SESSION_LEVELS): the current
  session holds a priced candle at every timeframe step from its start
  through this candle, and the data did not start inside it;
- prev_session_complete (PIVOT_SESSION, SESSION_LEVELS): the calendar-previous
  session held a priced candle at every step from its start to its end, and
  the data did not start inside it.

The timeframe is the smallest positive spacing of the candle dates so far.
Expectations are computed here by brute force from the candles, candle by
candle, never read from the package.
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


def _gap_free(seen: set, first: pd.Timestamp, tf: pd.Timedelta, lo: pd.Timestamp, hi: pd.Timestamp) -> bool:
    """A priced candle (in seen) at every step of tf in [lo, hi), none off
    them, and the data (from first) did not start inside."""
    if first > lo:
        return False
    grid = pd.date_range(lo, hi, freq=tf, inclusive="left")
    inside = [d for d in seen if lo <= d < hi]
    return len(inside) == len(grid) and set(grid) <= seen


def _expected(df: pd.DataFrame, anchor: str) -> tuple[np.ndarray, np.ndarray]:
    dates = list(df["date"])
    priced = df[["high", "low", "close"]].notna().all(axis=1).to_numpy()
    first = dates[0]
    now = np.zeros(len(df))
    prev = np.zeros(len(df))
    for t, date in enumerate(dates):
        steps = [b - a for a, b in zip(dates[: t + 1], dates[1 : t + 1], strict=False) if b > a]
        if not steps:
            continue
        tf = min(steps)
        seen = {d for d, p in zip(dates[: t + 1], priced[: t + 1], strict=True) if p}
        start = _start(date, anchor)
        now[t] = float(_gap_free(seen, first, tf, start, date + tf) and priced[t])
        prev[t] = float(_gap_free(seen, first, tf, _previous(start, anchor), start))
    return now, prev


def _gapped(df: pd.DataFrame, drop: list[int]) -> pd.DataFrame:
    return df.drop(df.index[drop]).reset_index(drop=True)


FRAMES = {
    "month_cross": lambda: load_candles("month_cross"),
    "btc_usdt_1h": lambda: load_candles("btc_usdt_1h").iloc[:400].reset_index(drop=True),
    # Candles dropped inside a day, at a day's start and at its end.
    "dropped": lambda: _gapped(load_candles("btc_usdt_1h").iloc[:400], [30, 48, 71, 200, 201, 202]),
    "missing_close": lambda: load_candles("missing_close").iloc[:400].reset_index(drop=True),
}


@pytest.mark.parametrize("frame", sorted(FRAMES))
@pytest.mark.parametrize("anchor", ANCHORS)
def test_the_outputs_match_a_brute_force_count(frame, anchor):
    df = FRAMES[frame]()
    want_now, want_prev = _expected(df, anchor)
    for block_id in NOW_BLOCKS:
        got = vci.compute(df, block_id, {"anchor": anchor})["session_complete"].to_numpy()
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
    assert (vci.compute(df, "VWAP_SESSION", {"anchor": anchor})["session_complete"][rows] == 0).all()
    if nxt.any():
        assert (vci.compute(df, "PIVOT_SESSION", {"anchor": anchor})["prev_session_complete"][nxt] == 0).all()


def test_a_whole_day_reads_1_and_the_day_after_reads_its_previous_as_whole():
    df = load_candles("btc_usdt_1h").iloc[:400].reset_index(drop=True)
    day = _start(df["date"].iloc[0], "day") + pd.Timedelta(days=2)
    rows = (df["date"] >= day) & (df["date"] < day + pd.Timedelta(days=1))
    after = (df["date"] >= day + pd.Timedelta(days=1)) & (df["date"] < day + pd.Timedelta(days=2))
    assert rows.sum() == 24 and after.sum() == 24
    out = vci.compute(df, "SESSION_LEVELS", {"anchor": "day"})
    assert (out["session_complete"][rows] == 1).all()
    assert (out["prev_session_complete"][after] == 1).all()


def test_a_dropped_candle_turns_the_rest_of_its_session_to_0():
    full = load_candles("btc_usdt_1h").iloc[:400].reset_index(drop=True)
    day = _start(full["date"].iloc[0], "day") + pd.Timedelta(days=2)
    hole = day + pd.Timedelta(hours=10)
    df = full[full["date"] != hole].reset_index(drop=True)
    out = vci.compute(df, "VWAP_SESSION", {"anchor": "day"})
    today = (df["date"] >= day) & (df["date"] < day + pd.Timedelta(days=1))
    assert (out["session_complete"][today & (df["date"] < hole)] == 1).all()
    assert (out["session_complete"][today & (df["date"] > hole)] == 0).all()


def test_the_first_candle_reads_0_with_no_timeframe_yet():
    df = load_candles("btc_usdt_1h").iloc[:50]
    for block_id in NOW_BLOCKS:
        assert vci.compute(df, block_id, {})["session_complete"].iloc[0] == 0


@pytest.mark.parametrize("block_id", sorted(set(NOW_BLOCKS) | set(PREV_BLOCKS)))
def test_the_outputs_are_lines_from_0_to_1(block_id):
    """An indicator's outputs are all lines (registry); these read 1 or 0."""
    outputs = {o.key: o for o in vci.registry.get(block_id).entry.outputs}
    keys = [k for k in ("session_complete", "prev_session_complete") if k in outputs]
    assert keys
    for key in keys:
        assert outputs[key].role == "line" and outputs[key].range == (0, 1) and outputs[key].field == key
