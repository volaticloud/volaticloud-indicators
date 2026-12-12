"""Wave 0: correct Supertrend, session VWAP and session Pivot (VolatiCloud #5110).

The published SUPERTREND, VWAP and PIVOT are frozen as legacy (ADR-0135):
they keep computing exactly what they computed. Their corrections ship under
new identifiers. Expectations here are worked out by hand, or by a second
implementation written in this file from the published formula, never read
back from the package.
"""

import numpy as np
import pandas as pd
import pytest
from candles import MISSING_CLOSE, load_candles

import volaticloud_indicators as vci

HOUR = 3_600_000
DAY = 24 * HOUR
# 2025-01-01 00:00 UTC, a Wednesday.
JAN1 = 1735689600000


def frame(rows, start=JAN1, step=HOUR):
    """Candles from (high, low, close, volume) rows; open is the close before."""
    df = pd.DataFrame(rows, columns=["high", "low", "close", "volume"])
    df.insert(0, "open", df["close"].shift(1).fillna(df["close"]))
    df.insert(0, "date", pd.to_datetime([start + i * step for i in range(len(df))], unit="ms", utc=True))
    return df


# --- the legacy mechanism -------------------------------------------------------


@pytest.mark.parametrize(
    ("old", "new"),
    [("SUPERTREND", "SUPERTREND_TRAILING"), ("VWAP", "VWAP_SESSION"), ("PIVOT", "PIVOT_SESSION")],
)
def test_the_wrong_three_are_legacy_and_point_at_their_correction(old, new):
    entry = vci.registry.get(old).entry
    assert entry.legacy, f"{old} is not legacy"
    assert entry.replaced_by == new
    assert not vci.registry.get(new).entry.legacy


# --- Supertrend -------------------------------------------------------------------


def pine_supertrend(df, factor, atr_period):
    """TradingView's ta.supertrend, emulated bar by bar from its Pine v5
    definition in the reference manual, with Pine's na semantics (a comparison
    with na is false, nz(na) is 0):

        atr = ta.atr(atrPeriod)                  // ta.rma(ta.tr(true), atrPeriod)
        upperBand = hl2 + factor * atr
        lowerBand = hl2 - factor * atr
        prevLowerBand = nz(lowerBand[1])
        prevUpperBand = nz(upperBand[1])
        lowerBand := lowerBand > prevLowerBand or close[1] < prevLowerBand ? lowerBand : prevLowerBand
        upperBand := upperBand < prevUpperBand or close[1] > prevUpperBand ? upperBand : prevUpperBand
        if na(atr[1])
            direction := 1
        else if prevSuperTrend == prevUpperBand
            direction := close > upperBand ? -1 : 1
        else
            direction := close < lowerBand ? 1 : -1
        superTrend := direction == -1 ? lowerBand : upperBand

    ta.tr(true) is high - low where close[1] is na, and na where high or low
    is; ta.rma(src, n) is
    na(sum[1]) ? ta.sma(src, n) : src / n + (1 - 1 / n) * nz(sum[1]), so an na
    source makes the RMA na, and the next bar re-seeds it from ta.sma, which is
    na while any of its n sources is. Arithmetic with na is na. A missing
    candle value (NaN) is Pine's na. The ta.tr(true) rule is the user
    manual's. The RMA's na handling is the documented pine_rma equivalent,
    not a verified run of the built-in, whose reference remarks say it
    ignores na sources (#30).
    Returns Pine's (superTrend, direction): direction -1 is an uptrend."""
    na = None
    high, low, close = ([na if x != x else x for x in df[c].tolist()] for c in ("high", "low", "close"))

    def nz(x):
        return 0.0 if x is na else x

    def gt(a, b):
        return a is not na and b is not na and a > b

    tr, atr, upper, lower, st, direction = [], [], [], [], [], []
    for i in range(len(high)):

        def prev(series, i=i):  # series[1] in Pine: the previous bar's value, na on the first
            return series[i - 1] if i > 0 else na

        c1 = prev(close)
        if high[i] is na or low[i] is na:
            tr.append(na)
        elif c1 is na:
            tr.append(high[i] - low[i])
        else:
            tr.append(max(high[i] - low[i], abs(high[i] - c1), abs(low[i] - c1)))
        if prev(atr) is na:
            window = tr[i - atr_period + 1 : i + 1] if i + 1 >= atr_period else []
            a = sum(window) / atr_period if window and na not in window else na
        else:
            a = na if tr[i] is na else tr[i] / atr_period + (1 - 1 / atr_period) * nz(prev(atr))
        atr.append(a)
        hl2 = na if high[i] is na or low[i] is na else (high[i] + low[i]) / 2
        ub = na if a is na or hl2 is na else hl2 + factor * a
        lb = na if a is na or hl2 is na else hl2 - factor * a
        prev_lb, prev_ub = nz(prev(lower)), nz(prev(upper))
        lb = lb if gt(lb, prev_lb) or gt(prev_lb, prev(close)) else prev_lb
        ub = ub if gt(prev_ub, ub) or gt(prev(close), prev_ub) else prev_ub
        if a is na:
            ub = lb = na
        lower.append(lb)
        upper.append(ub)
        if prev(atr) is na:
            d = 1
        elif prev(st) is not na and prev(st) == nz(prev(upper)):
            d = -1 if gt(close[i], ub) else 1
        else:
            d = 1 if gt(lb, close[i]) else -1
        direction.append(d)
        st.append(lb if d == -1 else ub)
    as_float = lambda xs: np.array([np.nan if x is na else x for x in xs], dtype=float)  # noqa: E731
    return as_float(st), as_float(direction)


@pytest.mark.parametrize("candle_set", ["btc_usdt_1h", "edge", "zero_volume", "month_cross"])
@pytest.mark.parametrize(("period", "multiplier"), [(1, 0.5), (10, 3.0), (100, 2.0)])
def test_supertrend_is_tradingviews_including_warm_up(candle_set, period, multiplier):
    df = load_candles(candle_set)
    out = vci.compute(df, "SUPERTREND_TRAILING", {"period": period, "multiplier": multiplier})
    line, pine_direction = pine_supertrend(df, multiplier, period)
    np.testing.assert_allclose(out["line"].to_numpy(float), line, rtol=1e-12, atol=1e-9, equal_nan=True)
    # The block's direction is +1 up, -1 down: Pine's sign, inverted.
    np.testing.assert_array_equal(out["direction"].to_numpy(float), -pine_direction)


@pytest.mark.parametrize("period", [1, 10, 100])
def test_supertrend_full_hole_re_seed_is_current_behaviour_not_promised(period):
    """CURRENT BEHAVIOUR, NOT PART OF THE 1.x VALUE PROMISE (#30): no golden
    holds a candle with no high or low, and these values may move in a later
    1.x once a real Pine run settles how the built-in ta.rma resumes. Its
    reference remarks say it ignores na sources.

    One candle with no OHLC, and later a run of `period` of them: the RMA
    goes na and re-seeds from the SMA of the next `period` true ranges, as
    the documented pine_rma equivalent does. The band ratchet and direction
    read the missing bars through nz (#7)."""
    df = load_candles("patterns")
    ohlc = ["open", "high", "low", "close"]
    df.loc[400, ohlc] = np.nan
    df.loc[900 : 900 + period - 1, ohlc] = np.nan
    out = vci.compute(df, "SUPERTREND_TRAILING", {"period": period, "multiplier": 3.0})
    line, pine_direction = pine_supertrend(df, 3.0, period)
    # The case reaches the re-seed: the line is missing at each gap and back after it.
    assert np.isnan(line[400]) and not np.isnan(line[400 + period + 1])
    assert np.isnan(line[900 + period - 1]) and not np.isnan(line[900 + 2 * period + 1])
    np.testing.assert_allclose(out["line"].to_numpy(float), line, rtol=1e-12, atol=1e-9, equal_nan=True)
    np.testing.assert_array_equal(out["direction"].to_numpy(float), -pine_direction)


@pytest.mark.parametrize(("period", "multiplier"), [(10, 3.0), (7, 2.0), (1, 0.5)])
def test_supertrend_is_tradingviews_on_the_pinned_missing_close(period, multiplier):
    """The parameter sets its goldens pin on missing_close (from 1.3.0) are
    Pine's values there: ta.tr(true) is high - low after a missing close, so
    the RMA's source is never na and nothing re-seeds."""
    df = load_candles(MISSING_CLOSE)
    # The pinned set holds only what Pine documents: no candle lacks its high
    # or low (#30), and the close is missing alone and in a run.
    assert not df[["open", "high", "low", "volume"]].isna().any().any()
    assert df.index[df["close"].isna()].tolist() == [150, *range(300, 310), 450]
    out = vci.compute(df, "SUPERTREND_TRAILING", {"period": period, "multiplier": multiplier})
    line, pine_direction = pine_supertrend(df, multiplier, period)
    np.testing.assert_allclose(out["line"].to_numpy(float), line, rtol=1e-12, atol=1e-9, equal_nan=True)
    np.testing.assert_array_equal(out["direction"].to_numpy(float), -pine_direction)


def test_supertrend_trails_and_turns():
    """A climb, then a fall: the line ratchets up under price, flips above it
    once close breaks it, then ratchets down."""
    up = [(100 + i + 1, 100 + i - 1, 100 + i, 1) for i in range(15)]
    down = [(114 - i + 1, 114 - i - 1, 114 - i, 1) for i in range(1, 16)]
    out = vci.compute(frame(up + down), "SUPERTREND_TRAILING", {"period": 3, "multiplier": 1.0})
    d, line = out["direction"], out["line"]
    assert set(d.unique()) == {1.0, -1.0}
    first_up = d[d == 1].index[0]
    flip_down = d[(d == -1) & (d.index > first_up)].index[0]
    rising = line[first_up:flip_down].to_numpy()
    assert (np.diff(rising[:-1]) >= 0).all(), "the line fell during the uptrend"
    falling = line[flip_down:].to_numpy()
    assert (np.diff(falling) <= 0).all(), "the line rose during the downtrend"


# --- session VWAP -----------------------------------------------------------------


def test_session_vwap_restarts_each_utc_day():
    # Two days of 12-hour candles: typical prices 10, 20 | 30, 60.
    df = frame([(11, 9, 10, 1), (21, 19, 20, 3), (31, 29, 30, 2), (61, 59, 60, 2)], step=12 * HOUR)
    out = vci.compute(df, "VWAP_SESSION", {})
    assert out["vwap"].tolist() == [10.0, (10 * 1 + 20 * 3) / 4, 30.0, (30 * 2 + 60 * 2) / 4]


def test_session_vwap_anchors_to_the_week_and_month():
    # Daily candles from Wednesday 2025-01-01: the week restarts on Monday the 6th.
    df = frame([(c + 1, c - 1, c, 1) for c in range(10, 17)], step=DAY)
    week = vci.compute(df, "VWAP_SESSION", {"anchor": "week"})["vwap"]
    # The first week began before the data (Monday 2024-12-30): missing.
    assert week[:5].isna().all()
    assert week[5:].tolist() == [15.0, 15.5]
    month = vci.compute(df, "VWAP_SESSION", {"anchor": "month"})["vwap"]
    assert month.tolist() == [10.0, 10.5, 11.0, 11.5, 12.0, 12.5, 13.0]


def test_session_vwap_is_missing_for_a_session_the_data_starts_inside():
    df = frame([(11, 9, 10, 1), (21, 19, 20, 1), (31, 29, 30, 1)], start=JAN1 + 12 * HOUR, step=12 * HOUR)
    out = vci.compute(df, "VWAP_SESSION", {})["vwap"]
    assert np.isnan(out[0]), "a VWAP from half a session is wrong, not missing"
    assert out[1:].tolist() == [20.0, 25.0]


def test_session_vwap_is_missing_before_any_volume():
    df = frame([(11, 9, 10, 0), (21, 19, 20, 2)], step=6 * HOUR)
    assert vci.compute(df, "VWAP_SESSION", {})["vwap"].tolist()[1] == 20.0
    assert np.isnan(vci.compute(df, "VWAP_SESSION", {})["vwap"][0])


def test_session_vwap_skips_a_candle_without_a_price():
    # The middle candle has no close: it has no VWAP, and its volume is not
    # counted, so the next candle averages the two priced candles only.
    df = frame([(11, 9, 10, 1), (21, 19, np.nan, 5), (21, 19, 20, 1)], step=6 * HOUR)
    out = vci.compute(df, "VWAP_SESSION", {})["vwap"]
    assert out[0] == 10.0
    assert np.isnan(out[1])
    assert out[2] == 15.0


def test_session_vwap_restarts_on_the_first_of_the_month():
    # Daily candles from 2025-01-01, typical price 10 + day index, volume 1.
    df = frame([(c + 1, c - 1, c, 1) for c in range(10, 43)], step=DAY)
    month = vci.compute(df, "VWAP_SESSION", {"anchor": "month"})["vwap"]
    assert month[30] == sum(range(10, 41)) / 31  # January 31: all of January
    assert month[31] == 41.0  # February 1: February alone
    assert month[32] == 41.5


# --- session Pivot ----------------------------------------------------------------


def test_session_pivot_reads_the_previous_complete_day():
    # Day 1: high 12, low 6, close 9 (over two candles). Day 2 reads day 1.
    df = frame([(12, 8, 10, 1), (11, 6, 9, 1), (20, 18, 19, 1), (21, 17, 18, 1)], step=12 * HOUR)
    out = vci.compute(df, "PIVOT_SESSION", {})
    p = (12 + 6 + 9) / 3
    want = {
        "pivot": p,
        "r1": 2 * p - 6,
        "s1": 2 * p - 12,
        "r2": p + (12 - 6),
        "s2": p - (12 - 6),
        "r3": 12 + 2 * (p - 6),
        "s3": 6 - 2 * (12 - p),
    }
    for key, value in want.items():
        assert out[key][:2].isna().all(), f"{key}: day 1 has no previous day"
        assert out[key][2:].tolist() == pytest.approx([value, value]), key


def test_session_pivot_never_comes_from_a_partial_day():
    # The data starts at noon: that day's range is half known, so the next day has no pivot.
    df = frame(
        [(12, 8, 10, 1), (20, 18, 19, 1), (21, 17, 18, 1), (22, 16, 20, 1)], start=JAN1 + 12 * HOUR, step=12 * HOUR
    )
    out = vci.compute(df, "PIVOT_SESSION", {})
    assert out["pivot"][:3].isna().all()
    assert out["pivot"][3] == pytest.approx((21 + 17 + 18) / 3)


def test_session_pivot_reads_the_previous_month():
    # Daily candles 2025-01-01 to 2025-03-02, close 10 + day index, high and low 1 away.
    df = frame([(c + 1, c - 1, c, 1) for c in range(10, 71)], step=DAY)
    pivot = vci.compute(df, "PIVOT_SESSION", {"anchor": "month"})["pivot"]
    assert pivot[:31].isna().all(), "January has no previous month in the data"
    # February reads January: high 41, low 9, close 40.
    assert pivot[31:59].tolist() == pytest.approx([(41 + 9 + 40) / 3] * 28)
    # March reads February: high 69, low 40, close 68.
    assert pivot[59:].tolist() == pytest.approx([(69 + 40 + 68) / 3] * 2)


@pytest.mark.parametrize(
    ("anchor", "dates"),
    [
        # January 2 is missing: January 3 has no previous day.
        ("day", ["2025-01-01 00:00", "2025-01-01 12:00", "2025-01-03 00:00", "2025-01-04 00:00"]),
        # The week of January 13 is missing: the week of January 20 has no previous week.
        ("week", ["2025-01-06", "2025-01-12", "2025-01-20", "2025-01-27"]),
        # February is missing: March has no previous month.
        ("month", ["2025-01-01", "2025-01-31", "2025-03-01", "2025-04-01"]),
    ],
)
def test_session_pivot_is_missing_when_the_calendar_previous_session_is(anchor, dates):
    df = frame([(12, 8, 10, 1), (11, 6, 9, 1), (20, 18, 19, 1), (21, 17, 18, 1)])
    df["date"] = pd.to_datetime(dates, utc=True)
    pivot = vci.compute(df, "PIVOT_SESSION", {"anchor": anchor})["pivot"]
    assert pivot[:3].isna().all(), "an older session must never stand in for the missing one"
    assert pivot[3] == pytest.approx((20 + 18 + 19) / 3)


def test_session_pivot_is_missing_after_a_session_with_an_unpriced_candle():
    df = frame([(12, 8, 10, 1), (11, 6, np.nan, 1), (20, 18, 19, 1)], step=12 * HOUR)
    assert vci.compute(df, "PIVOT_SESSION", {})["pivot"].isna().all()


# --- warm-up ------------------------------------------------------------------------


def test_session_blocks_declare_their_warm_up_in_sessions():
    """A strategy needs one whole session before a session VWAP is known, and
    two (the previous one whole, and the current one begun) before a pivot is:
    the catalog says so, so a host can load that much history first."""
    blocks = {b["id"]: b for b in vci.catalog()["blocks"]}
    assert blocks["VWAP_SESSION"]["warmup"] == {"sessions": 1, "param": "anchor"}
    assert blocks["PIVOT_SESSION"]["warmup"] == {"sessions": 2, "param": "anchor"}
    # Wave 2 (#5117) adds two more, held in tests/test_session_levels.py.
    others = [b for b in blocks if b not in ("VWAP_SESSION", "PIVOT_SESSION", "VWAP_BANDS", "SESSION_LEVELS")]
    assert all(blocks[b]["warmup"] is None for b in others)


def test_session_blocks_need_candle_dates():
    df = frame([(11, 9, 10, 1)]).drop(columns=["date"])
    for block in ("VWAP_SESSION", "PIVOT_SESSION"):
        with pytest.raises(vci.BuildingBlockError):
            vci.compute(df, block, {})


@pytest.mark.parametrize("candle_set", ["btc_usdt_1h", "edge", "zero_volume", "month_cross"])
@pytest.mark.parametrize("block_id", ["VWAP_SESSION", "PIVOT_SESSION"])
@pytest.mark.parametrize("anchor", ["day", "week", "month"])
def test_session_blocks_have_no_lookahead_at_any_anchor(block_id, anchor, candle_set):
    from volaticloud_indicators.lookahead import find_lookahead

    df = load_candles(candle_set).iloc[:300]
    violations = find_lookahead(vci.registry.get(block_id), df, {"anchor": anchor})
    assert not violations, violations[:3]
