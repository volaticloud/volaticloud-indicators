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
from candles import load_candles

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


def reference_supertrend(df, period, multiplier):
    """TradingView's ta.supertrend, transcribed from its Pine definition:
    Wilder ATR, bands around hl2 that only move toward price while price stays
    on their side, and a direction that flips when close crosses the band it
    is following. Returns (line, direction) with direction +1 up, -1 down."""
    high, low, close = (df[c].to_numpy(float) for c in ("high", "low", "close"))
    n = len(df)
    tr = np.full(n, np.nan)
    for i in range(1, n):
        tr[i] = max(high[i] - low[i], abs(high[i] - close[i - 1]), abs(low[i] - close[i - 1]))
    atr = np.full(n, np.nan)
    if n > period:
        atr[period] = np.mean(tr[1 : period + 1])
        for i in range(period + 1, n):
            atr[i] = (atr[i - 1] * (period - 1) + tr[i]) / period
    line, direction = np.full(n, np.nan), np.full(n, np.nan)
    upper = lower = None
    for i in range(n):
        if np.isnan(atr[i]):
            continue
        hl2 = (high[i] + low[i]) / 2
        bu, bl = hl2 + multiplier * atr[i], hl2 - multiplier * atr[i]
        if upper is None:
            upper, lower, d = bu, bl, -1
        else:
            prev_upper, prev_lower = upper, lower
            upper = bu if bu < prev_upper or close[i - 1] > prev_upper else prev_upper
            lower = bl if bl > prev_lower or close[i - 1] < prev_lower else prev_lower
            if direction[i - 1] == -1:
                d = 1 if close[i] > upper else -1
            else:
                d = -1 if close[i] < lower else 1
        direction[i] = d
        line[i] = lower if d == 1 else upper
    return line, direction


@pytest.mark.parametrize("candle_set", ["btc_usdt_1h", "edge"])
@pytest.mark.parametrize(("period", "multiplier"), [(10, 3.0), (7, 2.0), (1, 0.5)])
def test_supertrend_matches_the_published_definition(candle_set, period, multiplier):
    df = load_candles(candle_set)
    out = vci.compute(df, "SUPERTREND_TRAILING", {"period": period, "multiplier": multiplier})
    want_line, want_dir = reference_supertrend(df, period, multiplier)
    np.testing.assert_allclose(out["line"].to_numpy(float), want_line, rtol=1e-9, atol=1e-9, equal_nan=True)
    np.testing.assert_array_equal(out["direction"].to_numpy(float), want_dir)


def test_supertrend_trails_and_turns():
    """A climb, then a fall: the line ratchets up under price, flips above it
    once close breaks it, then ratchets down."""
    up = [(100 + i + 1, 100 + i - 1, 100 + i, 1) for i in range(15)]
    down = [(114 - i + 1, 114 - i - 1, 114 - i, 1) for i in range(1, 16)]
    out = vci.compute(frame(up + down), "SUPERTREND_TRAILING", {"period": 3, "multiplier": 1.0})
    d, line = out["direction"], out["line"]
    assert set(d.dropna().unique()) == {1.0, -1.0}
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


def test_session_blocks_need_candle_dates():
    df = frame([(11, 9, 10, 1)]).drop(columns=["date"])
    for block in ("VWAP_SESSION", "PIVOT_SESSION"):
        with pytest.raises(vci.BuildingBlockError):
            vci.compute(df, block, {})


@pytest.mark.parametrize("candle_set", ["btc_usdt_1h", "edge", "zero_volume"])
@pytest.mark.parametrize("block_id", ["VWAP_SESSION", "PIVOT_SESSION"])
@pytest.mark.parametrize("anchor", ["day", "week", "month"])
def test_session_blocks_have_no_lookahead_at_any_anchor(block_id, anchor, candle_set):
    from volaticloud_indicators.lookahead import find_lookahead

    df = load_candles(candle_set).iloc[:300]
    violations = find_lookahead(vci.registry.get(block_id), df, {"anchor": anchor})
    assert not violations, violations[:3]
