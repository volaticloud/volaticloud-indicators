"""Anchored VWAP bands and session levels (VolatiCloud #5117).

A session is the UTC day, week (from Monday) or month a candle opens in, as
for VWAP_SESSION and PIVOT_SESSION. Hand-worked frames on several timeframes:
the boundaries are calendar boundaries whatever the candle length.
"""

import numpy as np
import pandas as pd
import pytest

import volaticloud_indicators as vci


def _frame(start, freq, rows):
    """rows: (open, high, low, close, volume)."""
    df = pd.DataFrame(rows, columns=["open", "high", "low", "close", "volume"], dtype=float)
    df.insert(0, "date", pd.date_range(start, periods=len(df), freq=freq, tz="UTC"))
    return df


def _nan_list(series):
    return [None if np.isnan(v) else round(v, 9) for v in series]


# 12-hour candles from Monday 2025-01-06 00:00: two a day.
DAYS = [
    (10, 12, 9, 11, 1),  # Mon 00:00
    (11, 13, 10, 12, 1),  # Mon 12:00
    (12, 14, 11, 13, 2),  # Tue 00:00
    (13, 15, 8, 9, 2),  # Tue 12:00
    (9, 10, 7, 8, 1),  # Wed 00:00
]


def test_session_levels_on_day_sessions():
    out = vci.compute(_frame("2025-01-06", "12h", DAYS), "SESSION_LEVELS", {"anchor": "day"})
    assert _nan_list(out["open"]) == [10, 10, 12, 12, 9]
    assert _nan_list(out["high"]) == [12, 13, 14, 15, 10]
    assert _nan_list(out["low"]) == [9, 9, 11, 8, 7]
    # Monday has no previous day in the data; Tuesday reads Monday's, Wednesday Tuesday's.
    assert _nan_list(out["prev_high"]) == [None, None, 13, 13, 15]
    assert _nan_list(out["prev_low"]) == [None, None, 9, 9, 8]
    assert _nan_list(out["prev_close"]) == [None, None, 12, 12, 9]


def test_a_session_the_data_starts_inside_is_missing():
    # Starting Monday 12:00, Monday is only partly known.
    out = vci.compute(_frame("2025-01-06 12:00", "12h", DAYS[1:]), "SESSION_LEVELS", {"anchor": "day"})
    assert _nan_list(out["open"]) == [None, 12, 12, 9]
    assert _nan_list(out["high"]) == [None, 14, 15, 10]
    assert _nan_list(out["prev_high"]) == [None, None, None, 15]


def test_daily_candles_on_week_sessions():
    # Daily candles from Monday 2025-01-06 to Tuesday 2025-01-14: the week
    # restarts on Monday the 13th.
    rows = [(10 + i, 11 + i, 9 + i, 10.5 + i, 1) for i in range(9)]
    out = vci.compute(_frame("2025-01-06", "1D", rows), "SESSION_LEVELS", {"anchor": "week"})
    assert _nan_list(out["open"]) == [10] * 7 + [17, 17]
    assert _nan_list(out["high"]) == [11, 12, 13, 14, 15, 16, 17, 18, 19]
    assert _nan_list(out["prev_high"]) == [None] * 7 + [17, 17]
    assert _nan_list(out["prev_low"]) == [None] * 7 + [9, 9]
    assert _nan_list(out["prev_close"]) == [None] * 7 + [16.5, 16.5]


def test_fifteen_minute_candles_cross_a_month():
    # 15-minute candles from 2025-01-31 23:30: two in January, two in February.
    rows = [(10, 11, 9, 10, 1), (10, 12, 10, 11, 1), (11, 11.5, 10.5, 11, 1), (11, 13, 11, 12, 1)]
    out = vci.compute(_frame("2025-01-31 23:30", "15min", rows), "SESSION_LEVELS", {"anchor": "month"})
    # January began before the data: missing, and so is February's previous month.
    assert _nan_list(out["open"]) == [None, None, 11, 11]
    assert _nan_list(out["high"]) == [None, None, 11.5, 13]
    assert out["prev_high"].isna().all()


def test_vwap_bands_are_the_volume_weighted_deviation_around_the_session_vwap():
    out = vci.compute(_frame("2025-01-06", "12h", DAYS), "VWAP_BANDS", {"anchor": "day", "multiplier": 2.0})
    # Typical prices: Mon 32/3, 35/3 (volume 1 each); Tue 38/3 (2), 32/3 (2); Wed 25/3 (1).
    mon = np.array([32, 35]) / 3
    tue = np.array([38, 32]) / 3
    want_vwap = [mon[0], mon.mean(), tue[0], tue.mean(), 25 / 3]
    sd_mon = np.sqrt(((mon - mon.mean()) ** 2).mean())
    sd_tue = np.sqrt(((tue - tue.mean()) ** 2).mean())
    want_sd = [0.0, sd_mon, 0.0, sd_tue, 0.0]
    np.testing.assert_allclose(out["vwap"], want_vwap, rtol=1e-12)
    np.testing.assert_allclose(out["upper"], np.array(want_vwap) + 2 * np.array(want_sd), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(out["lower"], np.array(want_vwap) - 2 * np.array(want_sd), rtol=1e-12, atol=1e-12)


def test_vwap_bands_middle_is_vwap_session():
    from candles import load_candles

    df = load_candles("month_cross")
    for anchor in ("day", "week", "month"):
        bands = vci.compute(df, "VWAP_BANDS", {"anchor": anchor})
        np.testing.assert_allclose(bands["vwap"], vci.compute(df, "VWAP_SESSION", {"anchor": anchor})["vwap"])


@pytest.mark.parametrize("block_id", ["SESSION_LEVELS", "VWAP_BANDS"])
def test_session_blocks_declare_their_warmup(block_id):
    entry = vci.registry.get(block_id).entry
    assert entry.warmup.sessions == (2 if block_id == "SESSION_LEVELS" else 1)
