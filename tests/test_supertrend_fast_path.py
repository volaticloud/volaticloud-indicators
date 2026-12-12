"""SUPERTREND_TRAILING's fast path (VolatiCloud #5187): the same values, bit
for bit, as the per-row numpy loop 1.0 published, in a fraction of the time.

Hyperopt computes the block once per candidate (up to 50 per pair) on 1m
candles; 1.0's loop indexed numpy arrays one element at a time. The reference
below is that loop, kept verbatim so the fast path is held to it, except for
1.3.0's fix to the true range after a missing close (marked in place)."""

import time

import numpy as np
import pandas as pd
import pytest

from volaticloud_indicators.blocks import trend


def _reference_atr(high, low, close, length):
    n = len(high)
    tr = high - low
    if n > 1:
        prev = close[:-1]
        tr[1:] = np.maximum(np.maximum(high[1:] - low[1:], np.abs(high[1:] - prev)), np.abs(low[1:] - prev))
        # The one change since 1.0 (1.3.0, issue #7): after a candle with no
        # close the true range is high - low, as Pine's ta.tr(true) gives it.
        # Frames without a missing close are unaffected and stay 1.0's bits.
        tr[1:] = np.where(np.isnan(prev), high[1:] - low[1:], tr[1:])
    atr = np.full(n, np.nan)
    alpha = 1.0 / length
    for i in range(n):
        if i > 0 and not np.isnan(atr[i - 1]):
            atr[i] = alpha * tr[i] + (1 - alpha) * atr[i - 1]
        elif i + 1 >= length:
            atr[i] = tr[i - length + 1 : i + 1].sum() / length
    return atr


def _reference(df, p):
    """1.0.0's supertrend_trailing, verbatim."""
    n_period, m = int(p["period"]), float(p["multiplier"])
    high, low, close = (df[c].to_numpy(dtype=float) for c in ("high", "low", "close"))
    n = len(df)
    atr = _reference_atr(high, low, close, n_period)
    line = np.full(n, np.nan)
    direction = np.full(n, np.nan)
    upper = np.full(n, np.nan)
    lower = np.full(n, np.nan)
    for i in range(n):
        if not np.isnan(atr[i]):
            hl2 = (high[i] + low[i]) / 2
            ub, lb = hl2 + m * atr[i], hl2 - m * atr[i]
            prev_ub = 0.0 if i == 0 or np.isnan(upper[i - 1]) else upper[i - 1]
            prev_lb = 0.0 if i == 0 or np.isnan(lower[i - 1]) else lower[i - 1]
            prev_close = close[i - 1] if i > 0 else np.nan
            lower[i] = lb if lb > prev_lb or prev_close < prev_lb else prev_lb
            upper[i] = ub if ub < prev_ub or prev_close > prev_ub else prev_ub
        if i == 0 or np.isnan(atr[i - 1]):
            d = -1.0
        elif line[i - 1] == (0.0 if np.isnan(upper[i - 1]) else upper[i - 1]):
            d = 1.0 if close[i] > upper[i] else -1.0
        else:
            d = -1.0 if close[i] < lower[i] else 1.0
        direction[i] = d
        line[i] = lower[i] if d == 1 else upper[i]
    return pd.DataFrame({"line": line, "direction": direction}, index=df.index)


def _walk(n, seed, gaps=False):
    rng = np.random.default_rng(seed)
    close = 100 + np.cumsum(rng.normal(0, 1, n))
    high = close + rng.uniform(0, 2, n)
    low = close - rng.uniform(0, 2, n)
    df = pd.DataFrame({"open": close, "high": high, "low": low, "close": close, "volume": 1.0})
    if gaps:
        # Missing candles re-seed the ATR and break the bands' chain.
        for col in ("high", "low", "close"):
            df.loc[rng.choice(n, n // 50, replace=False), col] = np.nan
    return df


@pytest.mark.parametrize("seed", range(6))
@pytest.mark.parametrize("period, multiplier", [(1, 0.1), (2, 1.0), (10, 3.0), (14, 10.0), (100, 2.5)])
@pytest.mark.parametrize("gaps", [False, True])
def test_the_fast_path_is_bit_identical_to_1_0(seed, period, multiplier, gaps):
    df = _walk(1500, seed, gaps)
    p = {"period": period, "multiplier": multiplier}
    pd.testing.assert_frame_equal(trend.supertrend_trailing(df, p), _reference(df, p), check_exact=True)


@pytest.mark.parametrize("n", [0, 1, 2, 9, 10, 11])
def test_the_fast_path_matches_on_short_histories(n):
    df = _walk(max(n, 1), 3).iloc[:n]
    p = {"period": 10, "multiplier": 3.0}
    pd.testing.assert_frame_equal(trend.supertrend_trailing(df, p), _reference(df, p), check_exact=True)


def test_AT_FU_5187_supertrend_trailing_is_measurably_faster():
    """A month of 1m candles: the fast path must take well under a third of
    the 1.0 loop's time (measured about an 8.6th; the margin absorbs a loaded
    CI runner). The two run alternately, so a load spike hits both, and each
    keeps its best of five."""
    df = _walk(43_200, 11)
    p = {"period": 10, "multiplier": 3.0}
    fast, slow = [], []
    for _ in range(5):
        for fn, times in ((trend.supertrend_trailing, fast), (_reference, slow)):
            t = time.perf_counter()
            fn(df, p)
            times.append(time.perf_counter() - t)
    assert min(fast) < min(slow) / 3
