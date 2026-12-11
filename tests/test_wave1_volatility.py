"""Wave 1c: volatility and volume blocks (VolatiCloud #5113).

Expectations are worked out from each indicator's published formula, written
here independently of the package, never read back from it.
"""

import json

import numpy as np
import pandas as pd
import pytest
from candles import load_candles

import volaticloud_indicators as vci


def _entry(block_id):
    return next(b for b in json.loads(vci.export_catalog())["blocks"] if b["id"] == block_id)


def _frame(n=400, seed=5113):
    rng = np.random.default_rng(seed)
    close = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, n)))
    open_ = np.r_[close[0], close[:-1]]
    return pd.DataFrame(
        {
            "date": pd.date_range("2025-01-01", periods=n, freq="1h", tz="UTC"),
            "open": open_,
            "high": np.maximum(open_, close) * (1 + rng.uniform(0, 0.01, n)),
            "low": np.minimum(open_, close) * (1 - rng.uniform(0, 0.01, n)),
            "close": close,
            "volume": rng.uniform(100, 1000, n),
        }
    )


# --- NATR --------------------------------------------------------------------------


def _wilder_atr(df, n):
    """Wilder's average true range: the true range from the second candle, its
    first average the simple mean of n of them, then (prev * (n - 1) + tr) / n."""
    h, lo, c = (df[k].to_numpy() for k in ("high", "low", "close"))
    tr = np.maximum(h[1:], c[:-1]) - np.minimum(lo[1:], c[:-1])
    atr = np.full(len(df), np.nan)
    atr[n] = tr[:n].mean()
    for i in range(n + 1, len(df)):
        atr[i] = (atr[i - 1] * (n - 1) + tr[i - 1]) / n
    return atr


@pytest.mark.parametrize("n", [1, 2, 14, 30])
def test_natr_is_the_average_true_range_in_percent_of_the_close(n):
    df = _frame()
    got = vci.compute(df, "NATR", {"period": n})["natr"].to_numpy()
    np.testing.assert_allclose(got, 100 * _wilder_atr(df, n) / df["close"].to_numpy(), rtol=1e-9, equal_nan=True)


# --- Chaikin oscillator ------------------------------------------------------------


def _ema_from_first(x, n):
    out = np.empty_like(x)
    out[0] = x[0]
    a = 2 / (n + 1)
    for i in range(1, len(x)):
        out[i] = a * x[i] + (1 - a) * out[i - 1]
    return out


@pytest.mark.parametrize(("fast", "slow"), [(3, 10), (2, 20)])
def test_the_chaikin_oscillator_is_the_gap_between_two_averages_of_the_ad_line(fast, slow):
    """Chaikin: the fast EMA minus the slow EMA of the accumulation/distribution
    line, each seeded with the line's first value, from the slow average's
    window on."""
    df = _frame()
    h, lo, c, v = (df[k].to_numpy() for k in ("high", "low", "close", "volume"))
    ad = np.cumsum(np.where(h > lo, ((c - lo) - (h - c)) / np.where(h > lo, h - lo, 1) * v, 0.0))
    want = _ema_from_first(ad, fast) - _ema_from_first(ad, slow)
    want[: slow - 1] = np.nan
    got = vci.compute(df, "ADOSC", {"fast": fast, "slow": slow})["adosc"].to_numpy()
    np.testing.assert_allclose(got, want, rtol=1e-9, atol=1e-6, equal_nan=True)


# --- standard deviation and z-score ------------------------------------------------


@pytest.mark.parametrize("n", [2, 20])
def test_stddev_is_the_population_standard_deviation_of_the_window(n):
    df = _frame()
    got = vci.compute(df, "STDDEV", {"period": n, "source": "high"})["stddev"].to_numpy()
    np.testing.assert_allclose(got, df["high"].rolling(n).std(ddof=0).to_numpy(), rtol=1e-6, equal_nan=True)


def test_stddev_holds_its_precision_on_a_near_flat_window_at_crypto_prices():
    """Two closes two cents apart at BTC's price: the deviation is exactly
    0.01. TA-Lib's STDDEV, from running sums of squares, reads 0.0095 here
    (5% off), and pandas' rolling std 0.009991 on x86 and 0.0100001 on arm;
    the block, two-pass per window, is exact to the last digits everywhere."""
    df = _frame(60)
    df["close"] = 94424.0 + np.arange(60) * 0.02
    got = vci.compute(df, "STDDEV", {"period": 2})["stddev"].to_numpy()
    np.testing.assert_allclose(got[1:], 0.01, rtol=1e-9)
    z = vci.compute(df, "ZSCORE", {"period": 2})["zscore"].to_numpy()
    np.testing.assert_allclose(z[1:], 1.0, rtol=1e-9)
    # The candle that showed it: BTC closes 94424.26 then 94424.24.
    btc = load_candles("btc_usdt_1h")
    assert vci.compute(btc, "STDDEV", {"period": 2})["stddev"].iloc[242] == pytest.approx(0.01, rel=1e-9)


@pytest.mark.parametrize("n", [3, 20])
def test_zscore_is_the_distance_from_the_mean_in_standard_deviations(n):
    df = _frame()
    x = df["close"]
    want = ((x - x.rolling(n).mean()) / x.rolling(n).std(ddof=0)).to_numpy()
    got = vci.compute(df, "ZSCORE", {"period": n})["zscore"].to_numpy()
    np.testing.assert_allclose(got, want, rtol=1e-6, atol=1e-9, equal_nan=True)


@pytest.mark.parametrize("price", [0.1, 0.3, 123.456, 3862.76, 94424.26])
@pytest.mark.parametrize("n", [3, 7, 20])
def test_a_flat_window_reads_zero(price, n):
    """The mean of n equal values is often an ulp off the value (0.1 * 3 / 3
    is not 0.1), so a deviation computed from it reads 1e-12 and a z-score
    +-1. A flat window reads exactly 0 for both."""
    df = _frame(60)
    df.loc[30:, "close"] = price
    flat = slice(30 + n - 1, None)
    assert (vci.compute(df, "STDDEV", {"period": n})["stddev"].iloc[flat] == 0).all()
    assert (vci.compute(df, "ZSCORE", {"period": n})["zscore"].iloc[flat] == 0).all()


# --- the entries -------------------------------------------------------------------


@pytest.mark.parametrize(
    ("block_id", "category", "outputs"),
    [
        ("NATR", "volatility", [("natr", "", None, [])]),
        ("ADOSC", "volume", [("adosc", "", None, [0])]),
        ("STDDEV", "volatility", [("stddev", "", None, [])]),
        ("ZSCORE", "volatility", [("zscore", "", None, [-2, 2])]),
    ],
)
def test_wave_1c_entries(block_id, category, outputs):
    b = _entry(block_id)
    assert b["kind"] == "indicator" and b["category"] == category
    assert [(o["key"], o["field"], o["range"], o["levels"]) for o in b["outputs"]] == outputs
    assert b["source"] and b["min_engine"] == "2025.10"


def test_the_chaikin_oscillator_takes_the_shorter_period_as_the_fast_one():
    """TA-Lib subtracts the averages as given, so slow < fast would flip the
    sign; hyperopt samples them from overlapping ranges."""
    df = _frame()
    a = vci.compute(df, "ADOSC", {"fast": 10, "slow": 3})
    b = vci.compute(df, "ADOSC", {"fast": 3, "slow": 10})
    pd.testing.assert_frame_equal(a, b)


def test_a_zscore_of_two_values_says_nothing_so_the_minimum_is_three():
    """Over two values each sits exactly one deviation from their mean."""
    df = _frame()
    x = df["close"]
    z2 = ((x - x.rolling(2).mean()) / x.rolling(2).std(ddof=0)).dropna()
    np.testing.assert_allclose(z2.abs(), 1.0, rtol=1e-6)
    zscore = _entry("ZSCORE")
    assert zscore["params"][0]["min"] == 3
