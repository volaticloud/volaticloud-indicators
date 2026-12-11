"""Wave 1b: momentum and oscillator blocks (VolatiCloud #5112).

Expectations are worked out from each indicator's published formula, written
here independently of the package, never read back from it.
"""

import json

import numpy as np
import pandas as pd
import pytest
import talib

import volaticloud_indicators as vci


def _entry(block_id):
    return next(b for b in json.loads(vci.export_catalog())["blocks"] if b["id"] == block_id)


def _frame(n=400, seed=5112):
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


def _ema(x: np.ndarray, n: int) -> np.ndarray:
    """An EMA seeded with the simple mean of its first n values (TA-Lib's and
    TradingView's seeding), alpha = 2 / (n + 1), from the first finite value."""
    out = np.full(len(x), np.nan)
    start = int(np.argmax(np.isfinite(x)))
    if len(x) - start < n:
        return out
    out[start + n - 1] = x[start : start + n].mean()
    a = 2 / (n + 1)
    for i in range(start + n, len(x)):
        out[i] = a * x[i] + (1 - a) * out[i - 1]
    return out


# --- Ultimate Oscillator -----------------------------------------------------------


def _ultimate(df, p1, p2, p3):
    """Larry Williams (1985): buying pressure over true range, averaged over
    three windows weighted 4:2:1."""
    prev = df["close"].shift(1)
    low = np.minimum(df["low"], prev)
    high = np.maximum(df["high"], prev)
    bp, tr = df["close"] - low, high - low
    avg = [bp.rolling(n).sum() / tr.rolling(n).sum() for n in (p1, p2, p3)]
    return (100 * (4 * avg[0] + 2 * avg[1] + avg[2]) / 7).to_numpy()


@pytest.mark.parametrize("periods", [(7, 14, 28), (3, 5, 9)])
def test_the_ultimate_oscillator_follows_williams(periods):
    df = _frame()
    p1, p2, p3 = periods
    got = vci.compute(df, "ULTOSC", {"fast": p1, "medium": p2, "slow": p3})["ultosc"].to_numpy()
    np.testing.assert_allclose(got, _ultimate(df, p1, p2, p3), rtol=1e-9, equal_nan=True)


def test_the_ultimate_oscillator_entry():
    b = _entry("ULTOSC")
    assert [p["name"] for p in b["params"]] == ["fast", "medium", "slow"]
    outputs = [(o["key"], o["field"], o["range"], o["levels"]) for o in b["outputs"]]
    assert outputs == [("ultosc", "", [0, 100], [30, 70])]


# --- PPO ---------------------------------------------------------------------------


@pytest.mark.parametrize(("fast", "slow", "signal"), [(12, 26, 9), (5, 35, 5)])
def test_the_percentage_price_oscillator_is_the_ema_gap_in_percent(fast, slow, signal):
    """Appel's oscillator as a percentage, as StockCharts defines it: the gap
    between a fast and a slow EMA as a percent of the slow one, an EMA of it
    as the signal line, and their difference as the histogram."""
    df = _frame()
    out = vci.compute(df, "PPO", {"fast": fast, "slow": slow, "signal": signal})
    c = df["close"].to_numpy()
    f, s = _ema(c, fast), _ema(c, slow)
    ppo = (f - s) / s * 100
    sig = _ema(ppo, signal)
    np.testing.assert_allclose(out["ppo"].to_numpy(), ppo, rtol=1e-9, equal_nan=True)
    np.testing.assert_allclose(out["signal"].to_numpy(), sig, rtol=1e-9, atol=1e-12, equal_nan=True)
    np.testing.assert_allclose(out["histogram"].to_numpy(), ppo - sig, rtol=1e-9, atol=1e-12, equal_nan=True)


def test_the_percentage_price_oscillator_entry():
    b = _entry("PPO")
    assert [(o["key"], o["field"], o["levels"]) for o in b["outputs"]] == [
        ("ppo", "", [0]),
        ("signal", "signal", []),
        ("histogram", "histogram", [0]),
    ]


# --- Chande Momentum Oscillator ----------------------------------------------------


def _chande(close: pd.Series, n: int) -> np.ndarray:
    """Chande (1994): 100 * (sum of gains - sum of losses) / (sum of gains +
    sum of losses) over the last n closes; 0 where price did not move."""
    d = close.diff()
    up = d.clip(lower=0).rolling(n).sum()
    down = (-d).clip(lower=0).rolling(n).sum()
    total = up + down
    return np.where(total == 0, 0.0, 100 * (up - down) / total.where(total != 0, 1.0))


@pytest.mark.parametrize("n", [2, 9, 14])
def test_cmo_is_chandes_sums_not_ta_libs_smoothing(n):
    df = _frame()
    got = vci.compute(df, "CMO", {"period": n})["cmo"].to_numpy()
    want = _chande(df["close"], n)
    want[:n] = np.nan
    np.testing.assert_allclose(got, want, rtol=1e-9, atol=1e-9, equal_nan=True)
    # TA-Lib's CMO is 2 * RSI - 100 (Wilder's smoothing): not Chande's.
    assert np.nanmax(np.abs(got - talib.CMO(df["close"].to_numpy(), n))) > 1


def test_cmo_reads_zero_where_price_did_not_move():
    df = _frame(60)
    df.loc[30:, ["open", "high", "low", "close"]] = 100.0
    got = vci.compute(df, "CMO", {"period": 5})["cmo"]
    assert (got.iloc[36:] == 0).all()


def test_cmo_entry():
    b = _entry("CMO")
    assert [(o["key"], o["range"], o["levels"]) for o in b["outputs"]] == [("cmo", [-100, 100], [-50, 50])]
    assert b["source"].startswith("Chande"), "computed from the published formula, not by TA-Lib"


# --- TRIX --------------------------------------------------------------------------


@pytest.mark.parametrize("n", [5, 15, 30])
def test_trix_is_the_rate_of_change_of_a_triple_ema(n):
    """Hutson: the one-candle percent change of an EMA of an EMA of an EMA."""
    df = _frame()
    e3 = _ema(_ema(_ema(df["close"].to_numpy(), n), n), n)
    want = np.r_[np.nan, (e3[1:] - e3[:-1]) / e3[:-1] * 100]
    got = vci.compute(df, "TRIX", {"period": n})["trix"].to_numpy()
    np.testing.assert_allclose(got, want, rtol=1e-7, atol=1e-10, equal_nan=True)


# --- admission ---------------------------------------------------------------------

WAVE_1B = ["ULTOSC", "PPO", "CMO", "TRIX"]


@pytest.mark.parametrize("block_id", WAVE_1B)
def test_wave_1b_blocks_are_momentum_and_run_on_the_floor_engine(block_id):
    b = _entry(block_id)
    assert b["category"] == "momentum" and b["kind"] == "indicator"
    assert b["source"] and b["min_engine"] == "2025.10"


def test_cmo_by_hand():
    """Closes 10, 11, 10.5, 12, 12 and a window of 3 changes, worked by hand.
    Candle 3: changes +1, -0.5, +1.5, so gains 2.5 and losses 0.5, and CMO is
    100 * (2.5 - 0.5) / 3.0. Candle 4: changes -0.5, +1.5, 0, so gains 1.5 and
    losses 0.5, and CMO is 100 * 1.0 / 2.0 = 50."""
    df = _frame(5)
    df["close"] = [10.0, 11.0, 10.5, 12.0, 12.0]
    got = vci.compute(df, "CMO", {"period": 3})["cmo"].to_numpy()
    assert np.isnan(got[:3]).all()
    assert got[3] == pytest.approx(100 * 2.0 / 3.0)
    assert got[4] == pytest.approx(50.0)


@pytest.mark.parametrize(
    ("block_id", "given", "sorted_"),
    [
        ("ULTOSC", {"fast": 28, "medium": 14, "slow": 7}, {"fast": 7, "medium": 14, "slow": 28}),
        ("PPO", {"fast": 30, "slow": 10}, {"fast": 10, "slow": 30}),
    ],
)
def test_windows_given_out_of_order_compute_as_ordered(block_id, given, sorted_):
    """TA-Lib orders the windows itself; the source says so, and a strategy
    that stores them out of order computes the ordered block."""
    df = _frame()
    a = vci.compute(df, block_id, given)
    b = vci.compute(df, block_id, sorted_)
    pd.testing.assert_frame_equal(a, b)
