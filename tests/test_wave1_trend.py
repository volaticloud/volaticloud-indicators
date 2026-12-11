"""Wave 1a: the Moving Average family and trend blocks (VolatiCloud #5111).

Expectations are worked out by hand, or by a second implementation written in
this file from the published formula, never read back from the package. Where
TA-Lib's own dedicated function is the definition (TRIMA, KAMA, DEMA, TEMA,
T3), the family is checked against that function called directly: the
family's job is to dispatch, and a wrong dispatch shows there.
"""

import json

import numpy as np
import pandas as pd
import pytest
import talib
from candles import ADMISSION_CANDLE_SETS, load_candles

import volaticloud_indicators as vci
from volaticloud_indicators.registry import Entry, Lookback, Output, Param

MA_TYPES = ["SMA", "EMA", "WMA", "DEMA", "TEMA", "TRIMA", "KAMA", "T3"]


def _entry(block_id):
    return next(b for b in json.loads(vci.export_catalog())["blocks"] if b["id"] == block_id)


def _close(n=400, seed=5111):
    rng = np.random.default_rng(seed)
    return pd.Series(100 * np.exp(np.cumsum(rng.normal(0, 0.01, n))))


def _frame(close: pd.Series) -> pd.DataFrame:
    df = pd.DataFrame({"close": close})
    df["open"] = df["close"].shift(1).fillna(df["close"])
    df["high"] = df[["open", "close"]].max(axis=1) * 1.002
    df["low"] = df[["open", "close"]].min(axis=1) * 0.998
    df["volume"] = 1.0
    df["date"] = pd.date_range("2025-01-01", periods=len(df), freq="1h", tz="UTC")
    return df


# --- the Moving Average family -----------------------------------------------------


def test_the_moving_average_is_one_block_with_a_hyperoptable_type():
    b = _entry("MA")
    assert b["kind"] == "indicator" and b["category"] == "trend"
    params = {p["name"]: p for p in b["params"]}
    assert list(params) == ["period", "type", "source"]
    t = params["type"]
    assert t["type"] == "select" and t["options"] == MA_TYPES and t["default"] == "SMA"
    assert t["optimisable"] is True and t["hyperopt"] == {"choices": MA_TYPES}
    assert "column" not in t, "the type is not a dataframe column"
    p = params["period"]
    # Period 1 returns the price itself for every type: not a moving average.
    assert (p["min"], p["default"], p["max"]) == (2, 20, 500)
    assert [(o["key"], o["field"], o["pane"]) for o in b["outputs"]] == [("ma", "", "price")]
    assert b["min_engine"] == "2025.10", "the types are TA-Lib's classic MA, on every engine"


def test_mama_is_not_a_type_of_the_family():
    """MAMA has no period, and its second line (FAMA) has no place in the
    family's one output: it is a block of its own, not an option here."""
    assert "MAMA" not in _entry("MA")["params"][1]["options"]


@pytest.mark.parametrize("block_id", ["SMA", "EMA", "WMA", "DEMA", "TEMA", "KAMA"])
def test_the_single_averages_are_legacy_in_favour_of_the_family(block_id):
    """Decision 35: one Moving Average block in pickers. The single averages
    stay computable, exactly as published, for strategies that use them."""
    b = _entry(block_id)
    assert b["legacy"] is True and b["replaced_by"] == "MA"
    close = _close()
    period = 9
    want = vci.compute(_frame(close), "MA", {"type": block_id, "period": period})["ma"].to_numpy()
    got = vci.compute(_frame(close), block_id, {"period": period})[block_id.lower()].to_numpy()
    np.testing.assert_allclose(got, want, rtol=1e-12, equal_nan=True)


def _sma(x, n):
    return x.rolling(n).mean()


def _wma(x, n):
    w = np.arange(1, n + 1, dtype=float)
    return x.rolling(n).apply(lambda v: (v * w).sum() / w.sum(), raw=True)


def _ema(x, n):
    """TA-Lib's EMA: seeded with the simple mean of the first n values, then
    alpha = 2 / (n + 1)."""
    out = np.full(len(x), np.nan)
    v = x.to_numpy(dtype=float)
    out[n - 1] = v[:n].mean()
    a = 2 / (n + 1)
    for i in range(n, len(v)):
        out[i] = a * v[i] + (1 - a) * out[i - 1]
    return pd.Series(out)


@pytest.mark.parametrize(("ma_type", "reference"), [("SMA", _sma), ("WMA", _wma), ("EMA", _ema)])
@pytest.mark.parametrize("n", [2, 9, 50])
def test_the_simple_types_follow_their_published_formula(ma_type, reference, n):
    close = _close()
    got = vci.compute(_frame(close), "MA", {"type": ma_type, "period": n})["ma"]
    np.testing.assert_allclose(got.to_numpy(), reference(close, n).to_numpy(), rtol=1e-9, equal_nan=True)


DEDICATED = {
    "DEMA": lambda x, n: talib.DEMA(x, timeperiod=n),
    "TEMA": lambda x, n: talib.TEMA(x, timeperiod=n),
    "TRIMA": lambda x, n: talib.TRIMA(x, timeperiod=n),
    "KAMA": lambda x, n: talib.KAMA(x, timeperiod=n),
    # Tillson's T3 at TA-Lib's volume factor, 0.7.
    "T3": lambda x, n: talib.T3(x, timeperiod=n, vfactor=0.7),
}


@pytest.mark.parametrize("ma_type", DEDICATED)
@pytest.mark.parametrize("n", [2, 14, 40])
def test_the_other_types_are_ta_libs_dedicated_function(ma_type, n):
    close = _close()
    got = vci.compute(_frame(close), "MA", {"type": ma_type, "period": n})["ma"]
    want = DEDICATED[ma_type](close.to_numpy(dtype=float), n)
    np.testing.assert_allclose(got.to_numpy(), want, rtol=1e-9, equal_nan=True)


def test_the_source_is_the_column_averaged():
    df = _frame(_close())
    got = vci.compute(df, "MA", {"type": "SMA", "period": 5, "source": "high"})["ma"]
    np.testing.assert_allclose(got.to_numpy(), _sma(df["high"], 5).to_numpy(), equal_nan=True)


def test_the_moving_averages_history_depends_on_its_type():
    """T3 smooths six times: one lookback for every type would load six times
    SMA's history, or leave T3 short. The lookback chooses by the type."""
    lb = _entry("MA")["lookback"]
    assert lb["param"] == "type"
    one, two, three, six = ([["period"]] * k for k in (1, 2, 3, 6))
    assert lb["options"] == {
        "SMA": {"stages": one, "candles": 0},
        "EMA": {"stages": one, "candles": 0},
        "WMA": {"stages": one, "candles": 0},
        "DEMA": {"stages": two, "candles": 0},
        "TEMA": {"stages": three, "candles": 0},
        "TRIMA": {"stages": one, "candles": 0},
        "KAMA": {"stages": one, "candles": 0},
        "T3": {"stages": six, "candles": 0},
    }


def test_a_lookback_by_option_names_a_select_parameter_and_covers_its_options():
    kind = Param("kind", "select", "a", options=("a", "b"))
    n = Param("n", "int", 5, 2, 50, period=True)
    by = {"a": Lookback(stages=(("n",),)), "b": Lookback(candles=3)}

    def entry(params, lookback):
        return Entry(
            id="X",
            kind="indicator",
            category="test",
            params=params,
            outputs=(Output("x", ""),),
            lookback=lookback,
        )

    e = entry((n, kind), Lookback(param="kind", options=tuple(by.items())))
    assert e.lookback.need({"n": 7, "kind": "a"}) == 7
    assert e.lookback.need({"n": 7, "kind": "b"}) == 3
    with pytest.raises(ValueError, match="select parameter"):
        entry((n, kind), Lookback(param="n", options=tuple(by.items())))
    with pytest.raises(ValueError, match="every option"):
        entry((n, kind), Lookback(param="kind", options=(("a", by["a"]),)))
    with pytest.raises(ValueError, match="stages or options"):
        entry((n, kind), Lookback(stages=(("n",),), param="kind", options=tuple(by.items())))


# --- Aroon -------------------------------------------------------------------------


def _aroon(df, n):
    """Chande's Aroon over the last n + 1 candles: how recently the highest high
    (up) and lowest low (down) were made, as a percentage of n. A tie goes to
    the most recent candle, as TA-Lib breaks it."""
    up = np.full(len(df), np.nan)
    down = np.full(len(df), np.nan)
    h, lo = df["high"].to_numpy(), df["low"].to_numpy()
    for i in range(n, len(df)):
        wh, wl = h[i - n : i + 1], lo[i - n : i + 1]
        # Candles since the extreme; reversed, argmax finds the most recent one.
        since_high = np.argmax(wh[::-1])
        since_low = np.argmin(wl[::-1])
        up[i] = 100 * (n - since_high) / n
        down[i] = 100 * (n - since_low) / n
    return up, down


@pytest.mark.parametrize("n", [2, 14, 25])
def test_aroon_follows_chandes_definition(n):
    df = _frame(_close())
    out = vci.compute(df, "AROON", {"period": n})
    up, down = _aroon(df, n)
    np.testing.assert_allclose(out["up"].to_numpy(), up, equal_nan=True, atol=1e-9)
    np.testing.assert_allclose(out["down"].to_numpy(), down, equal_nan=True, atol=1e-9)
    np.testing.assert_allclose(out["oscillator"].to_numpy(), up - down, equal_nan=True, atol=1e-9)


def test_aroon_is_one_block_with_its_oscillator():
    b = _entry("AROON")
    assert b["category"] == "trend"
    assert [(o["key"], o["field"], o["range"], o["levels"]) for o in b["outputs"]] == [
        ("up", "up", [0, 100], [30, 70]),
        ("down", "down", [0, 100], [30, 70]),
        ("oscillator", "oscillator", [-100, 100], [0]),
    ]


# --- Linear regression -------------------------------------------------------------


def _linreg(x, n):
    """Least-squares line through the last n values: its value at the last
    candle, its slope per candle, and the next candle's forecast."""
    line = np.full(len(x), np.nan)
    slope = np.full(len(x), np.nan)
    v = x.to_numpy(dtype=float)
    t = np.arange(n, dtype=float)
    for i in range(n - 1, len(v)):
        b, a = np.polyfit(t, v[i - n + 1 : i + 1], 1)
        slope[i] = b
        line[i] = a + b * (n - 1)
    return line, slope, line + slope


@pytest.mark.parametrize("n", [2, 14, 50])
def test_linear_regression_is_the_least_squares_line(n):
    close = _close()
    out = vci.compute(_frame(close), "LINREG", {"period": n})
    line, slope, forecast = _linreg(close, n)
    np.testing.assert_allclose(out["line"].to_numpy(), line, rtol=1e-7, equal_nan=True)
    np.testing.assert_allclose(out["slope"].to_numpy(), slope, rtol=1e-6, atol=1e-9, equal_nan=True)
    np.testing.assert_allclose(out["forecast"].to_numpy(), forecast, rtol=1e-7, equal_nan=True)


def test_linear_regression_outputs():
    b = _entry("LINREG")
    assert [(o["key"], o["field"], o["pane"], o["levels"]) for o in b["outputs"]] == [
        ("line", "", "price", []),
        ("slope", "slope", "own", [0]),
        ("forecast", "forecast", "price", []),
    ]


# --- admission --------------------------------------------------------------------

WAVE_1A = ["MA", "AROON", "LINREG"]


@pytest.mark.parametrize("block_id", WAVE_1A)
def test_wave_1a_blocks_cite_their_source_and_run_on_the_floor_engine(block_id):
    b = _entry(block_id)
    assert b["source"], block_id
    assert b["min_engine"] == "2025.10", block_id


@pytest.mark.parametrize("candle_set", ADMISSION_CANDLE_SETS)
@pytest.mark.parametrize("ma_type", MA_TYPES)
def test_every_moving_average_type_has_no_lookahead(ma_type, candle_set):
    """test_lookahead.py checks a block at its defaults; each type is a
    calculation of its own and is checked here at its smallest period too."""
    from volaticloud_indicators.lookahead import find_lookahead

    df = load_candles(candle_set).iloc[:200]
    block = vci.registry.get("MA")
    for period in (2, 20):
        assert not find_lookahead(block, df, {"type": ma_type, "period": period}), (ma_type, period)
