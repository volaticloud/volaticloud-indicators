"""compute(): the one interface every building block is called through."""

import numpy as np
import pandas as pd
import pytest
import talib.abstract as ta
from candles import load_candles

import volaticloud_indicators as vci


def test_unknown_block_is_refused():
    with pytest.raises(vci.UnknownBlockError, match="NOPE"):
        vci.compute(load_candles("edge"), "NOPE", {})


def test_unknown_parameter_is_refused():
    with pytest.raises(vci.ParameterError, match="perod"):
        vci.compute(load_candles("edge"), "RSI", {"perod": 14})


# INVERTED (PR #2 review, item 3). This test asserted that compute() refuses a
# value outside the catalog bounds. Strategies saved before the package could
# hold such values, and the code generated for them computed them, so refusing
# them at run time broke strategies that ran before. Bounds are enforced by the
# API when a strategy is saved. compute() runs what it is given, as before.
def test_stored_value_outside_the_catalog_bounds_still_computes():
    df = load_candles("btc_usdt_1h")
    out = vci.compute(df, "RSI", {"period": 150})  # the catalog's maximum is 100
    want = ta.RSI(df, timeperiod=150)
    np.testing.assert_allclose(out["rsi"].to_numpy(), want.to_numpy(), equal_nan=True)


def test_fractional_value_for_an_int_parameter_truncates_as_before():
    """The generator wrote int(v) for a stored 14.7, so the block ran with 14."""
    df = load_candles("btc_usdt_1h")
    pd.testing.assert_frame_equal(vci.compute(df, "RSI", {"period": 14.7}), vci.compute(df, "RSI", {"period": 14}))


def test_any_candle_column_is_a_source_as_before():
    """Generated code read dataframe[source], so a stored 'volume' source ran."""
    df = load_candles("btc_usdt_1h")
    out = vci.compute(df, "SMA", {"period": 20, "source": "volume"})
    np.testing.assert_allclose(out["sma"].to_numpy(), np.asarray(ta.SMA(df["volume"], timeperiod=20)), equal_nan=True)


def test_source_column_missing_from_the_candles_is_a_parameter_error():
    with pytest.raises(vci.ParameterError, match="source"):
        vci.compute(load_candles("btc_usdt_1h"), "SMA", {"source": "vwap_typo"})


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf"), "14", None, True, [14]])
def test_malformed_value_is_a_parameter_error(bad):
    with pytest.raises(vci.ParameterError, match="period"):
        vci.compute(load_candles("edge"), "RSI", {"period": bad})


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), "2.0", None])
def test_malformed_float_value_is_a_parameter_error(bad):
    with pytest.raises(vci.ParameterError, match="std_dev"):
        vci.compute(load_candles("edge"), "BB", {"std_dev": bad})


def test_missing_parameters_take_their_catalog_defaults():
    df = load_candles("btc_usdt_1h")
    pd.testing.assert_frame_equal(vci.compute(df, "RSI", {}), vci.compute(df, "RSI", {"period": 14}))


def test_output_is_aligned_with_the_input_and_does_not_mutate_it():
    df = load_candles("btc_usdt_1h")
    before = df.copy()
    out = vci.compute(df, "RSI", None)
    assert out.index.equals(df.index)
    pd.testing.assert_frame_equal(df, before)


def test_whole_number_float_is_accepted_for_an_int_parameter():
    """Hyperopt and JSON configs hand over 14.0 for an integer period."""
    df = load_candles("btc_usdt_1h")
    pd.testing.assert_frame_equal(vci.compute(df, "RSI", {"period": 14.0}), vci.compute(df, "RSI", {"period": 14}))
