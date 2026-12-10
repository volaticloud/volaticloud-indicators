"""compute(): the one interface every building block is called through."""

import pandas as pd
import pytest
from candles import load_candles

import volaticloud_indicators as vci


def test_unknown_block_is_refused():
    with pytest.raises(vci.UnknownBlockError, match="NOPE"):
        vci.compute(load_candles("edge"), "NOPE", {})


def test_unknown_parameter_is_refused():
    with pytest.raises(vci.ParameterError, match="perod"):
        vci.compute(load_candles("edge"), "RSI", {"perod": 14})


def test_parameter_outside_its_bounds_is_refused():
    with pytest.raises(vci.ParameterError, match="period"):
        vci.compute(load_candles("edge"), "RSI", {"period": 1})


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
