"""Divergence (VolatiCloud #5115): price and an oscillator disagree at two
consecutive confirmed swing points.

Hand-worked frames. Closes c, lows c - 0.5, highs c + 0.5, so the swings of
the lows and highs are the swings of the closes. The oscillator is MOM over 2
candles, close minus the close two candles back, which can be read off the
closes by eye. Swings take left = right = 2 candles: candle t is a swing low
when its low is below the two lows before it and not above the two after it,
and that is known on candle t + 2, its confirmation candle.
"""

import numpy as np
import pandas as pd
import pytest

import volaticloud_indicators as vci
from volaticloud_indicators.lookahead import find_lookahead

PARAMS = {"oscillator": "MOM", "osc_period": 2, "left": 2, "right": 2, "max_gap": 60, "form": "regular"}

# Swing low A at candle 3 (close 15, MOM 15 - 19 = -4), swing low B at candle
# 9 (close 14.5, MOM 14.5 - 16 = -1.5): a lower low with a higher oscillator,
# a regular bullish divergence, confirmed on candle 11. The one swing high
# (candle 6) has no earlier one to compare with.
REGULAR_BULL = [20, 19, 18, 15, 18, 19, 20, 16, 15.2, 14.5, 17, 18, 19]
# Swing low B at 9 is 15.5, above A's 15, with MOM 15.5 - 20 = -4.5 below
# A's -4: a higher low with a lower oscillator, a hidden bullish divergence.
HIDDEN_BULL = [20, 19, 18, 15, 18, 19, 20, 20, 18, 15.5, 17, 18, 19]


def _frame(closes):
    c = np.array(closes, dtype=float)
    return pd.DataFrame(
        {
            "date": pd.date_range("2025-01-01", periods=len(c), freq="1h", tz="UTC"),
            "open": c,
            "high": c + 0.5,
            "low": c - 0.5,
            "close": c,
            "volume": 10.0,
        }
    )


def _nan_list(series):
    return [None if np.isnan(v) else v for v in series]


def test_a_regular_bullish_divergence_fires_on_the_second_swings_confirmation_candle():
    out = vci.compute(_frame(REGULAR_BULL), "DIVERGENCE", PARAMS)
    assert out["signal"].tolist() == [0] * 11 + [1, 0]
    assert _nan_list(out["low"]) == [None] * 11 + [14.0, 14.0]
    assert out["high"].isna().all()


def test_a_regular_bearish_divergence_is_the_mirror():
    out = vci.compute(_frame([40 - c for c in REGULAR_BULL]), "DIVERGENCE", PARAMS)
    assert out["signal"].tolist() == [0] * 11 + [-1, 0]
    assert _nan_list(out["high"]) == [None] * 11 + [26.0, 26.0]
    assert out["low"].isna().all()


def test_a_regular_divergence_is_not_a_hidden_one():
    out = vci.compute(_frame(REGULAR_BULL), "DIVERGENCE", {**PARAMS, "form": "hidden"})
    assert (out["signal"] == 0).all()


def test_a_hidden_bullish_divergence():
    out = vci.compute(_frame(HIDDEN_BULL), "DIVERGENCE", {**PARAMS, "form": "hidden"})
    assert out["signal"].tolist() == [0] * 11 + [1, 0]
    assert _nan_list(out["low"]) == [None] * 11 + [15.0, 15.0]
    assert (vci.compute(_frame(HIDDEN_BULL), "DIVERGENCE", PARAMS)["signal"] == 0).all()


def test_swings_further_apart_than_max_gap_are_not_compared():
    # A and B are 6 candles apart.
    out = vci.compute(_frame(REGULAR_BULL), "DIVERGENCE", {**PARAMS, "max_gap": 5})
    assert (out["signal"] == 0).all()
    assert out["low"].isna().all()


def test_the_delay_is_the_right_parameter():
    entry = vci.registry.get("DIVERGENCE").entry
    assert entry.kind == "market_event"
    assert entry.directions == ("bullish", "bearish")
    assert entry.confirmation_delay.delay({"right": 2}) == 2
    assert entry.confirmation_delay.delay({"right": 7}) == 7


@pytest.mark.parametrize("oscillator", ["RSI", "MFI", "CCI", "MOM", "ROC", "WILLR", "CMO", "CMO_CHANDE"])
def test_every_oscillator_runs_and_never_looks_ahead(oscillator):
    from candles import load_candles

    df = load_candles("btc_usdt_1h").iloc[:250]
    block = vci.registry.get("DIVERGENCE")
    params = {"oscillator": oscillator, "osc_period": 14, "left": 3, "right": 3}
    assert not find_lookahead(block, df, params)
    assert (vci.compute(load_candles("btc_usdt_1h"), "DIVERGENCE", params)["signal"] != 0).any(), oscillator


def test_swing_lows_on_a_tie_take_the_first_candle():
    """Two equal lows: the first is the swing (strictly below the candles
    before it, not above those after); the second is not below the first."""
    from volaticloud_indicators.blocks._structure import confirmed_swings

    low = np.array([5, 4, 3, 3, 4, 5, 6], dtype=float)
    lows, highs = confirmed_swings(low, low, left=2, right=2)
    # The swing at candle 2 is confirmed on candle 4.
    assert np.flatnonzero(lows).tolist() == [4]
    assert not highs.any()


def test_cmo_is_ta_libs_cmo_and_cmo_chande_is_the_cmo_block():
    """#29: the CMO option reads TA-Lib's smoothed CMO, as its published
    goldens hold; CMO_CHANDE reads the CMO block (Chande's original), and the
    two differ."""
    import talib
    from candles import load_candles

    from volaticloud_indicators.blocks.divergence import oscillator

    df = load_candles("btc_usdt_1h")
    close = df["close"].to_numpy(dtype=float)
    np.testing.assert_array_equal(oscillator(df, "CMO", 14), talib.CMO(close, timeperiod=14))
    block = vci.compute(df, "CMO", {"period": 14})["cmo"].to_numpy(dtype=float)
    np.testing.assert_array_equal(oscillator(df, "CMO_CHANDE", 14), block)
    assert not np.allclose(oscillator(df, "CMO", 14)[50:], block[50:])
