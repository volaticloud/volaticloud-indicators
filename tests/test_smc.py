"""Smart-money-concepts Market events, written from their definitions and
never looking ahead (VolatiCloud #5116): swing points, break of structure
(BOS), change of character (CHOCH) and fair-value gaps (FVG).

smartmoneyconcepts 0.0.27 marks a swing on the swing candle and a gap on its
middle candle, which reads later candles (MEASURED, research/21). Here each is
stamped on the candle that confirms it. Hand-worked frames: closes c, highs
c + 0.5, lows c - 0.5 unless a frame says otherwise.
"""

import numpy as np
import pandas as pd
import pytest

import volaticloud_indicators as vci


def _frame(closes, high=None, low=None):
    c = np.array(closes, dtype=float)
    return pd.DataFrame(
        {
            "date": pd.date_range("2025-01-01", periods=len(c), freq="1h", tz="UTC"),
            "open": c,
            "high": c + 0.5 if high is None else np.array(high, dtype=float),
            "low": c - 0.5 if low is None else np.array(low, dtype=float),
            "close": c,
            "volume": 10.0,
        }
    )


def _nan_list(series):
    return [None if np.isnan(v) else v for v in series]


# Swing high at candle 3 (close 14), swing low at candle 6 (close 9), with
# left = right = 2: confirmed on candles 5 and 8.
SWINGS = [10, 11, 12, 14, 12, 11, 9, 10, 11, 12]


def test_a_swing_is_stamped_on_its_confirmation_candle():
    out = vci.compute(_frame(SWINGS), "SWING", {"left": 2, "right": 2})
    assert out["signal"].tolist() == [0, 0, 0, 0, 0, -1, 0, 0, 1, 0]
    assert _nan_list(out["high"]) == [None] * 5 + [14.5] * 5
    assert _nan_list(out["low"]) == [None] * 8 + [8.5, 8.5]
    assert vci.registry.get("SWING").entry.confirmation_delay.delay({"right": 2}) == 2


# Swing high H1 at 3 (14.5) confirmed on 5; swing low L1 at 6 (8.5) on 8.
# Candle 10 closes 15, above H1: a bullish break with no trend before it, a
# BOS. Swing high H2 at 11 (16.5) confirmed on 13, swing low L2 at 13 (12.5)
# confirmed on 15. Candle 16 closes 12, below L2: against the bullish trend,
# a bearish CHOCH. (A third swing high, at 15, is confirmed on 17.) Candle 17
# closes 8, below L1, but L1 was replaced by L2 as the latest swing low and L2
# is already broken: nothing.
STRUCTURE = [10, 11, 12, 14, 12, 11, 9, 10, 11, 13, 15, 16, 14, 13, 14, 15, 12, 8]


def test_a_break_of_structure_then_a_change_of_character():
    out = vci.compute(_frame(STRUCTURE), "STRUCTURE", {"left": 2, "right": 2, "break_type": "any"})
    want = [0] * 18
    want[10], want[16] = 1, -1
    assert out["signal"].tolist() == want
    assert _nan_list(out["high"]) == [None] * 10 + [14.5] * 8
    assert _nan_list(out["low"]) == [None] * 16 + [12.5, 12.5]


def test_the_break_type_filters_bos_from_choch():
    bos = vci.compute(_frame(STRUCTURE), "STRUCTURE", {"left": 2, "right": 2, "break_type": "bos"})
    choch = vci.compute(_frame(STRUCTURE), "STRUCTURE", {"left": 2, "right": 2, "break_type": "choch"})
    assert np.flatnonzero(bos["signal"]).tolist() == [10]
    assert np.flatnonzero(choch["signal"]).tolist() == [16]
    # A level moves only with an event the filter keeps.
    assert bos["low"].isna().all()
    assert choch["high"].isna().all()


def test_a_break_is_its_own_confirmation():
    assert vci.registry.get("STRUCTURE").entry.confirmation_delay.delay({"right": 7}) == 0


def test_a_bullish_fair_value_gap_is_stamped_on_its_third_candle():
    # Candle 2's low (12) is above candle 0's high (10.5): a gap from 10.5 to
    # 12 left by candle 1. Candle 5's high (10) is below candle 3's low (11): a
    # bearish gap from 10 to 11.
    high = [10.5, 12.5, 13, 12, 12.5, 10]
    low = [9.5, 10, 12, 11, 10, 9]
    out = vci.compute(_frame([10, 12, 12.5, 11.5, 10.5, 9.5], high, low), "FVG", {})
    assert out["signal"].tolist() == [0, 0, 1, 0, 0, -1]
    assert _nan_list(out["bull_top"]) == [None, None, 12, 12, 12, 12]
    assert _nan_list(out["bull_bottom"]) == [None, None, 10.5, 10.5, 10.5, 10.5]
    assert _nan_list(out["bear_top"]) == [None] * 5 + [11]
    assert _nan_list(out["bear_bottom"]) == [None] * 5 + [10]
    assert vci.registry.get("FVG").entry.confirmation_delay.delay({}) == 1


def test_a_gap_smaller_than_min_size_is_ignored():
    high = [10.5, 12.5, 13]
    low = [9.5, 10, 12]
    # The gap is 1.5 on a middle close of 12: 12.5 %.
    assert vci.compute(_frame([10, 12, 12.5], high, low), "FVG", {"min_size": 12.0})["signal"].tolist()[-1] == 1
    assert vci.compute(_frame([10, 12, 12.5], high, low), "FVG", {"min_size": 13.0})["signal"].tolist()[-1] == 0


@pytest.mark.parametrize("block_id", ["SWING", "STRUCTURE", "DIVERGENCE", "QFL"])
def test_a_swing_with_no_candles_after_it_is_refused(block_id):
    # A swing is confirmed by the `right` candles after it; with none it is
    # only a low below the lows before it. right=0 is below the catalog's
    # minimum of 1 and is refused, never computed (QFL used to crash on it,
    # SWING to fire on every new low).
    with pytest.raises(vci.ParameterError, match="right"):
        vci.compute(_frame(np.arange(40.0)), block_id, {"right": 0})
