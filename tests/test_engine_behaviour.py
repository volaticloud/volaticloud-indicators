"""Behaviour that differs between engines, pinned for the platform engine.

Golden values record what a block computes on each engine. These tests name
the cases where engines disagree on purpose, so a later engine that changes
them again fails here with the reason, not only as a golden diff.
"""

import pytest
import talib
from candles import load_candles

import volaticloud_indicators as vci

TALIB_08 = tuple(int(x) for x in talib.__version__.split(".")[:2]) >= (0, 8)


@pytest.mark.skipif(not TALIB_08, reason="pins Freqtrade 2026.11 (TA-Lib 0.8); 2025.10 reads float noise here")
def test_stoch_rsi_is_zero_when_rsi_has_no_range():
    # On the edge candles, price is flat for a stretch around candle 104, so
    # RSI is constant over the k=3 window: StochRSI's range is exactly zero.
    # Freqtrade 2025.10 (TA-Lib 0.6) gave %K = 100 on these candles because
    # its RSI differed in the last bit; 2026.11 gives 0 (volaticloud#5081,
    # breaking change STOCH_RSI_ZERO_RANGE).
    df = load_candles("edge")
    rsi = talib.RSI(df["close"].to_numpy(float), 14)
    assert rsi[101:105].max() == rsi[101:105].min(), "fixture: RSI must be flat over the window"

    out = vci.compute(df, "STOCH_RSI", {"period": 14, "k": 3, "d": 3})
    assert out["k"].iloc[104] == 0.0
    assert out["k"].iloc[105] == 0.0
