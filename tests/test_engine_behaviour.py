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


# The smallest accepted value follows the platform engine, Freqtrade 2026.11
# (volaticloud#5081, train D review item 4): where its TA-Lib computes a value
# of 1, the catalog accepts 1, so no strategy saved with 1 is refused. Where
# TA-Lib refuses 1 on every engine, the minimum is 2: such a value never
# computed anywhere.
ACCEPTS_ONE_ON_PLATFORM_ENGINE = [
    ("SMA", "period"),
    ("EMA", "period"),
    ("WMA", "period"),
    ("DEMA", "period"),
    ("TEMA", "period"),
    ("KAMA", "period"),
    ("KC", "period"),
    ("MACD", "signal"),
]
REFUSES_ONE_ON_EVERY_ENGINE = [
    ("MACD", "fast"),
    ("MACD", "slow"),
    ("ADX", "period"),
    ("CCI", "period"),
    ("WILLR", "period"),
    ("BB", "period"),
    ("MFI", "period"),
]


def _param(block: str, name: str) -> dict:
    doc = __import__("json").loads(vci.export_catalog())
    b = next(b for b in doc["blocks"] if b["id"] == block)
    return next(p for p in b["params"] if p["name"] == name)


@pytest.mark.parametrize("block,name", ACCEPTS_ONE_ON_PLATFORM_ENGINE)
def test_minimum_is_one_where_the_platform_engine_accepts_one(block, name):
    assert _param(block, name)["min"] == 1


@pytest.mark.skipif(not TALIB_08, reason="the platform engine is Freqtrade 2026.11 (TA-Lib 0.8)")
@pytest.mark.parametrize("block,name", ACCEPTS_ONE_ON_PLATFORM_ENGINE)
def test_the_platform_engine_computes_one(block, name):
    out = vci.compute(load_candles("btc_usdt_1h"), block, {name: 1})
    assert len(out.columns) > 0


@pytest.mark.parametrize("block,name", REFUSES_ONE_ON_EVERY_ENGINE)
def test_minimum_is_two_where_no_engine_computes_one(block, name):
    assert _param(block, name)["min"] == 2
    with pytest.raises(Exception, match="Bad Parameter"):
        vci.compute(load_candles("btc_usdt_1h"), block, {name: 1})
