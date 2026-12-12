"""QFL base cracks and drawdown from the high (VolatiCloud #5118).

Demand: Gainium offers both, 3Commas runs a QFL bot, Bitsgap a QFL grid
(research/21-INDICATOR-CATALOG-2026-12.md, competitor table rows "QFL bases"
and "ATH drawdown").
"""

import numpy as np
import pandas as pd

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


def test_drawdown_is_the_close_below_the_highest_high_of_the_period():
    high = [10, 12, 11, 9, 13, 8]
    close = [9, 11, 10, 8, 12, 6.5]
    out = vci.compute(_frame(close, high=high, low=[c - 1 for c in close]), "ATH_DRAWDOWN", {"period": 3})
    # Highest highs over 3 candles: -, -, 12, 12, 13, 13.
    want = [None, None, (10 / 12 - 1) * 100, (8 / 12 - 1) * 100, (12 / 13 - 1) * 100, (6.5 / 13 - 1) * 100]
    got = out["drawdown"].tolist()
    assert np.isnan(got[0]) and np.isnan(got[1])
    np.testing.assert_allclose(got[2:], want[2:], rtol=1e-12)


# left = right = 2. Swing low at candle 3 (low 99.5), confirmed on candle 5.
# Highs reach 105.5 on candle 6: 6 % above the base, past the 5 % bounce, so
# 99.5 becomes the base on candle 6. Candle 9 closes 96, below 99.5 * 0.97 =
# 96.515: the base cracks, a bullish QFL signal. Candle 10 closes lower still:
# that base is spent.
QFL = [104, 102, 101, 100, 102, 103, 105, 101, 98, 96, 94, 95]


def test_a_qfl_base_cracks_once():
    out = vci.compute(_frame(QFL), "QFL", {"left": 2, "right": 2, "bounce": 5.0, "crack": 3.0})
    want = [0] * 12
    want[9] = 1
    assert out["signal"].tolist() == want
    got = [None if np.isnan(v) else v for v in out["base"]]
    assert got == [None] * 9 + [99.5, 99.5, 99.5]


def test_a_swing_low_without_its_bounce_is_no_base():
    out = vci.compute(_frame(QFL), "QFL", {"left": 2, "right": 2, "bounce": 7.0, "crack": 3.0})
    assert (out["signal"] == 0).all()


def test_a_shallow_drop_is_no_crack():
    out = vci.compute(_frame(QFL), "QFL", {"left": 2, "right": 2, "bounce": 5.0, "crack": 6.0})
    assert (out["signal"] == 0).all()


def test_qfl_is_a_bullish_market_event_stamped_on_the_cracking_candle():
    entry = vci.registry.get("QFL").entry
    assert entry.kind == "market_event"
    assert entry.directions == ("bullish",)
    assert entry.confirmation_delay.delay({"right": 9}) == 0
