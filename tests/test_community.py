"""PMAX, SSL channel, VFI and Laguerre RSI (VolatiCloud #5119).

Written clean-room from the published formulas, never from GPL code (decision
36 of #5081): each block's source cites its publication. Expectations are
worked by hand from those formulas on frames chosen so the arithmetic is
short.
"""

import numpy as np
import pandas as pd
import pytest

import volaticloud_indicators as vci


def _frame(close, high=None, low=None, volume=None):
    c = np.array(close, dtype=float)
    return pd.DataFrame(
        {
            "date": pd.date_range("2025-01-01", periods=len(c), freq="1h", tz="UTC"),
            "open": c,
            "high": c + 0.5 if high is None else np.array(high, dtype=float),
            "low": c - 0.5 if low is None else np.array(low, dtype=float),
            "close": c,
            "volume": 10.0 if volume is None else np.array(volume, dtype=float),
        }
    )


# Laguerre RSI (Ehlers, Cybernetic Analysis for Stocks and Futures, 2004,
# ch. 14). The four filters start at the first price.


def test_laguerre_rsi_by_hand():
    # gamma 0.5, closes 10 then 12:
    # L0 = 0.5 * 12 + 0.5 * 10 = 11
    # L1 = -0.5 * 11 + 10 + 0.5 * 10 = 9.5
    # L2 = -0.5 * 9.5 + 10 + 0.5 * 10 = 10.25
    # L3 = -0.5 * 10.25 + 10 + 0.5 * 10 = 9.875
    # CU = (11 - 9.5) + (10.25 - 9.875) = 1.875, CD = 10.25 - 9.5 = 0.75
    out = vci.compute(_frame([10, 12]), "LAGUERRE_RSI", {"gamma": 0.5})
    assert np.isnan(out["rsi"].iloc[0])
    assert out["rsi"].iloc[1] == pytest.approx(1.875 / 2.625, rel=1e-12)


def test_laguerre_rsi_is_one_on_a_steady_rise_and_zero_on_a_steady_fall():
    up = vci.compute(_frame(np.arange(10, 60, dtype=float)), "LAGUERRE_RSI", {})["rsi"]
    down = vci.compute(_frame(np.arange(60, 10, -1, dtype=float)), "LAGUERRE_RSI", {})["rsi"]
    assert (up.iloc[-10:] == 1).all()
    assert (down.iloc[-10:] == 0).all()


def test_laguerre_rsi_holds_where_nothing_moves():
    out = vci.compute(_frame([10, 12, 12, 12, 12]), "LAGUERRE_RSI", {"gamma": 0.0})["rsi"]
    # gamma 0: L0 is the price and each next filter the one before it a candle
    # earlier. The step up reads 1 while it passes through L1..L3; on candle 4
    # all four are 12, CU + CD = 0, and the value holds.
    assert out.tolist()[1:] == [1.0, 1.0, 1.0, 1.0]


# SSL channel (Beckers, "SSL Channel", TradingView 2016): the SMAs of the highs
# and the lows; the direction flips up on a close above the high SMA and down
# on a close below the low SMA, else holds; up and down swap with it.


def test_ssl_channel_by_hand():
    close = [10, 10, 12, 11, 8, 9]
    high = [11, 11, 13, 12, 9, 10]
    low = [9, 9, 11, 10, 7, 8]
    out = vci.compute(_frame(close, high, low), "SSL", {"period": 2})
    # SMA2 highs: -, 11, 12, 12.5, 10.5, 9.5; lows: -, 9, 10, 10.5, 8.5, 7.5.
    # Candle 1 closes 10, inside [9, 11]: no direction yet (0). Candle 2
    # closes 12 > 12? no; < 10? no: still none. Candle 3: 11 inside [10.5, 12.5].
    # Candle 4: 8 < 8.5: down. Candle 5: 9 inside [7.5, 9.5]: holds down.
    assert [None if np.isnan(v) else v for v in out["direction"]] == [None, 0, 0, 0, -1, -1]
    # Down: up is the low SMA, down the high SMA.
    assert out["up"].tolist()[4:] == [8.5, 7.5]
    assert out["down"].tolist()[4:] == [10.5, 9.5]


def test_ssl_channel_turns_up():
    close = [10, 10, 13]
    out = vci.compute(_frame(close, [11, 11, 14], [9, 9, 12]), "SSL", {"period": 2})
    # Candle 2: SMA2 high 12.5, close 13 above it: up; up is the high SMA.
    assert out["direction"].iloc[2] == 1
    assert out["up"].iloc[2] == 12.5 and out["down"].iloc[2] == 10.5


# VFI (Katsanos, "Using Money Flow to Stay with the Trend", Technical Analysis
# of Stocks & Commodities, June 2004).


def test_vfi_counts_volume_in_the_direction_of_money_flow():
    # A steady 1 % rise: every log change of the typical price is the same, so
    # its 30-candle deviation and the cutoff are 0, and every candle's flow is
    # up. Constant volume: the volume cap is 2.5 times the average, never hit,
    # so each candle adds its volume, and VFI = length * v / v = length.
    close = 100 * 1.01 ** np.arange(120)
    out = vci.compute(_frame(close, close * 1.001, close * 0.999), "VFI", {"length": 30, "ma_length": 5})
    np.testing.assert_allclose(out["vfi"].iloc[-10:], 30.0, rtol=1e-9)
    np.testing.assert_allclose(out["ma"].iloc[-10:], 30.0, rtol=1e-9)


@pytest.mark.parametrize("volume", [10.0, 0.3])
def test_vfi_is_undefined_where_no_volume_traded_and_recovers_after(volume):
    # VFI divides by the average volume of the previous length candles. Where
    # none traded the quotient is undefined: TA-Lib's running SMA leaves a
    # residue of about 1e-17 for a volume of 0.3 instead of 0, which would
    # read as noise over noise. Candles 120-199 trade nothing, so with length
    # 30 the average is 0 from candle 150 to 200. After volume resumes, VFI
    # returns to the steady rise's 30: the undefined stretch does not stop
    # the smoothing.
    close = 100 * 1.01 ** np.arange(320)
    vol = np.r_[np.full(120, volume), np.zeros(80), np.full(120, volume)]
    out = vci.compute(_frame(close, close * 1.001, close * 0.999, vol), "VFI", {"length": 30, "ma_length": 5})
    assert out["vfi"].iloc[150:201].isna().all()
    assert out["ma"].iloc[150:201].isna().all()
    assert out["vfi"].iloc[140:150].notna().all()
    np.testing.assert_allclose(out["vfi"].iloc[-10:], 30.0, rtol=1e-9)
    np.testing.assert_allclose(out["ma"].iloc[-10:], 30.0, rtol=1e-9)


def test_vfi_reads_a_steady_fall_as_outflow():
    close = 100 * 0.99 ** np.arange(120)
    out = vci.compute(_frame(close, close * 1.001, close * 0.999), "VFI", {"length": 30})
    np.testing.assert_allclose(out["vfi"].iloc[-10:], -30.0, rtol=1e-9)


# PMAX (Ozbilgic, "Profit Maximizer - PMax", TradingView 2020): a moving
# average of hl2 with an ATR stop that trails it, flipping side when the
# average crosses the opposite stop.


def test_pmax_by_hand():
    # SMA of hl2 over 2 candles; ATR over 1 candle is the true range.
    # multiplier 1.
    high = [11, 12, 13, 12, 9]
    low = [9, 10, 11, 10, 6]
    close = [10, 11, 12, 11, 8]
    out = vci.compute(_frame(close, high, low), "PMAX", {"length": 2, "period": 1, "multiplier": 1.0, "ma_type": "SMA"})
    # hl2: 10, 11, 12, 11, 7.5, so MAvg: -, 10.5, 11.5, 11.5, 9.25. True range
    # max(H - L, |H - Cprev|, |L - Cprev|): -, 2, 2, 2, 5 (|6 - 11|); TA-Lib's
    # ATR over 1 starts on candle 1.
    # Candle 1: long stop 10.5 - 2 = 8.5, short stop 12.5; the direction
    #   starts long.
    # Candle 2: long 9.5, MAvg 11.5 above the previous 8.5: max(9.5, 8.5) =
    #   9.5; short 13.5, 11.5 below the previous 12.5: min(13.5, 12.5) = 12.5.
    # Candle 3: the same MAvg and band: long 9.5, short 12.5. Long, PMAX 9.5.
    # Candle 4: MAvg 9.25 is below the previous long stop 9.5: short. Short
    #   stop 9.25 + 5 = 14.25, 9.25 below 12.5: min(14.25, 12.5) = 12.5.
    assert [None if np.isnan(v) else v for v in out["direction"]] == [None, 1, 1, 1, -1]
    assert [None if np.isnan(v) else v for v in out["pmax"]] == [None, 8.5, 9.5, 9.5, 12.5]
    assert [None if np.isnan(v) else v for v in out["mavg"]] == [None, 10.5, 11.5, 11.5, 9.25]


def test_every_average_starts_at_a_period_of_two():
    """Floor-safe: TA-Lib 0.6 (Freqtrade 2025.10) refuses an average of one
    candle, which is the price itself anyway."""
    for block_id, name in (("SSL", "period"), ("PMAX", "length"), ("VFI", "ma_length")):
        param = next(p for p in vci.registry.get(block_id).entry.params if p.name == name)
        assert param.min == 2, block_id


def test_laguerre_rsi_converges_within_its_declaration_at_the_slowest_gamma():
    # The shared convergence corners reach gamma's maximum too; this names the
    # slowest setting on its own.
    from test_convergence import FRAMES

    from volaticloud_indicators.warmup import measure_convergence

    block = vci.registry.get("LAGUERRE_RSI")
    params = {"gamma": 0.9, "source": "close"}
    declared = block.entry.converged_need(params)
    for frame, starts in FRAMES.values():
        assert measure_convergence(block, frame, params, starts) <= declared
