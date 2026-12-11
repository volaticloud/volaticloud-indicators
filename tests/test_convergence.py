"""Warm-up means converged, not just non-NaN (volaticloud-indicators #11).

A block's lookback is the history before its first value: a host must load it
or the block cannot compute. A recursive block (EMA, Wilder's RSI and ATR,
MACD, ADX, Supertrend, SAR) has a value from there, but the value still
depends on where the loaded history starts, so a live bot (short history) and
a backtest (long history) disagree on early candles. Its convergence is the
history after which they agree within warmup.TOLERANCE. Both are measured here
against what the block computes, never trusted.
"""

import numpy as np
import pandas as pd
import pytest
import talib
from candles import load_candles

import volaticloud_indicators as vci
from volaticloud_indicators import registry
from volaticloud_indicators.registry import Entry, Lookback, Output, Param
from volaticloud_indicators.warmup import measure_convergence


def _random_walk(n: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    close = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, n)))
    open_ = np.r_[close[0], close[:-1]]
    return pd.DataFrame(
        {
            "date": pd.date_range("2024-01-01", periods=n, freq="1h", tz="UTC"),
            "open": open_,
            "high": np.maximum(open_, close) * (1 + rng.uniform(0, 0.01, n)),
            "low": np.minimum(open_, close) * (1 - rng.uniform(0, 0.01, n)),
            "close": close,
            "volume": rng.uniform(100, 1000, n),
        }
    )


# Seeds the declarations were not fitted on (they were fitted on 5081 and 11).
FRAMES = {"rw-29": _random_walk(6000, 29), "rw-4242": _random_walk(6000, 4242)}
STARTS = (7, 333, 1500)


def corners(entry):
    """Deterministic samples (#11 item 4): the defaults, then each period
    parameter at its minimum, midpoint and maximum with the others at their
    defaults; under each option of a select parameter the declarations choose
    by (the Moving Average's type), since each is a calculation of its own."""
    periods = [p for p in entry.params if p.period]
    base = {p.name: int(p.default) for p in periods}
    samples = [base]
    for p in periods:
        for v in (int(p.min), (int(p.min) + int(p.max)) // 2, int(p.max)):
            samples.append({**base, p.name: v})
    chooser = next((lb.param for lb in (entry.lookback, entry.convergence) if lb and lb.param), None)
    if chooser is None:
        yield from samples
        return
    for option in next(p for p in entry.params if p.name == chooser).options:
        for params in samples:
            yield {**params, chooser: option}


# Convergence is measured on the platform engine, Freqtrade 2026.11 (TA-Lib
# 0.8), for every block: one that declares none must have converged at its
# lookback. On TA-Lib 0.6 (2025.10) only the recursive blocks, those that
# declare a convergence, are held to it: a window (SMA, Bollinger Bands)
# converges at its lookback by construction, and 0.6's running sums read float
# noise there (Bollinger Bands at period 2) that is no start-point difference.
# 0.6 also refuses a period of 1, as tests/test_lookahead.py records.
PLATFORM_TALIB = tuple(int(x) for x in talib.__version__.split(".")[:2]) >= (0, 8)


def _computable(params):
    return PLATFORM_TALIB or 1 not in params.values()


def _indicators():
    return [
        b.entry.id
        for b in registry.all_blocks()
        if b.entry.kind == "indicator"
        and b.entry.lookback
        and (PLATFORM_TALIB or b.entry.convergence is not None or b.entry.cumulative)
    ]


@pytest.mark.parametrize("block_id", _indicators())
def test_a_block_converges_within_its_declared_convergence(block_id):
    block = registry.get(block_id)
    entry = block.entry
    for params in filter(_computable, corners(entry)):
        declared = entry.converged_need(params)
        assert declared >= entry.lookback.need(params), f"{block_id} {params}: converges before its first value"
        for name, df in FRAMES.items():
            got = measure_convergence(block, df, params, STARTS, diff=entry.cumulative)
            assert got <= declared, f"{block_id} {params} on {name}: converges at {got}, declares {declared}"


# Convergence a period does not drive: SAR settles at a trend reversal, from
# about 30 candles at its defaults to about 650 at its slowest settings, so it
# declares that worst case for every setting.
FIXED_WORST_CASE = {"SAR"}
# KAMA's settling grows ever more slowly with its period (measured: about 15
# periods at 20, under 4 at 500), so no linear declaration is both safe at 20
# and tight at 500: it declares the safe line.
CONCAVE = "KAMA"


@pytest.mark.parametrize("block_id", [b for b in _indicators() if b not in FIXED_WORST_CASE])
def test_a_declared_convergence_is_not_wasteful(block_id):
    """Startup candles cost history an exchange may not have: a declaration
    is at most twice the measured need, plus 100 candles."""
    block = registry.get(block_id)
    entry = block.entry
    for params in filter(_computable, corners(entry)):
        declared = entry.converged_need(params)
        got = max(measure_convergence(block, df, params, STARTS, diff=entry.cumulative) for df in FRAMES.values())
        if got <= entry.lookback.need(params):
            # A setting where the recursion has no effect: STOCH_RSI with k 1
            # places the RSI in a one-candle range, whatever its history.
            continue
        if CONCAVE in (block_id, params.get("type")):
            continue
        assert declared <= 2 * got + 100, f"{block_id} {params}: declares {declared}, converges at {got}"


def test_a_cumulative_block_converges_only_in_its_changes():
    """OBV and A/D are running totals from the first candle loaded: their
    level never converges, only their changes do."""
    df = FRAMES["rw-29"]
    for block_id in ("OBV", "AD"):
        block = registry.get(block_id)
        assert block.entry.cumulative
        assert measure_convergence(block, df, {}, STARTS) > len(df) - STARTS[-1] - 10
        assert measure_convergence(block, df, {}, STARTS, diff=True) == 0
    assert [b.entry.id for b in registry.all_blocks() if b.entry.cumulative] == ["OBV", "AD"]


def test_scales_multiply_a_stages_periods():
    lb = Lookback(stages=(("fast", "slow"), ("signal",)), scales=((8, 8), (5,)), candles=1)
    assert lb.need({"fast": 12, "slow": 26, "signal": 9}) == 8 * 26 + 5 * 9 + 1


def test_a_cumulative_block_declares_no_convergence():
    with pytest.raises(ValueError, match="cumulative"):
        Entry(
            id="X",
            kind="indicator",
            category="test",
            params=(Param("period", "int", 5, 1, 10, period=True),),
            outputs=(Output("x", ""),),
            lookback=Lookback(),
            convergence=Lookback(stages=(("period",),)),
            cumulative=True,
        )


def test_scales_match_the_stages_shape():
    with pytest.raises(ValueError, match="scales"):
        Entry(
            id="X",
            kind="indicator",
            category="test",
            params=(Param("period", "int", 5, 1, 10, period=True),),
            outputs=(Output("x", ""),),
            lookback=Lookback(stages=(("period",),)),
            convergence=Lookback(stages=(("period",),), scales=((2, 3),)),
        )


def test_the_catalog_exports_convergence_and_cumulative():
    blocks = {b["id"]: b for b in vci.catalog()["blocks"]}
    assert blocks["SMA"]["convergence"] is None
    assert blocks["EMA"]["convergence"]["stages"] == [["period"]]
    assert blocks["OBV"]["cumulative"] is True and blocks["SMA"]["cumulative"] is False
    assert blocks["MACD"]["lookback"]["scales"] == [[1, 1], [1]]


# Session blocks (#11 item 2): their warm-up is whole sessions, which a host
# converts to candles counting a month as 31 days. Measured on frames that
# start at different offsets into a session.


def _candles(days: int, start: str, minutes: int) -> pd.DataFrame:
    df = _random_walk(days * 24 * 60 // minutes, 77)
    df["date"] = pd.date_range(start, periods=len(df), freq=f"{minutes}min", tz="UTC")
    return df


SESSION_HOURS = {"day": 24, "week": 7 * 24, "month": 31 * 24}


@pytest.mark.parametrize("minutes", [15, 60, 240])
@pytest.mark.parametrize("block_id", ["VWAP_SESSION", "PIVOT_SESSION"])
@pytest.mark.parametrize("anchor", ["day", "week", "month"])
def test_a_session_block_is_whole_within_its_declared_sessions(block_id, anchor, minutes):
    """Measured on 15m, 1h and 4h candles, from frames that start on a session
    boundary, just after one and mid-way through: from the declared sessions
    on, every value is the full-history value (never short), and the latest
    first value comes within the last declared session (never a session too
    long)."""
    block = registry.get(block_id)
    per_hour = 60 // minutes if minutes <= 60 else 1 / (minutes // 60)
    declared = int(block.entry.warmup.sessions * SESSION_HOURS[anchor] * per_hour)
    session = int(SESSION_HOURS[anchor] * per_hour)
    # 2025-01-01 is a Wednesday: the first week and month boundaries come later.
    full = _candles(200, "2025-01-01 00:00", minutes)
    offsets = sorted({int(h * per_hour) for h in (0, 1, 13, 24 * 3 + 5, 24 * 5, 24 * 17 + 11, 24 * 30 + 23)})
    latest_first = 0
    for offset in offsets:
        assert measure_convergence(block, full, {"anchor": anchor}, (offset,)) <= declared, (anchor, offset)
        sub = vci.compute(full.iloc[offset:].reset_index(drop=True), block_id, {"anchor": anchor})
        valid = sub.notna().all(axis=1).to_numpy()
        assert valid[declared:].all(), (anchor, offset)
        latest_first = max(latest_first, int(valid.argmax()))
    assert latest_first > declared - session, f"{block_id} {anchor}: first value by {latest_first}, declares {declared}"


def test_the_default_sample_of_every_block_computes():
    """#11 item 3: the lookback test skipped a sample that raised, so a block
    that never computed passed. Every block computes at its defaults."""
    df = load_candles("btc_usdt_1h")
    for block_id in vci.block_ids():
        vci.compute(df, block_id, {})
