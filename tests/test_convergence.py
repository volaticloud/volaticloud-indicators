"""Warm-up means converged, not just non-NaN (volaticloud-indicators #11).

A block's lookback is the history before its first value: a host must load it
or the block cannot compute. A recursive block (EMA, Wilder's RSI and ATR,
MACD, ADX, Supertrend, SAR) has a value from there, but the value still
depends on where the loaded history starts, so a live bot (short history) and
a backtest (long history) disagree on early candles. Its convergence is the
history after which they agree within warmup.TOLERANCE. Both are measured here
against what the block computes, never trusted.
"""

import functools
import itertools
import json

import numpy as np
import pandas as pd
import pytest
import talib
from candles import load_candles
from samples import convergence_samples, mid_grid

import volaticloud_indicators as vci
from volaticloud_indicators import registry
from volaticloud_indicators.registry import PERCENTILE_MAX_CANDLES, Entry, Lookback, Output, Param
from volaticloud_indicators.warmup import measure_convergence


def _random_walk(n: int, seed: int, sigma: float = 0.01, drift: float = 0.0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    close = 100 * np.exp(np.cumsum(rng.normal(drift, sigma, n)))
    open_ = np.r_[close[0], close[:-1]]
    return pd.DataFrame(
        {
            "date": pd.date_range("2024-01-01", periods=n, freq="1h", tz="UTC"),
            "open": open_,
            "high": np.maximum(open_, close) * (1 + rng.uniform(0, sigma, n)),
            "low": np.minimum(open_, close) * (1 - rng.uniform(0, sigma, n)),
            "close": close,
            "volume": rng.uniform(100, 1000, n),
        }
    )


# Ten frames (#16 review): real BTC/USDT candles, and random walks of seeds the
# declarations were not fitted on, calm, ordinary and wild, flat and trending
# (a trend is where a trailing stop holds longest). Starts are where a shorter
# history begins; the BTC frame is 500 candles, so its own are earlier.
FRAMES = {
    "btc_usdt_1h": (load_candles("btc_usdt_1h"), (7, 100, 250)),
    **{
        f"rw-{seed}-{sigma}-{drift}": (_random_walk(9000, seed, sigma, drift), (7, 333, 1500))
        for seed, sigma, drift in (
            (29, 0.01, 0.0),
            (4242, 0.01, 0.0),
            (7, 0.002, 0.0),
            (8, 0.002, 0.0003),
            (9, 0.03, 0.0),
            (10, 0.03, -0.0003),
            (11, 0.01, 0.0003),
            (12, 0.01, -0.0003),
            (13, 0.005, 0.0),
        )
    },
}


# Twenty more walks (#16 review, final round), each measured with random
# mid-grid parameters: corners bound the parameter space but not every point
# in it, and one frame per sample keeps the run short. Seeds, volatility and
# drift vary together; starts are dense enough to catch a late settle.
MID_FRAMES = [
    (
        _random_walk(9000, 600 + i, (0.002, 0.005, 0.01, 0.03)[i % 4], (0.0, 0.0003, -0.0003, 0.0, 0.0)[i % 5]),
        (7, 111, 333, 777, 1500),
    )
    for i in range(20)
]
MID_SAMPLES = 30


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
        if b.entry.kind != "pattern"
        and b.entry.lookback
        and (PLATFORM_TALIB or b.entry.convergence is not None or b.entry.cumulative)
    ]


@functools.cache
def measured(block_id):
    """(params, frame, measured convergence, declared) at every corner on
    every frame, and at MID_SAMPLES random mid-grid settings, each on one of
    MID_FRAMES."""
    block = registry.get(block_id)
    entry = block.entry
    rows = []
    for params in filter(_computable, convergence_samples(entry)):
        declared = entry.converged_need(params)
        for name, (df, starts) in FRAMES.items():
            got = measure_convergence(block, df, params, starts, diff=entry.cumulative)
            rows.append((params, name, got, declared))
    for i, params in enumerate(filter(_computable, mid_grid(entry, MID_SAMPLES))):
        df, starts = MID_FRAMES[i % len(MID_FRAMES)]
        got = measure_convergence(block, df, params, starts, diff=entry.cumulative)
        rows.append((params, f"mid-{i % len(MID_FRAMES)}", got, entry.converged_need(params)))
    return rows


@pytest.mark.parametrize("block_id", _indicators())
def test_a_block_converges_within_its_declared_convergence(block_id):
    entry = registry.get(block_id).entry
    for params, name, got, declared in measured(block_id):
        assert declared >= entry.lookback.need(params), f"{block_id} {params}: converges before its first value"
        assert got <= declared, f"{block_id} {params} on {name}: converges at {got}, declares {declared}"


# Convergence no formula bounds. SAR settles at a trend reversal, and the
# trailing Supertrend and PMAX when their line flips: heavy-tailed
# first-passage times, each declared as a percentile, not a bound (twice the
# worst seen over 200 seeds with dense starts). DIVERGENCE compares a swing
# with the one before it, up to max_gap candles back: the history must hold
# that one, though in market data it is usually much closer. STRUCTURE carries
# the latest unbroken swing and the last break's direction, and QFL its active
# base: how soon they settle depends on how often the market swings.
# LAGUERRE_RSI's rate is gamma, not a period, so it declares the worst
# gamma's. Each is held to "never short" only, not to tightness.
FIXED_WORST_CASE = {"SAR", "SUPERTREND_TRAILING", "DIVERGENCE", "STRUCTURE", "QFL", "LAGUERRE_RSI", "PMAX", "SSL"}


@pytest.mark.parametrize("block_id", sorted(FIXED_WORST_CASE))
def test_a_percentile_declaration_stays_within_what_a_host_can_load(block_id):
    """A declaration no formula bounds is a percentile, and never asks for more
    than PERCENTILE_MAX_CANDLES at any setting, every select option
    included: most exchanges serve no more history at startup."""
    entry = registry.get(block_id).entry
    numeric = [p for p in entry.params if p.type in ("int", "float") and p.max is not None]
    selects = [p for p in entry.params if p.type == "select" and not p.column]
    names = [p.name for p in numeric + selects]
    for combo in itertools.product(*[(p.min, p.max) for p in numeric], *[p.options for p in selects]):
        params = {p.name: p.default for p in entry.params} | dict(zip(names, combo, strict=True))
        assert entry.converged_need(params) <= PERCENTILE_MAX_CANDLES, (block_id, params)


# A floor a declaration carries for histories these frames do not have: ADX at
# a short period reads DX at 0 or 100 for long runs on a very calm history (191
# candles measured at period 2 on the review's 0.05% walk). Tightness is judged
# without it.
FLOOR = {"ADX": 200}
# KAMA's settling grows ever more slowly with its period (measured: about 15
# periods at 20, under 4 at 500), so no linear declaration is both safe at 20
# and tight at 500: it declares the safe line.
CONCAVE = "KAMA"


@pytest.mark.parametrize("block_id", [b for b in _indicators() if b not in FIXED_WORST_CASE])
def test_a_declared_convergence_is_not_wasteful(block_id):
    """Startup candles cost history an exchange may not have: a declaration
    is at most twice the measured need, plus 100 candles."""
    entry = registry.get(block_id).entry
    worst = {}
    for params, name, got, declared in measured(block_id):
        if name.startswith("mid-"):
            # Measured on one frame each, so no worst case to judge waste by.
            continue
        key = tuple(sorted(params.items()))
        worst[key] = (params, max(got, worst.get(key, (None, 0, 0))[1]), declared)
    for params, got, declared in worst.values():
        if got <= entry.lookback.need(params):
            # A setting where the recursion has no effect: STOCH_RSI with k 1
            # places the RSI in a one-candle range, whatever its history.
            continue
        if CONCAVE in (block_id, params.get("type")):
            continue
        assert declared - FLOOR.get(block_id, 0) <= 2 * got + 100, (
            f"{block_id} {params}: declares {declared}, converges at {got}"
        )


def test_a_cumulative_block_converges_only_in_its_changes():
    """OBV and A/D are running totals from the first candle loaded: their
    level never converges, only their changes do."""
    df, starts = FRAMES["rw-29-0.01-0.0"]
    for block_id in ("OBV", "AD"):
        block = registry.get(block_id)
        assert block.entry.cumulative
        assert measure_convergence(block, df, {}, starts) > len(df) - starts[-1] - 10
        assert measure_convergence(block, df, {}, starts, diff=True) == 0
    assert [b.entry.id for b in registry.all_blocks() if b.entry.cumulative] == ["OBV", "AD"]


def test_scales_multiply_a_stages_periods():
    lb = Lookback(stages=(("fast", "slow"), ("signal",)), scales=((8, 8), (5,)), candles=1)
    assert lb.need({"fast": 12, "slow": 26, "signal": 9}) == 8 * 26 + 5 * 9 + 1


def test_a_cumulative_block_declares_no_convergence():
    with pytest.raises(ValueError, match="cumulative"):
        Entry(
            id="X",
            kind="indicator",
            category="trend",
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
            category="trend",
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
@pytest.mark.parametrize("block_id", ["VWAP_SESSION", "PIVOT_SESSION", "VWAP_BANDS", "SESSION_LEVELS"])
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


# --- the kind of a convergence declaration (VolatiCloud #5120) ---------------------

# The declarations that are a percentile, not a bound: a heavy-tailed
# first-passage time (a reversal, a flip, a base cracking) no formula bounds,
# so a history can settle later than they say. The rest of FIXED_WORST_CASE
# (DIVERGENCE, STRUCTURE, LAGUERRE_RSI) declare a measured worst case with a
# margin: a bound, held to "never short" but not to tightness.
PERCENTILE = {"SAR", "SUPERTREND_TRAILING", "SSL", "QFL", "PMAX"}


def test_every_convergence_declares_its_kind():
    doc = json.loads(vci.export_catalog())
    for entry in doc["blocks"]:
        if entry["convergence"] is None:
            continue
        assert entry["convergence"]["kind"] in ("bound", "percentile"), entry["id"]


def test_the_percentile_declarations_are_the_ones_no_formula_bounds():
    doc = json.loads(vci.export_catalog())
    percentile = {b["id"] for b in doc["blocks"] if (b["convergence"] or {}).get("kind") == "percentile"}
    assert percentile == PERCENTILE
    assert percentile <= FIXED_WORST_CASE, "a percentile is never held to tightness"


def test_a_block_held_to_tightness_declares_a_bound():
    doc = json.loads(vci.export_catalog())
    for b in doc["blocks"]:
        if b["convergence"] is not None and b["id"] not in FIXED_WORST_CASE:
            assert b["convergence"]["kind"] == "bound", b["id"]


def test_a_percentile_needs_a_convergence():
    with pytest.raises(ValueError, match="percentile"):
        Entry(
            id="X",
            kind="indicator",
            category="trend",
            params=(),
            outputs=(Output("x", ""),),
            lookback=Lookback(candles=1),
            convergence_kind="percentile",
        )
