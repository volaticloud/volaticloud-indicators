"""Candle Patterns (#5104 in the monorepo).

A Pattern's one output, signal, reads +1 on a candle where a bullish form of
it completes, -1 where a bearish one does, 0 elsewhere. directions says which
of the two it can fire in; a pattern with none (Doji) fires +1, read as
"detected", with no direction.
"""

import json

import numpy as np
import pandas as pd
import pytest
import talib
import talib.abstract
from candles import CANDLE_SETS, load_candles

import volaticloud_indicators as vci
from volaticloud_indicators.lookahead import find_lookahead
from volaticloud_indicators.registry import KIND_CATEGORY, ConfirmationDelay, Entry, Lookback, Output

PATTERNS = {
    # id: (TA-Lib function, directions)
    "CDL_ENGULFING": ("CDLENGULFING", ("bullish", "bearish")),
    "CDL_HAMMER": ("CDLHAMMER", ("bullish",)),
    "CDL_SHOOTING_STAR": ("CDLSHOOTINGSTAR", ("bearish",)),
    "CDL_MORNING_STAR": ("CDLMORNINGSTAR", ("bullish",)),
    "CDL_EVENING_STAR": ("CDLEVENINGSTAR", ("bearish",)),
    "CDL_DOJI": ("CDLDOJI", ()),
}


def _entries():
    return {b["id"]: b for b in json.loads(vci.export_catalog())["blocks"]}


@pytest.mark.parametrize("block_id", PATTERNS)
def test_a_pattern_is_one_signal_with_its_directions(block_id):
    b = _entries()[block_id]
    assert b["kind"] == "pattern"
    assert b["category"] == "patterns"
    assert b["params"] == []
    assert [(o["key"], o["field"], o["range"], o["levels"], o["pane"]) for o in b["outputs"]] == [
        ("signal", "", [-1, 1], [], "own")
    ]
    assert b["directions"] == list(PATTERNS[block_id][1])
    assert b["confirmation_delay"] is None


def test_an_indicator_has_no_directions():
    assert _entries()["RSI"]["directions"] == []


@pytest.mark.parametrize("candle_set", CANDLE_SETS)
@pytest.mark.parametrize("block_id", PATTERNS)
def test_the_signal_is_the_sign_of_ta_libs_detection(block_id, candle_set):
    fn, directions = PATTERNS[block_id]
    df = load_candles(candle_set)
    got = vci.compute(df, block_id, {})["signal"]
    raw = getattr(talib, fn)(df["open"], df["high"], df["low"], df["close"])
    np.testing.assert_array_equal(got.to_numpy(), np.sign(raw.to_numpy()).astype(float))
    assert set(got.unique()) <= {-1.0, 0.0, 1.0}
    if "bullish" not in directions and directions:
        assert (got <= 0).all(), "a bearish-only pattern never reads +1"
    if "bearish" not in directions:
        assert (got >= 0).all(), "a pattern with no bearish form never reads -1"


def test_a_bullish_engulfing_reads_plus_one_on_its_second_candle():
    # Ten quiet red candles (one colour: no engulfing among them), then a red
    # candle whose body a green one engulfs.
    rows = [(100.5, 101, 99, 100)] * 10 + [(102, 102.5, 99.5, 100), (99.5, 103.5, 99, 103)]
    df = pd.DataFrame(rows, columns=["open", "high", "low", "close"])
    df["volume"] = 1.0
    df["date"] = pd.date_range("2025-01-01", periods=len(df), freq="1h", tz="UTC")
    signal = vci.compute(df, "CDL_ENGULFING", {})["signal"]
    assert signal.iloc[-1] == 1.0
    assert (signal.iloc[:-1] == 0).all()


def test_a_bearish_engulfing_reads_minus_one():
    # Quiet green candles, then a green candle a red one engulfs.
    rows = [(100, 101, 99, 100.5)] * 10 + [(100, 102.5, 99.5, 102), (102.5, 103, 98.5, 99)]
    df = pd.DataFrame(rows, columns=["open", "high", "low", "close"])
    df["volume"] = 1.0
    df["date"] = pd.date_range("2025-01-01", periods=len(df), freq="1h", tz="UTC")
    signal = vci.compute(df, "CDL_ENGULFING", {})["signal"]
    assert signal.iloc[-1] == -1.0
    assert (signal.iloc[:-1] == 0).all()


def _signal():
    return (Output(key="signal", field="", range=(-1, 1)),)


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"kind": "pattern", "outputs": (Output(key="value", field=""),)}, "one output, signal"),
        ({"kind": "pattern", "outputs": _signal(), "directions": ("up",)}, "directions"),
        (
            {"kind": "pattern", "outputs": _signal(), "confirmation_delay": ConfirmationDelay(candles=2)},
            "confirmation_delay",
        ),
        ({"kind": "indicator", "outputs": _signal(), "directions": ("bullish",)}, "directions"),
        ({"kind": "market_event", "outputs": _signal()}, "confirmation_delay"),
        (
            {
                "kind": "market_event",
                "outputs": (Output(key="low", field="low"),),
                "confirmation_delay": ConfirmationDelay(candles=2),
            },
            "signal",
        ),
    ],
)
def test_the_registry_holds_each_kind_to_its_contract(kwargs, message):
    with pytest.raises(ValueError, match=message):
        Entry(id="X", category=KIND_CATEGORY.get(kwargs["kind"], "trend"), params=(), **kwargs)


def test_a_market_event_has_a_signal_and_may_have_levels():
    e = Entry(
        id="X",
        kind="market_event",
        category="market_events",
        params=(),
        outputs=(*_signal(), Output(key="low", field="low", pane="price")),
        confirmation_delay=ConfirmationDelay(candles=2),
        directions=("bullish", "bearish"),
        lookback=Lookback(),
    )
    assert [o.key for o in e.levels()] == ["low"]


def _frame(rows):
    df = pd.DataFrame(rows, columns=["open", "high", "low", "close"])
    df["volume"] = 1.0
    df["date"] = pd.date_range("2025-01-01", periods=len(df), freq="1h", tz="UTC")
    return df


# Quiet candles with small bodies, against which TA-Lib measures "long" ones.
_QUIET = [(100, 100.6, 99.6, 100.2)] * 12
# A long red candle, a small one gapping below its body, a long green one
# closing deep into the first: a morning star; and its mirror.
_MORNING_STAR = [(110, 110.3, 99.8, 100), (99, 99.3, 98.5, 98.8), (99.5, 107.3, 99.3, 107)]
_EVENING_STAR = [(100, 110.2, 99.7, 110), (111, 111.4, 110.8, 111.2), (110.5, 110.7, 102.8, 103)]


def test_a_morning_star_reads_plus_one_on_its_third_candle():
    signal = vci.compute(_frame(_QUIET + _MORNING_STAR), "CDL_MORNING_STAR", {})["signal"]
    assert signal.iloc[-1] == 1.0
    assert (signal.iloc[:-1] == 0).all()


def test_an_evening_star_reads_minus_one_on_its_third_candle():
    signal = vci.compute(_frame(_QUIET + _EVENING_STAR), "CDL_EVENING_STAR", {})["signal"]
    assert signal.iloc[-1] == -1.0
    assert (signal.iloc[:-1] == 0).all()


def test_no_pattern_reads_a_later_candle_where_it_fires():
    # The candle sets never complete a morning or evening star, so the
    # look-ahead harness proves those two on a frame where they do.
    df = _frame(_QUIET + _MORNING_STAR + _QUIET + _EVENING_STAR + _QUIET)
    for block_id in PATTERNS:
        block = vci.registry.get(block_id)
        assert not find_lookahead(block, df, {}), block_id
    for block_id in ("CDL_MORNING_STAR", "CDL_EVENING_STAR"):
        assert (vci.compute(df, block_id, {})["signal"] != 0).any(), f"{block_id} fires in the frame"


@pytest.mark.parametrize("block_id", PATTERNS)
def test_a_pattern_declares_ta_libs_own_lookback(block_id):
    """A Pattern outputs 0, not NaN, before TA-Lib can see it, so its warm-up
    cannot be measured from its output: it is TA-Lib's own lookback, which a
    host loads before reading the pattern (VolatiCloud #5104 review)."""
    function, _ = PATTERNS[block_id]
    assert _entries()[block_id]["lookback"] == {
        "stages": [],
        "scales": [],
        "candles": talib.abstract.Function(function).lookback,
    }
