"""Candle Patterns (#5104 in the monorepo).

A Pattern's one output, signal, reads +1 on a candle where a bullish form of
it completes, -1 where a bearish one does, 0 elsewhere. directions says which
of the two it can fire in; a pattern with none (Doji, and the candle types
whose TA-Lib sign is only the candle's colour: Spinning Top, Marubozu) fires
+1, read as "detected", with no direction.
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
    # Wave 1d (#5114): the rest of TA-Lib's candle patterns.
    "CDL_TWO_CROWS": ("CDL2CROWS", ("bearish",)),
    "CDL_THREE_BLACK_CROWS": ("CDL3BLACKCROWS", ("bearish",)),
    "CDL_THREE_INSIDE": ("CDL3INSIDE", ("bullish", "bearish")),
    "CDL_THREE_LINE_STRIKE": ("CDL3LINESTRIKE", ("bullish", "bearish")),
    "CDL_THREE_OUTSIDE": ("CDL3OUTSIDE", ("bullish", "bearish")),
    "CDL_THREE_STARS_IN_SOUTH": ("CDL3STARSINSOUTH", ("bullish",)),
    "CDL_THREE_WHITE_SOLDIERS": ("CDL3WHITESOLDIERS", ("bullish",)),
    "CDL_ABANDONED_BABY": ("CDLABANDONEDBABY", ("bullish", "bearish")),
    "CDL_ADVANCE_BLOCK": ("CDLADVANCEBLOCK", ("bearish",)),
    "CDL_BELT_HOLD": ("CDLBELTHOLD", ("bullish", "bearish")),
    "CDL_BREAKAWAY": ("CDLBREAKAWAY", ("bullish", "bearish")),
    "CDL_CLOSING_MARUBOZU": ("CDLCLOSINGMARUBOZU", ()),
    "CDL_CONCEALING_BABY_SWALLOW": ("CDLCONCEALBABYSWALL", ("bullish",)),
    "CDL_COUNTERATTACK": ("CDLCOUNTERATTACK", ("bullish", "bearish")),
    "CDL_DARK_CLOUD_COVER": ("CDLDARKCLOUDCOVER", ("bearish",)),
    "CDL_DOJI_STAR": ("CDLDOJISTAR", ("bullish", "bearish")),
    "CDL_DRAGONFLY_DOJI": ("CDLDRAGONFLYDOJI", ()),
    "CDL_EVENING_DOJI_STAR": ("CDLEVENINGDOJISTAR", ("bearish",)),
    "CDL_GAP_SIDE_BY_SIDE_WHITE": ("CDLGAPSIDESIDEWHITE", ("bullish", "bearish")),
    "CDL_GRAVESTONE_DOJI": ("CDLGRAVESTONEDOJI", ()),
    "CDL_HANGING_MAN": ("CDLHANGINGMAN", ("bearish",)),
    "CDL_HARAMI": ("CDLHARAMI", ("bullish", "bearish")),
    "CDL_HARAMI_CROSS": ("CDLHARAMICROSS", ("bullish", "bearish")),
    "CDL_HIGH_WAVE": ("CDLHIGHWAVE", ()),
    "CDL_HIKKAKE": ("CDLHIKKAKE", ("bullish", "bearish")),
    "CDL_HIKKAKE_MODIFIED": ("CDLHIKKAKEMOD", ("bullish", "bearish")),
    "CDL_HOMING_PIGEON": ("CDLHOMINGPIGEON", ("bullish",)),
    "CDL_IDENTICAL_THREE_CROWS": ("CDLIDENTICAL3CROWS", ("bearish",)),
    "CDL_IN_NECK": ("CDLINNECK", ("bearish",)),
    "CDL_INVERTED_HAMMER": ("CDLINVERTEDHAMMER", ("bullish",)),
    "CDL_KICKING": ("CDLKICKING", ("bullish", "bearish")),
    "CDL_KICKING_BY_LENGTH": ("CDLKICKINGBYLENGTH", ("bullish", "bearish")),
    "CDL_LADDER_BOTTOM": ("CDLLADDERBOTTOM", ("bullish",)),
    "CDL_LONG_LEGGED_DOJI": ("CDLLONGLEGGEDDOJI", ()),
    "CDL_LONG_LINE": ("CDLLONGLINE", ()),
    "CDL_MARUBOZU": ("CDLMARUBOZU", ()),
    "CDL_MATCHING_LOW": ("CDLMATCHINGLOW", ("bullish",)),
    "CDL_MAT_HOLD": ("CDLMATHOLD", ("bullish",)),
    "CDL_MORNING_DOJI_STAR": ("CDLMORNINGDOJISTAR", ("bullish",)),
    "CDL_ON_NECK": ("CDLONNECK", ("bearish",)),
    "CDL_PIERCING": ("CDLPIERCING", ("bullish",)),
    "CDL_RICKSHAW_MAN": ("CDLRICKSHAWMAN", ()),
    "CDL_RISING_FALLING_THREE_METHODS": ("CDLRISEFALL3METHODS", ("bullish", "bearish")),
    "CDL_SEPARATING_LINES": ("CDLSEPARATINGLINES", ("bullish", "bearish")),
    "CDL_SHORT_LINE": ("CDLSHORTLINE", ()),
    "CDL_SPINNING_TOP": ("CDLSPINNINGTOP", ()),
    "CDL_STALLED_PATTERN": ("CDLSTALLEDPATTERN", ("bearish",)),
    "CDL_STICK_SANDWICH": ("CDLSTICKSANDWICH", ("bullish",)),
    "CDL_TAKURI": ("CDLTAKURI", ("bullish",)),
    "CDL_TASUKI_GAP": ("CDLTASUKIGAP", ("bullish", "bearish")),
    "CDL_THRUSTING": ("CDLTHRUSTING", ("bearish",)),
    "CDL_TRISTAR": ("CDLTRISTAR", ("bullish", "bearish")),
    "CDL_UNIQUE_THREE_RIVER": ("CDLUNIQUE3RIVER", ("bullish",)),
    "CDL_UPSIDE_GAP_TWO_CROWS": ("CDLUPSIDEGAP2CROWS", ("bearish",)),
    "CDL_GAP_THREE_METHODS": ("CDLXSIDEGAP3METHODS", ("bullish", "bearish")),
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
    sign = np.sign(raw.to_numpy()).astype(float)
    # A pattern with no direction reads "detected" (+1) wherever TA-Lib fires,
    # whatever sign TA-Lib gives it (a colour-only candle type's is the colour).
    np.testing.assert_array_equal(got.to_numpy(), sign if directions else np.abs(sign))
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


def test_every_ta_lib_candle_pattern_is_one_pattern_block():
    """Wave 1d (VolatiCloud #5114): all of TA-Lib's candle patterns, each one
    Pattern block, none twice."""
    functions = sorted(f for f in talib.get_functions() if f.startswith("CDL"))
    assert len(functions) == 61
    assert sorted(fn for fn, _ in PATTERNS.values()) == functions
    patterns = [b for b in json.loads(vci.export_catalog())["blocks"] if b["kind"] == "pattern"]
    assert sorted(b["id"] for b in patterns) == sorted(PATTERNS)


def test_a_pattern_cites_its_ta_lib_function_and_any_penetration():
    entries = _entries()
    for block_id, (function, _) in PATTERNS.items():
        assert entries[block_id]["source"].startswith(f"TA-Lib {function}"), block_id
    for block_id, pen in [
        ("CDL_ABANDONED_BABY", "0.3"),
        ("CDL_DARK_CLOUD_COVER", "0.5"),
        ("CDL_EVENING_DOJI_STAR", "0.3"),
        ("CDL_MAT_HOLD", "0.5"),
        ("CDL_MORNING_DOJI_STAR", "0.3"),
    ]:
        assert f"penetration {pen}" in entries[block_id]["source"], block_id


def test_three_line_strike_states_its_direction_convention():
    """TA-Lib reads +1 for three white candles then a black strike, and -1 for
    three black then a white one; Bulkowski names these the other way round,
    so the catalog text says which one a signal means (#18)."""
    source = _entries()["CDL_THREE_LINE_STRIKE"]["source"]
    assert "+1 is three white candles then a black strike" in source
    assert "-1 is three black candles then a white strike" in source
    assert "Bulkowski" in source


def test_three_line_strike_fires_as_its_source_says():
    """The convention the text states, on the windows that fire it."""
    df = load_candles("patterns")
    signal = vci.compute(df, "CDL_THREE_LINE_STRIKE", {})["signal"].to_numpy()
    white = (df["close"] > df["open"]).to_numpy()
    black = (df["close"] < df["open"]).to_numpy()
    for i in np.flatnonzero(signal):
        three = slice(i - 3, i)
        if signal[i] > 0:
            assert white[three].all() and black[i], i
        else:
            assert black[three].all() and white[i], i


def confirmed_after_each_formation(df, function):
    """For each direction, the candles up to the first hikkake function forms
    in, then one candle that closes 1% past every high (bullish) or low
    (bearish) before it, which confirms it. On patterns.csv Hikkake Modified
    forms in both directions but is never confirmed (#18)."""
    raw = getattr(talib, function)(df["open"], df["high"], df["low"], df["close"]).to_numpy()
    for sign in (1, -1):
        f = int(np.flatnonzero(np.sign(raw) == sign)[0])
        head = df.iloc[: f + 1]
        last = head["close"].iloc[-1]
        target = head["high"].max() * 1.01 if sign > 0 else head["low"].min() * 0.99
        confirm = {
            "date": head["date"].iloc[-1] + pd.Timedelta(hours=1),
            "open": last,
            "high": max(last, target),
            "low": min(last, target),
            "close": target,
            "volume": 1.0,
        }
        yield sign, pd.concat([head, pd.DataFrame([confirm])], ignore_index=True)


@pytest.mark.parametrize(
    ("block_id", "function"), [("CDL_HIKKAKE", "CDLHIKKAKE"), ("CDL_HIKKAKE_MODIFIED", "CDLHIKKAKEMOD")]
)
def test_a_confirmed_hikkake_reads_as_its_direction(block_id, function):
    """TA-Lib marks a hikkake +-100 where it forms and +-200 on the candle that
    confirms it; both read as their direction, on the candle TA-Lib marks."""
    frames = [("patterns", load_candles("patterns"))]
    frames += [
        (f"confirmed {s:+d}", df) for s, df in confirmed_after_each_formation(load_candles("patterns"), function)
    ]
    confirmed = set()
    for name, df in frames:
        raw = getattr(talib, function)(df["open"], df["high"], df["low"], df["close"]).to_numpy()
        confirmed |= set(raw[np.abs(raw) == 200])
        got = vci.compute(df, block_id, {})["signal"].to_numpy()
        np.testing.assert_array_equal(got, np.sign(raw), err_msg=f"{block_id} on {name}")
    assert confirmed == {200.0, -200.0}, f"fixture: a {function} is confirmed in both directions"


@pytest.mark.parametrize("block_id", PATTERNS)
def test_every_pattern_fires_in_every_direction_on_the_pattern_candles(block_id):
    """Without this a pattern that never fires passes its look-ahead check and
    freezes zeros as golden values (#5114 review: 29 of the 55 did, on the
    ordinary candle sets)."""
    _, directions = PATTERNS[block_id]
    signal = vci.compute(load_candles("patterns"), block_id, {})["signal"]
    for d in directions or ("detected",):
        assert (signal == (-1 if d == "bearish" else 1)).any(), f"{block_id} never fires {d}"


@pytest.mark.parametrize("block_id", PATTERNS)
def test_no_pattern_reads_a_later_candle_on_the_pattern_candles(block_id):
    """test_lookahead.py checks the first 300 candles of each set; here every
    pattern is checked on the whole pattern set, where each one fires."""
    assert not find_lookahead(vci.registry.get(block_id), load_candles("patterns"), {}), block_id


COLOUR_ONLY = (
    "CDL_SPINNING_TOP",
    "CDL_MARUBOZU",
    "CDL_CLOSING_MARUBOZU",
    "CDL_LONG_LINE",
    "CDL_SHORT_LINE",
    "CDL_HIGH_WAVE",
)


@pytest.mark.parametrize("block_id", COLOUR_ONLY)
def test_a_colour_only_candle_type_has_no_direction(block_id):
    """Product decision (VolatiCloud #5081, decision 28): TA-Lib's sign for
    these is the colour of the candle (measured: equal on every firing), not a
    reversal or continuation, so they declare no directions and are offered
    as "detected" only, as Doji is."""
    fn, _ = PATTERNS[block_id]
    df = load_candles("patterns")
    raw = getattr(talib, fn)(df["open"], df["high"], df["low"], df["close"]).to_numpy()
    colour = np.where(df["close"].to_numpy() >= df["open"].to_numpy(), 1.0, -1.0)  # TA-Lib: white if close >= open
    fired = raw != 0
    assert fired.any() and (np.sign(raw[fired]) == colour[fired]).all(), f"fixture: {fn} signs the colour"
    assert _entries()[block_id]["directions"] == []
    got = vci.compute(df, block_id, {})["signal"].to_numpy()
    np.testing.assert_array_equal(got, fired.astype(float))
