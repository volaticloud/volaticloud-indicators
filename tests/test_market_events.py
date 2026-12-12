"""The Market event contract (volaticloud-indicators #9).

A Market event is only known once later candles confirm it. Its confirmation
delay is the candles between the event and the candle that confirms it, and it
may depend on a parameter (a swing confirmed after `right` candles). Its
signal is stamped on the confirmation candle, never the event candle, and its
levels hold the value of the latest event that set them.
"""

import json

import pytest

import volaticloud_indicators as vci
from volaticloud_indicators import registry
from volaticloud_indicators.registry import ConfirmationDelay, Entry, Lookback, Output, Param


def _signal():
    return Output(key="signal", field="", range=(-1, 1))


def _right(default=2):
    return Param("right", "int", default, 1, 10, period=True)


def _event(**kwargs):
    base = {
        "id": "X",
        "kind": "market_event",
        "params": (_right(),),
        "outputs": (_signal(), Output(key="price", field="price", pane="price")),
        "directions": ("bullish", "bearish"),
        "lookback": Lookback(stages=(("right",),)),
        "confirmation_delay": ConfirmationDelay(param="right"),
    }
    base.update(kwargs)
    base.setdefault("category", registry.KIND_CATEGORY.get(base["kind"], "trend"))
    return Entry(**base)


def test_a_confirmation_delay_may_be_a_parameter():
    e = _event()
    assert e.confirmation_delay.delay({"right": 3}) == 3
    assert (
        _event(confirmation_delay=ConfirmationDelay(candles=1, param="right")).confirmation_delay.delay({"right": 3})
        == 4
    )
    assert _event(confirmation_delay=ConfirmationDelay(candles=2)).confirmation_delay.delay({"right": 9}) == 2


@pytest.mark.parametrize(
    ("delay", "message"),
    [
        (ConfirmationDelay(param="nope"), "confirmation_delay.param"),
        (ConfirmationDelay(candles=-1), "confirmation_delay"),
        (3, "confirmation_delay"),
    ],
)
def test_a_confirmation_delay_names_an_int_parameter_of_the_block(delay, message):
    with pytest.raises(ValueError, match=message):
        _event(confirmation_delay=delay)


def test_a_select_parameter_cannot_set_the_delay():
    anchor = Param("side", "select", "a", options=("a", "b"))
    with pytest.raises(ValueError, match="confirmation_delay.param"):
        _event(params=(_right(), anchor), confirmation_delay=ConfirmationDelay(param="side"))


def test_the_catalog_exports_the_delay_as_candles_and_param():
    from volaticloud_indicators.catalog import _entry

    assert _entry(_event())["confirmation_delay"] == {"candles": 0, "param": "right"}
    assert _entry(_event(confirmation_delay=ConfirmationDelay(candles=1)))["confirmation_delay"] == {
        "candles": 1,
        "param": None,
    }


def test_blocks_other_than_market_events_export_no_delay():
    for b in json.loads(vci.export_catalog())["blocks"]:
        if b["kind"] != "market_event":
            assert b["confirmation_delay"] is None, b["id"]


def test_a_market_event_cannot_declare_an_output_key_twice():
    price = Output(key="price", field="price", pane="price")
    with pytest.raises(ValueError, match="output key"):
        _event(outputs=(_signal(), price, Output(key="price", field="price2", pane="price")))


def test_a_market_event_cannot_declare_two_signals():
    with pytest.raises(ValueError, match="output key"):
        _event(outputs=(_signal(), _signal()))


def test_two_outputs_cannot_share_a_field():
    """The field is the column a generated strategy writes: two outputs on one
    field would overwrite each other."""
    with pytest.raises(ValueError, match="field"):
        _event(outputs=(_signal(), Output(key="a", field="x", pane="price"), Output(key="b", field="x", pane="price")))


def test_signal_is_reserved_for_patterns_and_market_events():
    """An indicator's output named signal would read as a detection."""
    with pytest.raises(ValueError, match="reserved"):
        Entry(
            id="X",
            kind="indicator",
            category="trend",
            params=(),
            outputs=(Output(key="signal", field=""),),
            lookback=Lookback(),
        )


def test_only_macd_and_ppo_keep_an_indicator_output_keyed_signal():
    """MACD's and PPO's signal lines were published under that key before it was reserved."""
    keyed = [
        b["id"]
        for b in json.loads(vci.export_catalog())["blocks"]
        if b["kind"] == "indicator" and any(o["key"] == "signal" for o in b["outputs"])
    ]
    assert sorted(keyed) == ["MACD", "PPO"]


# Level semantics (#9 item 3). A swing-low fixture with right = 2: candle t is
# a swing low when its low is below the two candles either side; it is known on
# candle t + 2, the confirmation candle, and its level is the swing's low.

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from volaticloud_indicators.events import find_event_violations  # noqa: E402
from volaticloud_indicators.lookahead import find_lookahead  # noqa: E402
from volaticloud_indicators.registry import Block  # noqa: E402

LOWS = [10, 9, 8, 9, 10, 11, 10, 7, 8, 10, 10, 9, 10, 11, 12]
# Swing lows: candle 2 (8) and candle 7 (7), confirmed on candles 4 and 9;
# candle 11 (9) is a swing low confirmed on 13.
WANT_SIGNAL = [0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 1, 0]
WANT_PRICE = [None, None, None, None, 8, 8, 8, 8, 8, 7, 7, 7, 7, 9, 9]


def _frame():
    low = np.array(LOWS, dtype=float)
    return pd.DataFrame(
        {
            "date": pd.date_range("2025-01-01", periods=len(low), freq="1h", tz="UTC"),
            "open": low + 1,
            "high": low + 2,
            "low": low,
            "close": low + 1,
            "volume": 1.0,
        }
    )


def _swing_lows(df, right, stamp_on_event=False, clear_after=None):
    low = df["low"].to_numpy(dtype=float)
    n = len(low)
    signal = np.zeros(n)
    price = np.full(n, np.nan)
    last = np.nan
    for c in range(n):  # c: the candle being closed
        t = c - right
        if t - right >= 0 and all(low[t] < low[t - i] and low[t] < low[t + i] for i in range(1, right + 1)):
            signal[t if stamp_on_event else c] = 1
            last = low[t]
        price[c] = last
        if clear_after is not None and c >= clear_after:
            price[c] = np.nan
    return pd.DataFrame({"signal": signal, "price": price}, index=df.index)


def _block(fn):
    return Block(entry=_event(directions=("bullish",)), fn=fn)


HONEST = _block(lambda df, p: _swing_lows(df, p["right"]))


def test_a_market_event_is_stamped_on_its_confirmation_candle_and_its_level_holds():
    out = HONEST.fn(_frame(), {"right": 2})
    assert out["signal"].tolist() == WANT_SIGNAL
    assert [None if np.isnan(v) else v for v in out["price"]] == WANT_PRICE
    assert find_event_violations(HONEST, _frame(), {}) == []
    assert find_lookahead(HONEST, _frame(), {}) == []


def test_stamping_on_the_event_candle_is_look_ahead():
    """Stamped on the swing candle itself, the signal reads two later candles."""
    early = _block(lambda df, p: _swing_lows(df, p["right"], stamp_on_event=True))
    assert find_lookahead(early, _frame(), {})


def test_a_level_cleared_between_events_is_refused():
    cleared = _block(lambda df, p: _swing_lows(df, p["right"], clear_after=6))
    violations = find_event_violations(cleared, _frame(), {})
    assert violations and all("price" in v for v in violations)


def test_a_signal_outside_the_directions_is_refused():
    bearish = _block(lambda df, p: _swing_lows(df, p["right"]).assign(signal=lambda o: -o["signal"]))
    assert any("direction" in v for v in find_event_violations(bearish, _frame(), {}))


def test_a_missing_signal_is_refused():
    """A signal reads 0 where nothing is known, never NaN."""
    nan_signal = _block(
        lambda df, p: _swing_lows(df, p["right"]).assign(signal=lambda o: o["signal"].replace(0, np.nan))
    )
    assert any("NaN" in v for v in find_event_violations(nan_signal, _frame(), {}))


@pytest.mark.parametrize("block_id", [b for b in vci.block_ids() if vci.registry.get(b).entry.kind == "market_event"])
def test_every_market_event_keeps_the_level_contract(block_id):
    from candles import DETECTION_CANDLE_SETS, load_candles
    from samples import with_options

    block = vci.registry.get(block_id)
    for params in with_options(block.entry):
        for name in DETECTION_CANDLE_SETS:
            assert find_event_violations(block, load_candles(name), params) == [], (block_id, name, params)


def test_a_level_cleared_on_an_event_candle_is_refused():
    """Never cleared: not even on a candle where the signal fires."""

    def clears_on_second_event(df, p):
        out = _swing_lows(df, p["right"])
        out.loc[9, "price"] = np.nan
        return out

    violations = find_event_violations(_block(clears_on_second_event), _frame(), {})
    assert any("cleared" in v for v in violations)


# Fires both ways: schema 4 carries one signal, so a candle that confirms a
# bullish and a bearish event at once reads 0 and moves no level (#9 review).
TWO_WAY = _event(outputs=(_signal(), Output("low", "low", pane="price"), Output("high", "high", pane="price")))
BOTH_AT = 3


def _two_way(levels_move_on_both: bool):
    def fn(df, p):
        nan = np.nan
        low = [nan, 5, 5, 5, 5, 5]
        high = [nan, nan, nan, nan, 9, 9]
        if levels_move_on_both:
            low[BOTH_AT], high[BOTH_AT] = 4, 8
        return pd.DataFrame({"signal": [0, 1, 0, 0, -1, 0], "low": low, "high": high}, index=df.index)

    return Block(entry=TWO_WAY, fn=fn)


def test_a_candle_that_fires_both_ways_reads_0_and_moves_no_level():
    frame = _frame().iloc[:6]
    assert find_event_violations(_two_way(levels_move_on_both=False), frame, {}) == []
    violations = find_event_violations(_two_way(levels_move_on_both=True), frame, {})
    assert any(v.startswith("low changes on candles [3]") for v in violations), violations
    assert any(v.startswith("high changes on candles [3]") for v in violations), violations


# Output roles (#9 review): what a reader does with an output is its role, not
# its key, so zones, event-anchored lines and a second signal can come later
# without a new schema.


def test_every_output_has_a_role_by_its_kind():
    for b in json.loads(vci.export_catalog())["blocks"]:
        roles = [o["role"] for o in b["outputs"]]
        if b["kind"] == "indicator":
            # MACD's and PPO's outputs keyed signal are lines: their key is
            # grandfathered, their role is not a detection.
            assert set(roles) == {"line"}, b["id"]
        elif b["kind"] == "pattern":
            assert roles == ["signal"], b["id"]
        else:
            assert roles.count("signal") == 1, b["id"]
            assert set(roles) <= {"signal", "level", "line"}, b["id"]


def test_a_market_events_outputs_other_than_its_signal_are_levels_unless_declared():
    e = _event()
    assert [o.role for o in e.outputs] == ["signal", "level"]
    assert [o.key for o in e.levels()] == ["price"]
    line = _event(outputs=(_signal(), Output(key="price", field="price", pane="price", role="line")))
    assert [o.role for o in line.outputs] == ["signal", "line"]
    assert line.levels() == ()


@pytest.mark.parametrize(
    "kwargs, error",
    [
        ({"outputs": (_signal(), Output(key="price", field="price", role="signal"))}, "one signal"),
        ({"outputs": (Output(key="signal", field="", range=(-1, 1), role="level"),)}, "signal"),
        ({"outputs": (_signal(), Output(key="price", field="price", role="zone"))}, "role"),
    ],
)
def test_roles_are_checked(kwargs, error):
    with pytest.raises(ValueError, match=error):
        _event(**kwargs)


def test_an_indicator_declares_only_lines():
    with pytest.raises(ValueError, match="line"):
        Entry(
            id="X",
            kind="indicator",
            category="trend",
            params=(),
            outputs=(Output(key="x", field="", role="level"),),
            lookback=Lookback(),
        )


def test_every_block_is_in_a_category_a_picker_has_a_section_for():
    """A host's picker lists blocks under fixed sections; a block in a category
    it does not know would never be shown. A Pattern is in patterns and a
    Market event in market_events, so each kind has its own section."""
    for b in registry.all_blocks():
        e = b.entry
        assert e.category in registry.CATEGORIES, e.id
        assert (e.kind == "pattern") == (e.category == "patterns"), e.id
        assert (e.kind == "market_event") == (e.category == "market_events"), e.id


def test_a_category_must_be_one_of_the_known_ones():
    with pytest.raises(ValueError, match="category"):
        Entry(
            id="X",
            kind="indicator",
            category="structure",
            params=(),
            outputs=(Output("x", ""),),
            lookback=Lookback(candles=1),
        )
