"""What 1.1 adds to catalog.json, inside schema 4: the categories a picker
lists blocks under (VolatiCloud #5187) and the windows whose order a block's
meaning depends on (VolatiCloud #5204). Both are keys a reader of 4 may
ignore, so schema_version stays 4."""

import json

import numpy as np
import pandas as pd
import pytest

import volaticloud_indicators as vci
from volaticloud_indicators import registry
from volaticloud_indicators.registry import Entry, Lookback, Output, Param


def _doc() -> dict:
    return json.loads(vci.export_catalog())


# --- Categories (#5187) -----------------------------------------------------


def test_AT_FU_5187_the_catalog_publishes_its_categories_in_palette_order():
    doc = _doc()
    assert doc["schema_version"] == 4
    keys = [c["key"] for c in doc["categories"]]
    assert keys == ["trend", "momentum", "volatility", "volume", "patterns", "market_events"]
    orders = [c["order"] for c in doc["categories"]]
    assert orders == sorted(orders) and len(set(orders)) == len(orders)


def test_every_category_carries_its_icon_key_and_texts():
    for c in _doc()["categories"]:
        # 1.1's keys, all of them; 1.2 adds palette (test_catalog_1_2.py), and a
        # later minor may add more, which a reader ignores.
        assert set(c) >= {"key", "order", "icon", "label", "description", "i18n"}, c
        assert c["i18n"] == {
            "label": f"indicators.categories.{c['key']}.label",
            "description": f"indicators.categories.{c['key']}.description",
        }
        for k in ("key", "icon", "label", "description"):
            assert isinstance(c[k], str) and c[k], (c["key"], k)
        assert isinstance(c["order"], int)


def test_every_block_is_in_a_published_category():
    doc = _doc()
    keys = {c["key"] for c in doc["categories"]}
    assert {b["category"] for b in doc["blocks"]} <= keys


def test_every_published_category_offers_a_block():
    doc = _doc()
    offered = {b["category"] for b in doc["blocks"] if not b["legacy"]}
    assert [c["key"] for c in doc["categories"] if c["key"] not in offered] == []


def test_the_registry_reads_its_categories_from_the_one_table():
    assert registry.CATEGORIES == tuple(c.key for c in registry.CATEGORY_SPECS)
    assert set(registry.KIND_CATEGORY.values()) <= set(registry.CATEGORIES)


# --- Ordered windows (#5204) ------------------------------------------------


ORDERED = {
    "MACD": [["fast", "slow"]],
    "PPO": [["fast", "slow"]],
    "ADOSC": [["fast", "slow"]],
    "ULTOSC": [["fast", "medium", "slow"]],
}


def test_AT_FU_5204_the_four_blocks_declare_their_window_order():
    blocks = {b["id"]: b for b in _doc()["blocks"]}
    assert {i: blocks[i]["ordered"] for i in ORDERED} == ORDERED
    others = {i: b["ordered"] for i, b in blocks.items() if i not in ORDERED and b["ordered"]}
    assert others == {}, "only the four blocks declare an order"


def test_every_block_carries_the_ordered_key():
    assert all(isinstance(b["ordered"], list) for b in _doc()["blocks"])


def _int(name, default, lo=1, hi=100):
    return Param(name, "int", default, lo, hi, period=True)


@pytest.mark.parametrize(
    "params, ordered, message",
    [
        ((_int("fast", 2), _int("slow", 5)), (("fast",),), "two"),
        ((_int("fast", 2), _int("slow", 5)), (("fast", "nope"),), "nope"),
        ((_int("fast", 2), _int("slow", 5)), (("fast", "fast"),), "twice"),
        ((_int("fast", 5), _int("slow", 2)), (("fast", "slow"),), "default"),
        ((_int("fast", 2), _int("slow", 2)), (("fast", "slow"),), "default"),
        (
            (_int("fast", 2), Param("slow", "float", 5.0, 1, 10, decimals=1)),
            (("fast", "slow"),),
            "int",
        ),
    ],
)
def test_the_registry_refuses_an_ordered_chain_it_cannot_hold(params, ordered, message):
    with pytest.raises(ValueError, match=message):
        Entry(
            id="X",
            kind="indicator",
            category="trend",
            params=params,
            outputs=(Output("v", ""),),
            lookback=Lookback(candles=1),
            ordered=ordered,
        )


def _candles(n=300, seed=7):
    rng = np.random.default_rng(seed)
    close = 100 + np.cumsum(rng.normal(0, 1, n))
    high = close + rng.uniform(0, 1, n)
    low = close - rng.uniform(0, 1, n)
    return pd.DataFrame({"open": close, "high": high, "low": low, "close": close, "volume": rng.uniform(1, 10, n)})


@pytest.mark.parametrize(
    "block_id, params",
    [
        ("MACD", {"fast": 26, "slow": 12}),
        ("PPO", {"fast": 20, "slow": 20}),
        ("ADOSC", {"fast": 10, "slow": 3}),
        ("ULTOSC", {"fast": 28, "medium": 14, "slow": 7}),
    ],
)
def test_the_order_is_declared_never_enforced_by_compute(block_id, params):
    """A strategy saved with fast >= slow keeps computing as it did (#5204):
    the host refuses the value on the next edit; compute() never does."""
    out = vci.compute(_candles(), block_id, params)
    assert len(out) == 300
