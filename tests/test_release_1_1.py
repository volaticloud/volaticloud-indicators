"""What 1.1 added is frozen for the rest of 1.x, as 1.0's fields are
(VolatiCloud #5187, #5204).

tests/contract/1.1.json records the two additions as 1.1.0 published them:
the categories (key, order, icon and i18n keys; their English texts are
texts, which a patch may fix) and each block's ordered windows. A later 1.x
may add a category, or declare the windows of a block it adds; it may not
remove or rename a category, move or redraw one, change the keys its texts
are found at, or change which windows an existing block orders: a host
refuses saves by them, so a new chain on an old block would narrow what a
stored strategy may be edited to. The file's sha256 is pinned here."""

import copy
import hashlib
import json
from pathlib import Path

import pytest

import volaticloud_indicators as vci
from volaticloud_indicators import registry
from volaticloud_indicators.registry import Category

ROOT = Path(__file__).parent.parent
CONTRACT_PATH = ROOT / "tests" / "contract" / "1.1.json"
CONTRACT = json.loads(CONTRACT_PATH.read_text())
CONTRACT_SHA256 = "b8b863c6282992e0219bf6d767d77553c758a2794554f202229f17e30a6161f1"


def _doc():
    return json.loads(vci.export_catalog())


def violations_1_1(doc, contract=CONTRACT):
    out = []
    cats = {c["key"]: c for c in doc["categories"]}
    for key, was in contract["categories"].items():
        if key not in cats:
            out.append(f"category {key} is gone")
            continue
        for field in ("order", "icon", "i18n"):
            if cats[key][field] != was[field]:
                out.append(f"category {key} changed {field}")
    blocks = {b["id"]: b for b in doc["blocks"]}
    for block_id, was in contract["ordered"].items():
        if block_id in blocks and blocks[block_id]["ordered"] != was:
            out.append(f"{block_id} changed its ordered windows")
    return out


def test_the_1_1_contract_file_is_the_one_1_1_published():
    assert hashlib.sha256(CONTRACT_PATH.read_bytes()).hexdigest() == CONTRACT_SHA256, (
        "tests/contract/1.1.json changed: it is the 1.1 promise, never regenerated"
    )


def _assert_the_1_1_contract_covers(doc):
    # The contract's categories are a subset of the live ones, in the same
    # order: a later 1.x may add a category (README), never drop one.
    live = [c["key"] for c in doc["categories"]]
    assert [k for k in live if k in CONTRACT["categories"]] == list(CONTRACT["categories"])


def test_the_1_1_contract_covers_every_category_and_block():
    doc = _doc()
    _assert_the_1_1_contract_covers(doc)
    assert len(CONTRACT["ordered"]) == 114
    assert {k: v for k, v in CONTRACT["ordered"].items() if v} == {
        "MACD": [["fast", "slow"]],
        "PPO": [["fast", "slow"]],
        "ADOSC": [["fast", "slow"]],
        "ULTOSC": [["fast", "medium", "slow"]],
    }


def test_a_minor_that_adds_a_category_still_keeps_the_1_1_contract():
    # volaticloud-indicators#22: README says a 1.x minor may add a category,
    # so the contract test must still pass once one is added.
    doc = _doc()
    doc["categories"].append(
        {
            "key": "added_in_a_minor",
            "order": max(c["order"] for c in doc["categories"]) + 1,
            "icon": "other",
            "label": "Added",
            "description": "A category a later 1.x adds.",
            "i18n": {"label": "x.label", "description": "x.description"},
        }
    )
    _assert_the_1_1_contract_covers(doc)
    assert violations_1_1(doc) == []


def test_this_release_keeps_the_1_1_contract():
    assert violations_1_1(_doc()) == []


def _cat(doc, key):
    return next(c for c in doc["categories"] if c["key"] == key)


def _block(doc, block_id):
    return next(b for b in doc["blocks"] if b["id"] == block_id)


BREAKS = [
    (lambda d: d.update(categories=[c for c in d["categories"] if c["key"] != "volume"]), "category volume is gone"),
    (lambda d: _cat(d, "trend").update(order=99), "category trend changed order"),
    (lambda d: _cat(d, "trend").update(icon="other"), "category trend changed icon"),
    (lambda d: _cat(d, "trend")["i18n"].update(label="x.label"), "category trend changed i18n"),
    (lambda d: _block(d, "MACD").update(ordered=[]), "MACD changed its ordered windows"),
    (lambda d: _block(d, "RSI").update(ordered=[["period", "period"]]), "RSI changed its ordered windows"),
]


@pytest.mark.parametrize(("breaks", "reported"), BREAKS, ids=[r for _, r in BREAKS])
def test_the_1_1_contract_catches_each_way_of_breaking_it(breaks, reported):
    doc = copy.deepcopy(_doc())
    breaks(doc)
    assert reported in violations_1_1(doc)


def test_adding_a_category_or_changing_its_text_is_not_a_break():
    doc = copy.deepcopy(_doc())
    lunar = {"key": "lunar", "order": 70, "icon": "moon", "label": "L", "description": "D", "i18n": {}}
    doc["categories"].append(lunar)
    _cat(doc, "trend").update(label="Trend direction", description="Which way the market is going")
    assert violations_1_1(doc) == []


def test_the_registry_refuses_two_categories_in_one_palette_place():
    specs = (*registry.CATEGORY_SPECS, Category("lunar", 10, "moon", "Lunar", "Moon phases", "categorical-7"))
    with pytest.raises(ValueError, match="order 10"):
        registry.check_categories(specs)
    with pytest.raises(ValueError, match="trend"):
        registry.check_categories((*registry.CATEGORY_SPECS, Category("trend", 70, "t", "T", "D", "categorical-8")))
    registry.check_categories(registry.CATEGORY_SPECS)
