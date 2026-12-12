"""What 1.2 adds to catalog.json, inside schema 4: each category's palette
slot (VolatiCloud #5224). A host coloured its categories by their place in the
list, so a reordered or inserted category recoloured every one after it. The
catalog now names the slot of the host's categorical palette each category is
drawn in ("categorical-3"): a semantic slot, never a colour, so the host
resolves it per theme and mode. A reader of 4 may ignore the key, so
schema_version stays 4."""

import copy
import hashlib
import json
from pathlib import Path

import pytest

import volaticloud_indicators as vci
from volaticloud_indicators import registry
from volaticloud_indicators.registry import Category


def _doc() -> dict:
    return json.loads(vci.export_catalog())


def test_AT_FU_5224_every_category_names_its_palette_slot():
    # The slots of the colours VolatiCloud's console drew these categories
    # in before 1.2, in its design system's categorical palette.
    assert {c["key"]: c["palette"] for c in _doc()["categories"]} == {
        "trend": "categorical-1",
        "momentum": "categorical-2",
        "volatility": "categorical-3",
        "volume": "categorical-4",
        "patterns": "categorical-5",
        "market_events": "categorical-6",
    }


def test_AT_FU_5224_a_slot_belongs_to_its_category_not_its_place():
    # Reordering the table moves no category's slot.
    before = {c.key: c.palette for c in registry.CATEGORY_SPECS}
    after = {c.key: c.palette for c in reversed(registry.CATEGORY_SPECS)}
    assert before == after


@pytest.mark.parametrize(
    ("specs", "message"),
    [
        (
            (
                Category("a", 10, "a", "A", "A", "categorical-1"),
                Category("b", 20, "b", "B", "B", "categorical-1"),
            ),
            "already has palette slot",
        ),
        ((Category("a", 10, "a", "A", "A", "categorical-13"),), "categorical-1 to categorical-12"),
        ((Category("a", 10, "a", "A", "A", "categorical-0"),), "categorical-1 to categorical-12"),
        ((Category("a", 10, "a", "A", "A", "#2196F3"),), "categorical-1 to categorical-12"),
    ],
)
def test_the_registry_refuses_a_shared_or_out_of_range_slot(specs, message):
    with pytest.raises(ValueError, match=message):
        registry.check_categories(specs)


def test_every_slot_from_1_to_12_is_accepted():
    specs = tuple(Category(f"c{i}", i, "x", "X", "X", f"categorical-{i}") for i in range(1, 13))
    registry.check_categories(specs)


# --- The 1.2 contract --------------------------------------------------------
# tests/contract/1.2.json records each category's slot as 1.2.0 published it.
# A later 1.x may add a category in a free slot; it may not move an existing
# category's slot, which would recolour a host's badges as a reorder used to.
# The file's sha256 is pinned: it is never regenerated.

CONTRACT_PATH = Path(__file__).parent / "contract" / "1.2.json"
CONTRACT = json.loads(CONTRACT_PATH.read_text())
CONTRACT_SHA256 = "787eb2169cc1a76e83d87f60b4a0b5a3fbf9665aa16247e18801e78fefcecd82"


def violations_1_2(doc, contract=CONTRACT):
    slots = {c["key"]: c.get("palette") for c in doc["categories"]}
    return [
        f"category {key} changed its palette slot"
        for key, was in contract["palette"].items()
        if key in slots and slots[key] != was
    ]


def test_the_1_2_contract_file_is_the_one_1_2_published():
    assert hashlib.sha256(CONTRACT_PATH.read_bytes()).hexdigest() == CONTRACT_SHA256, (
        "tests/contract/1.2.json changed: it is the 1.2 promise, never regenerated"
    )


def test_the_live_catalog_keeps_the_1_2_contract():
    doc = _doc()
    assert violations_1_2(doc) == []
    assert set(CONTRACT["palette"]) <= {c["key"] for c in doc["categories"]}


def test_a_moved_slot_breaks_the_1_2_contract_and_a_new_category_does_not():
    doc = copy.deepcopy(_doc())
    doc["categories"].append({"key": "lunar", "order": 70, "palette": "categorical-7"})
    assert violations_1_2(doc) == []
    next(c for c in doc["categories"] if c["key"] == "volume")["palette"] = "categorical-8"
    assert violations_1_2(doc) == ["category volume changed its palette slot"]
