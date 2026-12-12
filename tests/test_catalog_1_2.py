"""What 1.2 adds to catalog.json, inside schema 4: each category's colour
(VolatiCloud #5224). A host coloured its categories by their place in the
list, so a reordered or inserted category recoloured every one after it; the
catalog now names each category's colour, and a host reads it. A reader of 4
may ignore the key, so schema_version stays 4."""

import copy
import hashlib
import json
import re
from pathlib import Path

import pytest

import volaticloud_indicators as vci
from volaticloud_indicators import registry
from volaticloud_indicators.registry import Category


def _doc() -> dict:
    return json.loads(vci.export_catalog())


def test_AT_FU_5224_every_category_names_its_colour():
    # The colours VolatiCloud's console drew these categories in before 1.2,
    # so reading them from the catalog changes no badge.
    assert {c["key"]: c["color"] for c in _doc()["categories"]} == {
        "trend": "#2196F3",
        "momentum": "#FF9800",
        "volatility": "#9C27B0",
        "volume": "#00BCD4",
        "patterns": "#8D6E63",
        "market_events": "#5C6BC0",
    }


def test_AT_FU_5224_a_colour_belongs_to_its_category_not_its_place():
    # Reordering the table moves no category's colour.
    before = {c.key: c.color for c in registry.CATEGORY_SPECS}
    after = {c.key: c.color for c in reversed(registry.CATEGORY_SPECS)}
    assert before == after


def test_every_colour_is_a_hex_rgb():
    for c in _doc()["categories"]:
        assert re.fullmatch(r"#[0-9A-F]{6}", c["color"]), c


@pytest.mark.parametrize(
    ("specs", "message"),
    [
        (
            (
                Category("a", 10, "a", "A", "A", "#2196F3"),
                Category("b", 20, "b", "B", "B", "#2196F3"),
            ),
            "colour",
        ),
        ((Category("a", 10, "a", "A", "A", "blue"),), "#RRGGBB"),
        ((Category("a", 10, "a", "A", "A", "#2196f3"),), "#RRGGBB"),
    ],
)
def test_the_registry_refuses_a_shared_or_malformed_colour(specs, message):
    # Two categories in one colour cannot be told apart in a palette.
    with pytest.raises(ValueError, match=message):
        registry.check_categories(specs)


# --- The 1.2 contract --------------------------------------------------------
# tests/contract/1.2.json records each category's colour as 1.2.0 published it.
# A later 1.x may add a category with a colour of its own; it may not change
# an existing category's colour, which would recolour a host's badges as a
# reorder used to. The file's sha256 is pinned: it is never regenerated.

CONTRACT_PATH = Path(__file__).parent / "contract" / "1.2.json"
CONTRACT = json.loads(CONTRACT_PATH.read_text())
CONTRACT_SHA256 = "b93d459b911330e3c26048ef8dba3da4ac26206305f63553fc0f7e7eaf7a700e"


def violations_1_2(doc, contract=CONTRACT):
    colors = {c["key"]: c.get("color") for c in doc["categories"]}
    return [
        f"category {key} changed its color"
        for key, was in contract["colors"].items()
        if key in colors and colors[key] != was
    ]


def test_the_1_2_contract_file_is_the_one_1_2_published():
    assert hashlib.sha256(CONTRACT_PATH.read_bytes()).hexdigest() == CONTRACT_SHA256, (
        "tests/contract/1.2.json changed: it is the 1.2 promise, never regenerated"
    )


def test_the_live_catalog_keeps_the_1_2_contract():
    doc = _doc()
    assert violations_1_2(doc) == []
    assert set(CONTRACT["colors"]) <= {c["key"] for c in doc["categories"]}


def test_a_changed_colour_breaks_the_1_2_contract_and_a_new_category_does_not():
    doc = copy.deepcopy(_doc())
    doc["categories"].append({"key": "lunar", "order": 70, "color": "#000001"})
    assert violations_1_2(doc) == []
    next(c for c in doc["categories"] if c["key"] == "volume")["color"] = "#000002"
    assert violations_1_2(doc) == ["category volume changed its color"]
