"""1.0: the interface is stable (VolatiCloud #5120).

Three things hold the promise README's "Stability and versioning" makes:

- the public names are exactly the ones it lists;
- every block 1.0 published keeps its id, kind, parameters and outputs
  (tests/contract/1.0.json, written once at 1.0 and never regenerated);
- the counts a page states per kind come from the catalog, never typed.
"""

import json
import re
import tomllib
from pathlib import Path

import volaticloud_indicators as vci

ROOT = Path(__file__).parent.parent
CONTRACT = json.loads((ROOT / "tests" / "contract" / "1.0.json").read_text())


def _doc():
    return json.loads(vci.export_catalog())


def test_version_is_1_0_and_says_it_is_stable():
    assert vci.__version__ == "1.0.0"
    classifiers = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]["classifiers"]
    assert "Development Status :: 5 - Production/Stable" in classifiers


def test_changelog_opens_with_this_version():
    first = next(line for line in (ROOT / "CHANGELOG.md").read_text().splitlines() if line.startswith("## "))
    assert first == f"## {vci.__version__}"


def test_the_public_names_are_the_ones_the_readme_promises():
    assert sorted(vci.__all__) == sorted(
        [
            "BuildingBlockError",
            "ParameterError",
            "UnknownBlockError",
            "__version__",
            "block_ids",
            "catalog",
            "compute",
            "counts",
            "export_catalog",
        ]
    )
    readme = (ROOT / "README.md").read_text()
    for name in vci.__all__:
        assert f"`{name}" in readme, f"README's stability section does not name {name}"


# --- the contract freeze ------------------------------------------------------


def test_every_1_0_block_keeps_its_id_and_kind():
    blocks = {b["id"]: b for b in _doc()["blocks"]}
    for block_id, frozen in CONTRACT["blocks"].items():
        assert block_id in blocks, f"{block_id} was published in 1.0 and is gone: that is a major release"
        assert blocks[block_id]["kind"] == frozen["kind"], block_id


def test_every_1_0_parameter_keeps_its_name_type_and_default():
    blocks = {b["id"]: b for b in _doc()["blocks"]}
    for block_id, frozen in CONTRACT["blocks"].items():
        params = {p["name"]: p for p in blocks[block_id]["params"]}
        for name, (ptype, default) in frozen["params"].items():
            assert name in params, f"{block_id}.{name} was published in 1.0 and is gone"
            assert params[name]["type"] == ptype, f"{block_id}.{name} changed type"
            assert params[name]["default"] == default, f"{block_id}.{name} changed its default, so its values"


def test_every_1_0_output_keeps_its_key_and_role():
    blocks = {b["id"]: b for b in _doc()["blocks"]}
    for block_id, frozen in CONTRACT["blocks"].items():
        outputs = {o["key"]: o["role"] for o in blocks[block_id]["outputs"]}
        for key, role in frozen["outputs"].items():
            assert key in outputs, f"{block_id} output {key} was published in 1.0 and is gone"
            assert outputs[key] == role, f"{block_id} output {key} changed role"


def test_a_1_0_block_is_never_un_legacied():
    """Legacy is one-way: a frozen id does not come back to the picker."""
    blocks = {b["id"]: b for b in _doc()["blocks"]}
    for block_id, frozen in CONTRACT["blocks"].items():
        if frozen["legacy"]:
            assert blocks[block_id]["legacy"], block_id


def test_the_catalog_shape_is_the_one_1_0_froze():
    assert _doc()["schema_version"] == CONTRACT["schema_version"]


def test_the_contract_file_covers_the_whole_1_0_catalog():
    """Written from the 1.0 export: it froze every block there was, no fewer."""
    assert len(CONTRACT["blocks"]) == 114


# --- counts per kind -------------------------------------------------------------


def _calculations(block):
    """A block whose calculation a select chooses counts once per option."""
    lookback = block["lookback"] or {}
    return len(lookback["options"]) if "param" in lookback else 1


def test_counts_are_distinct_calculations_per_kind_without_legacy():
    expected = {"indicators": 0, "patterns": 0, "market_events": 0}
    plural = {"indicator": "indicators", "pattern": "patterns", "market_event": "market_events"}
    for b in _doc()["blocks"]:
        if not b["legacy"]:
            expected[plural[b["kind"]]] += _calculations(b)
    assert vci.counts() == expected


def test_the_moving_average_counts_as_its_eight_types():
    doc = _doc()
    indicator_blocks = sum(1 for b in doc["blocks"] if b["kind"] == "indicator" and not b["legacy"])
    assert vci.counts()["indicators"] == indicator_blocks + 7


def test_the_catalog_carries_the_counts():
    """A host reads the counts from catalog.json and never re-derives them."""
    assert _doc()["counts"] == vci.counts()


def test_the_counts_are_never_one_blended_total():
    assert set(vci.counts()) == {"indicators", "patterns", "market_events"}


def test_the_readme_states_the_counts_the_catalog_has():
    readme = (ROOT / "README.md").read_text()
    m = re.search(r"\*\*(\d+) indicators, (\d+) candle patterns and (\d+) market events\*\*", readme)
    assert m, "README's opening count sentence is missing"
    c = vci.counts()
    assert [int(g) for g in m.groups()] == [c["indicators"], c["patterns"], c["market_events"]]
