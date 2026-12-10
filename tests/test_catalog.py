"""The catalog: every building block's typed contract, exported as catalog.json."""

import json
from pathlib import Path

import volaticloud_indicators as vci

ROOT = Path(__file__).parent.parent


def test_committed_catalog_json_is_the_export():
    """catalog.json at the repo root is what export_catalog() produces now."""
    committed = (ROOT / "catalog.json").read_text()
    assert committed == vci.export_catalog(), (
        "catalog.json is stale: run `python -m volaticloud_indicators > catalog.json`"
    )


def test_catalog_names_the_package_version():
    assert json.loads(vci.export_catalog())["package_version"] == vci.__version__


def test_every_entry_is_well_formed():
    doc = json.loads(vci.export_catalog())
    ids = [b["id"] for b in doc["blocks"]]
    assert len(ids) == len(set(ids)), "duplicate block id"
    for b in doc["blocks"]:
        assert b["kind"] in ("indicator", "pattern", "market_event"), b["id"]
        assert b["outputs"], f"{b['id']} has no outputs"
        assert b["i18n"]["name"] and b["i18n"]["description"], b["id"]
        if b["legacy"]:
            assert b["replaced_by"] in ids, f"legacy {b['id']} must point at its replacement"
        for p in b["params"]:
            if p["type"] in ("int", "float"):
                assert p["min"] <= p["default"] <= p["max"], f"{b['id']}.{p['name']} default outside bounds"
                if p["optimisable"]:
                    lo, hi = p["hyperopt"]["default"]
                    slo, shi = p["hyperopt"]["safe_max"]
                    assert slo <= lo <= hi <= shi, f"{b['id']}.{p['name']} hyperopt range"
            if p["type"] == "select":
                assert p["default"] in p["options"], f"{b['id']}.{p['name']}"
        keys = [o["key"] for o in b["outputs"]]
        assert len(keys) == len(set(keys)), b["id"]
