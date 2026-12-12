"""What 1.4 added is frozen for the rest of 1.x, as 1.0's fields are.

tests/contract/1.4.json records the additions as 1.4.0 published them:

- DIVERGENCE's oscillator option CMO_CHANDE, and its hyperopt choice (#29):
  the CMO block, Chande's original. The CMO option stays TA-Lib's smoothed
  CMO, whose values are published.
- session_complete and prev_session_complete on the session blocks (#26),
  lines reading 1 or 0.

Each is additive: a 1.x minor may add a select option and an output
(README, "Stability and versioning"), and none moves a published value (the
existing golden cases keep their keys, tests/test_golden.py). From 1.4.0 they
are held like 1.0's: none may go, and no role may change. The file's sha256
is pinned here, and each rule is mutation-checked.
"""

import copy
import hashlib
import json
from pathlib import Path

import pytest

import volaticloud_indicators as vci

ROOT = Path(__file__).parent.parent
CONTRACT_PATH = ROOT / "tests" / "contract" / "1.4.json"
CONTRACT = json.loads(CONTRACT_PATH.read_text())
CONTRACT_SHA256 = "6cbdf35b3e889e12273bfe68f13089dcb4c43c9ce46c94fee679342b285f9d95"


def _doc():
    return json.loads(vci.export_catalog())


def _param(doc, where):
    block_id, name = where.split(".")
    block = next(b for b in doc["blocks"] if b["id"] == block_id)
    return next(p for p in block["params"] if p["name"] == name)


def violations_1_4(doc, contract=CONTRACT):
    out = []
    for where, options in contract["options"].items():
        if set(options) - set(_param(doc, where).get("options", [])):
            out.append(f"{where} lost options")
    for where, choices in contract["hyperopt_choices"].items():
        if set(choices) - set((_param(doc, where).get("hyperopt") or {}).get("choices", [])):
            out.append(f"{where} lost hyperopt choices")
    blocks = {b["id"]: b for b in doc["blocks"]}
    for block_id, outputs in contract["outputs"].items():
        now = {o["key"]: o["role"] for o in blocks[block_id]["outputs"]}
        for key, role in outputs.items():
            if key not in now:
                out.append(f"{block_id} output {key} is gone")
            elif now[key] != role:
                out.append(f"{block_id} output {key} changed role")
    return out


def test_the_1_4_contract_file_is_the_one_1_4_published():
    assert hashlib.sha256(CONTRACT_PATH.read_bytes()).hexdigest() == CONTRACT_SHA256, (
        "tests/contract/1.4.json changed: it is the 1.4 promise, never regenerated"
    )


def test_this_release_keeps_the_1_4_contract():
    assert violations_1_4(_doc()) == []


def test_the_1_4_additions_are_what_1_4_published():
    doc = _doc()
    assert _param(doc, "DIVERGENCE.oscillator")["options"][-1] == "CMO_CHANDE"
    assert _param(doc, "DIVERGENCE.oscillator")["default"] == "RSI"
    outputs = {b["id"]: [o["key"] for o in b["outputs"]] for b in doc["blocks"]}
    # Appended after the frozen outputs, which keep their order.
    assert outputs["VWAP_SESSION"] == ["vwap", "session_complete"]
    assert outputs["VWAP_BANDS"] == ["vwap", "upper", "lower", "session_complete"]
    assert outputs["PIVOT_SESSION"][-1] == "prev_session_complete"
    assert outputs["SESSION_LEVELS"][-2:] == ["session_complete", "prev_session_complete"]


def _drop_option(doc):
    _param(doc, "DIVERGENCE.oscillator")["options"].remove("CMO_CHANDE")


def _drop_choice(doc):
    _param(doc, "DIVERGENCE.oscillator")["hyperopt"]["choices"].remove("CMO_CHANDE")


def _drop_output(doc):
    block = next(b for b in doc["blocks"] if b["id"] == "PIVOT_SESSION")
    block["outputs"] = [o for o in block["outputs"] if o["key"] != "prev_session_complete"]


def _change_role(doc):
    block = next(b for b in doc["blocks"] if b["id"] == "VWAP_SESSION")
    next(o for o in block["outputs"] if o["key"] == "session_complete")["role"] = "signal"


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (_drop_option, "DIVERGENCE.oscillator lost options"),
        (_drop_choice, "DIVERGENCE.oscillator lost hyperopt choices"),
        (_drop_output, "PIVOT_SESSION output prev_session_complete is gone"),
        (_change_role, "VWAP_SESSION output session_complete changed role"),
    ],
)
def test_each_rule_of_the_1_4_freeze_is_checked(mutate, message):
    doc = copy.deepcopy(_doc())
    mutate(doc)
    assert message in violations_1_4(doc)
