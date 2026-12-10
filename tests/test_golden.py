"""Golden values: a published building block's output is a contract.

Every file in tests/golden/ holds one block's outputs on fixed candles for
fixed parameters. The values were captured from the block's reference
implementation (for blocks that existed before this package, the code
VolatiCloud generated for them, run inside the Freqtrade engine image; see
tools/capture_legacy_goldens.py). compute() must reproduce them: values within
tolerance, and NaN exactly where the golden has NaN.
"""

import json

import numpy as np
import pytest
from candles import GOLDEN, load_candles

import volaticloud_indicators as vci

# Tolerance for engine-to-engine float noise. TA-Lib's C core is
# deterministic, so in practice values match bit for bit.
RTOL = 1e-9
ATOL = 1e-12


def golden_cases():
    for path in sorted(GOLDEN.glob("*.json")):
        doc = json.loads(path.read_text())
        for i, case in enumerate(doc["cases"]):
            yield pytest.param(doc["id"], case, id=f"{doc['id']}-{i}-{case['candles']}")


def as_array(values):
    return np.array([np.nan if v is None else v for v in values], dtype=float)


@pytest.mark.parametrize(("block_id", "case"), list(golden_cases()))
def test_compute_reproduces_golden_values(block_id, case):
    df = load_candles(case["candles"])
    out = vci.compute(df, block_id, case["params"])
    assert sorted(out.columns) == sorted(case["outputs"]), "outputs differ from the golden"
    for key, values in case["outputs"].items():
        want = as_array(values)
        got = out[key].to_numpy(dtype=float)
        assert len(got) == len(want)
        np.testing.assert_array_equal(np.isnan(got), np.isnan(want), err_msg=f"{block_id}.{key}: NaN mask")
        np.testing.assert_allclose(got, want, rtol=RTOL, atol=ATOL, equal_nan=True, err_msg=f"{block_id}.{key}")


def test_every_block_has_golden_values():
    have = {json.loads(p.read_text())["id"] for p in GOLDEN.glob("*.json")}
    missing = sorted(set(vci.block_ids()) - have)
    assert not missing, f"blocks without golden values: {missing}"


def test_every_golden_case_covers_every_candle_set():
    from conftest import CANDLE_SETS

    for path in GOLDEN.glob("*.json"):
        doc = json.loads(path.read_text())
        assert {c["candles"] for c in doc["cases"]} == set(CANDLE_SETS), path.name
