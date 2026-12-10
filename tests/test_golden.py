"""Golden values: a published building block's output is a contract.

Every file in tests/golden/<engine>/ holds one block's outputs on fixed
candles for fixed parameters, as computed on that Freqtrade engine. The values
were captured from the block's reference implementation (for blocks that
existed before this package, the code VolatiCloud generated for them, run
inside that engine's image; see tools/capture_legacy_goldens.py). compute()
must reproduce them: values within tolerance, and NaN exactly where the golden
has NaN. Two engines' values differ where the engines' libraries do: that diff
is the drift an engine bump has to account for.
"""

import json

import numpy as np
import pytest
from candles import CANDLE_SETS, GOLDEN_ROOT, golden_dir, golden_engines, load_candles

import volaticloud_indicators as vci

# Tolerance for float noise between machines. The goldens were captured on
# arm64 and CI runs amd64; TA-Lib's C core differs there in the last bits.
# Values next to zero need the absolute bound: BB width on flat candles is a
# square root of a variance that is almost zero, and differs by up to 6e-10
# between the two architectures on Freqtrade 2025.10.
RTOL = 1e-9
ATOL = 1e-9


def golden_cases():
    for path in sorted(golden_dir().glob("*.json")):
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


@pytest.mark.parametrize("engine", golden_engines())
def test_every_block_has_golden_values_on_every_engine(engine):
    have = {json.loads(p.read_text())["id"] for p in (GOLDEN_ROOT / engine).glob("*.json")}
    missing = sorted(set(vci.block_ids()) - have)
    assert not missing, f"blocks without golden values on {engine}: {missing}"


@pytest.mark.parametrize("engine", golden_engines())
def test_every_golden_case_covers_every_candle_set(engine):
    for path in (GOLDEN_ROOT / engine).glob("*.json"):
        doc = json.loads(path.read_text())
        assert doc["engine"] == engine, path
        assert {c["candles"] for c in doc["cases"]} == set(CANDLE_SETS), path.name
