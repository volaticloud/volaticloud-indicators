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
from candles import (
    CANDLE_SETS,
    CAPTURE_ARCH,
    GOLDEN_ROOT,
    admission_candle_sets,
    golden_dir,
    golden_engines,
    load_candles,
    machine_arch,
)

import volaticloud_indicators as vci
from volaticloud_indicators.registry import DIRECTION_SIGN

# The goldens are captured on CI's architecture (x86_64, by the capture-goldens
# job in .github/workflows/ci.yml), and CI checks them at this precision.
RTOL = 1e-9
ATOL = 1e-9

# LOCAL ONLY. On another architecture (an arm64 laptop) TA-Lib's C core and
# numpy round differently in the last bits, and a long recursive indicator
# carries that a little further: Bollinger Bands on Freqtrade 2025.10 differ by
# up to 3.8e-7 on prices near 30000. This bound lets a developer run the suite
# there; it never applies in CI, which runs on the capture architecture.
OFF_ARCH_RTOL = 1e-7
OFF_ARCH_ATOL = 1e-6


def tolerance():
    if machine_arch() == CAPTURE_ARCH:
        return RTOL, ATOL
    return OFF_ARCH_RTOL, OFF_ARCH_ATOL


def golden_cases():
    for path in sorted(golden_dir().glob("*.json")):
        doc = json.loads(path.read_text())
        for i, case in enumerate(doc["cases"]):
            yield pytest.param(doc["id"], case, id=f"{doc['id']}-{i}-{case['candles']}")


def as_array(values):
    return np.array([np.nan if v is None else v for v in values], dtype=float)


@pytest.mark.parametrize(("block_id", "case"), list(golden_cases()))
def test_compute_reproduces_golden_values(block_id, case):
    rtol, atol = tolerance()
    df = load_candles(case["candles"])
    out = vci.compute(df, block_id, case["params"])
    assert sorted(out.columns) == sorted(case["outputs"]), "outputs differ from the golden"
    for key, values in case["outputs"].items():
        want = as_array(values)
        got = out[key].to_numpy(dtype=float)
        assert len(got) == len(want)
        np.testing.assert_array_equal(np.isnan(got), np.isnan(want), err_msg=f"{block_id}.{key}: NaN mask")
        np.testing.assert_allclose(got, want, rtol=rtol, atol=atol, equal_nan=True, err_msg=f"{block_id}.{key}")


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
        legacy = doc["captured_from"].startswith("legacy generated code")
        want = CANDLE_SETS if legacy else admission_candle_sets(vci.registry.get(doc["id"]).entry.kind, doc["id"])
        assert {c["candles"] for c in doc["cases"]} == set(want), path.name


@pytest.mark.parametrize("engine", golden_engines())
def test_every_golden_was_captured_on_the_ci_architecture(engine):
    """Values captured on another machine differ in the last bits, and CI checks
    at 1e-9: capture with the capture-goldens job, not on a laptop."""
    for path in (GOLDEN_ROOT / engine).glob("*.json"):
        doc = json.loads(path.read_text())
        assert doc.get("captured_on") == CAPTURE_ARCH, f"{path.name}: captured on {doc.get('captured_on')!r}"


@pytest.mark.parametrize("engine", golden_engines())
def test_a_detectable_blocks_goldens_fire_in_every_direction(engine):
    """A Pattern's or Market event's golden pins nothing if its signal never
    fires (#9): the morning and evening star goldens were all zeros. Each one
    fires at least once in every declared direction (+1, "detected", for one
    with none)."""
    entries = {b.id: b.entry for b in vci.registry.all_blocks()}
    for path in (GOLDEN_ROOT / engine).glob("*.json"):
        doc = json.loads(path.read_text())
        entry = entries[doc["id"]]
        if entry.kind == "indicator":
            continue
        fired = {v for case in doc["cases"] for v in case["outputs"]["signal"] if v}
        want = {DIRECTION_SIGN[d] for d in entry.directions} or {1.0}
        assert want <= fired, f"{doc['id']} on {engine}: fires {sorted(fired)}, never {sorted(want - fired)}"
