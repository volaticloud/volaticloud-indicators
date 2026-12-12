"""CMO against TA-Lib's CMOU, Chande's unsmoothed original (#28).

CMO's source cites Chande and Kroll (1994): 100 * (gains - losses) / (gains +
losses), summed over the period. TA-Lib's own CMO smooths as RSI does and is
a different series; TA-Lib 0.8.1 added CMOU, the unsmoothed original, as its
maintainer pointed out (#13). This test holds CMO to CMOU on every candle set
CMO's goldens are captured on, at the default period, both bounds and the
golden parameter sets, to 1e-9 and NaN for NaN.

TA-Lib 0.6.8 (Freqtrade 2025.10) has no CMOU, so there the test is skipped.
Inside the 2026.11 engine image (VCI_GOLDEN_ENGINE=2026.11) a missing CMOU
fails instead: that lane is where the reference must run. Delegating CMO to
CMOU waits for the engine floor to pass 2025.10 (volaticloud#5188).
"""

import json
import os

import numpy as np
import pytest
import talib
from candles import golden_dir, load_candles

import volaticloud_indicators as vci

HAS_CMOU = hasattr(talib, "CMOU")


def _cases():
    doc = json.loads((golden_dir() / "CMO.json").read_text())
    sets = sorted({c["candles"] for c in doc["cases"]})
    param = next(p for p in vci.registry.get("CMO").entry.params if p.name == "period")
    periods = sorted(
        {param.default, param.min, param.max} | {c["params"].get("period", param.default) for c in doc["cases"]}
    )
    return [(s, n) for s in sets for n in periods]


def test_the_2026_11_image_has_cmou():
    if os.environ.get("VCI_GOLDEN_ENGINE") != "2026.11":
        pytest.skip("the reference runs in the 2026.11 engine image")
    assert HAS_CMOU, f"TA-Lib {talib.__version__} in the 2026.11 image has no CMOU"


@pytest.mark.skipif(not HAS_CMOU, reason="TA-Lib before 0.8.1 has no CMOU")
@pytest.mark.parametrize(("candles", "period"), _cases())
def test_cmo_is_ta_libs_cmou(candles, period):
    df = load_candles(candles)
    ours = vci.compute(df, "CMO", {"period": period})["cmo"].to_numpy(float)
    ref = talib.CMOU(df["close"].to_numpy(float), timeperiod=period)
    np.testing.assert_array_equal(np.isnan(ours), np.isnan(ref), err_msg="NaN mask")
    np.testing.assert_allclose(ours, ref, rtol=1e-9, atol=1e-9, equal_nan=True)
