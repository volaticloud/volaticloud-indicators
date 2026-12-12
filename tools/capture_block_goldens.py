"""Capture golden values for building blocks admitted after the package began.

The 27 original blocks take their goldens from the code VolatiCloud generated
before this package (capture_legacy_goldens.py). A block admitted since has no
such code: its maths is proven correct by its own tests against the published
definition (tests/test_wave0.py for the wave 0 corrections), and its golden
values then freeze what compute() returns at admission. From then on they are
its contract (ADR-0135 of volaticloud): a later change that moves them fails.

tools/block_golden_params.json lists each such block's parameter sets; each
is captured on every candle set admission_candle_sets() names for its kind
(a Pattern or Market event also on forms, where it fires). Run inside each
Freqtrade engine image, from the repository root, exactly like
capture_legacy_goldens.py, by the same rules (golden_capture.py).
"""

import json
import sys
from pathlib import Path

import freqtrade

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tests"))
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))
from candles import admission_candle_sets, load_candles  # noqa: E402
from golden_capture import GoldenFiles, as_json  # noqa: E402

import volaticloud_indicators as vci  # noqa: E402


def compute(block_id, params, candles):
    out = vci.compute(load_candles(candles), block_id, params)
    return {key: as_json(out[key]) for key in out.columns}


def main(wanted, recapture):
    sets = json.loads((ROOT / "tools" / "block_golden_params.json").read_text())
    files = GoldenFiles(freqtrade.__version__, "compute() at admission (tools/capture_block_goldens.py)", recapture)
    for block_id, param_sets in sets.items():
        if wanted and block_id not in wanted:
            continue
        kind = vci.registry.get(block_id).entry.kind
        for params in param_sets:
            for name in admission_candle_sets(kind, block_id):
                files.capture(block_id, name, params, lambda b=block_id, p=params, n=name: compute(b, p, n))
    files.write()


if __name__ == "__main__":
    args = sys.argv[1:]
    main({a for a in args if not a.startswith("--")}, recapture="--recapture" in args)
