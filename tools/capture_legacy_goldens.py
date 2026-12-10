"""Capture golden values from the code VolatiCloud generated before this package.

Run inside each Freqtrade engine image, from the repository root:

    docker run --rm -v "$PWD:/src" -w /src --entrypoint python \
        freqtradeorg/freqtrade:2026.11 tools/capture_legacy_goldens.py [BLOCK_ID ...]

Golden values belong to an engine: the same code can compute different values
on another engine's pandas or TA-Lib (decision 9 of volaticloud#5081). They are
written to tests/golden/<engine>/<ID>.json, where <engine> is the image's
Freqtrade version, and a change between engines shows as a diff between those
directories.

tools/legacy_snippets.json holds, for every block that existed before the
package, the exact populate_indicators code VolatiCloud's generator emitted for
it (monorepo commit named in that file's sibling README section), for an
indicator with id "x", and which dataframe column holds which output key.
Each snippet is executed the way a generated strategy executes it, on every
fixed candle set, and the columns are written to tests/golden/<ID>.json.

The golden values are therefore independent of this package's code: they are
what strategies computed before the move, and compute() has to match them.
"""

import json
import math
import sys
from pathlib import Path

import freqtrade
import talib.abstract as ta  # noqa: F401  (the generated code's `ta`)
from technical import qtpylib  # noqa: F401  (the generated code's `qtpylib`)

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tests"))
from candles import CANDLE_SETS, load_candles  # noqa: E402


def as_json(series):
    return [None if (v is None or math.isnan(v)) else float(v) for v in series.astype(float)]


def main(wanted):
    snippets = json.loads((ROOT / "tools" / "legacy_snippets.json").read_text())
    by_id = {}
    for s in snippets:
        if wanted and s["id"] not in wanted:
            continue
        for name in CANDLE_SETS:
            dataframe = load_candles(name)
            exec(s["code"], {"ta": ta, "qtpylib": qtpylib, "dataframe": dataframe})
            outputs = {key: as_json(dataframe[col]) for col, key in s["columns"].items()}
            by_id.setdefault(s["id"], []).append({"candles": name, "params": s["params"], "outputs": outputs})
    out = ROOT / "tests" / "golden" / freqtrade.__version__
    out.mkdir(parents=True, exist_ok=True)
    for block_id, cases in by_id.items():
        doc = {
            "id": block_id,
            "engine": freqtrade.__version__,
            "captured_from": "legacy generated code (tools/legacy_snippets.json)",
            "cases": cases,
        }
        (out / f"{block_id}.json").write_text(json.dumps(doc) + "\n")
        print(f"{freqtrade.__version__} {block_id}: {len(cases)} cases")


if __name__ == "__main__":
    main(set(sys.argv[1:]))
