"""Capture golden values from the code VolatiCloud generated before this package.

Run inside each Freqtrade engine image, from the repository root:

    docker run --rm -v "$PWD:/src" -w /src --entrypoint python \
        freqtradeorg/freqtrade:2026.11 tools/capture_legacy_goldens.py [--recapture] [BLOCK_ID ...]

Golden values are checked at 1e-9 on the architecture they were captured on,
x86_64 (CI's): capture them with the capture-goldens job of
.github/workflows/ci.yml, which runs this with --recapture in both pinned
images. A run on another machine refuses to append to its files.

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
import sys
from pathlib import Path

import freqtrade
import talib.abstract as ta  # noqa: F401  (the generated code's `ta`)
from technical import qtpylib  # noqa: F401  (the generated code's `qtpylib`)

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tests"))
sys.path.insert(0, str(ROOT / "tools"))
from candles import CANDLE_SETS, load_candles  # noqa: E402
from golden_capture import GoldenFiles, as_json  # noqa: E402


def run_snippet(snippet, candles):
    dataframe = load_candles(candles)
    exec(snippet["code"], {"ta": ta, "qtpylib": qtpylib, "dataframe": dataframe})
    return {key: as_json(dataframe[col]) for col, key in snippet["columns"].items()}


def main(wanted, recapture):
    """Capture every (candle set, snippet) case a golden file does not hold yet,
    by the rules in golden_capture.py; the capture-goldens job in
    .github/workflows/ci.yml runs it with --recapture."""
    snippets = json.loads((ROOT / "tools" / "legacy_snippets.json").read_text())
    files = GoldenFiles(freqtrade.__version__, "legacy generated code (tools/legacy_snippets.json)", recapture)
    for s in snippets:
        if wanted and s["id"] not in wanted:
            continue
        for name in CANDLE_SETS:
            files.capture(s["id"], name, s["params"], lambda s=s, name=name: run_snippet(s, name))
    files.write()


if __name__ == "__main__":
    args = sys.argv[1:]
    main({a for a in args if not a.startswith("--")}, recapture="--recapture" in args)
