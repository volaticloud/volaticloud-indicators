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
import math
import sys
from pathlib import Path

import freqtrade
import talib.abstract as ta  # noqa: F401  (the generated code's `ta`)
from technical import qtpylib  # noqa: F401  (the generated code's `qtpylib`)

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tests"))
from candles import CANDLE_SETS, CAPTURE_ARCH, load_candles, machine_arch  # noqa: E402

# How far a recaptured value may move from the published one: the last-bits
# noise between two machines, never a change of what a block computes.
NOISE_RTOL = 1e-7
NOISE_ATOL = 1e-6


def as_json(series):
    return [None if (v is None or math.isnan(v)) else float(v) for v in series.astype(float)]


def case_key(candles, params):
    return candles, json.dumps(params, sort_keys=True)


def run_snippet(snippet, candles):
    dataframe = load_candles(candles)
    exec(snippet["code"], {"ta": ta, "qtpylib": qtpylib, "dataframe": dataframe})
    return {key: as_json(dataframe[col]) for col, key in snippet["columns"].items()}


def check_noise_only(where, old, new):
    """Refuse a recaptured value that is more than machine noise away."""
    for key, olds in old.items():
        news = new[key]
        for i, (a, b) in enumerate(zip(olds, news, strict=True)):
            if (a is None) != (b is None):
                raise SystemExit(f"{where} {key}[{i}]: NaN moved ({a} -> {b}); refusing to recapture")
            if a is not None and abs(a - b) > NOISE_ATOL + NOISE_RTOL * abs(a):
                raise SystemExit(f"{where} {key}[{i}]: {a} -> {b} is more than noise; refusing to recapture")


def main(wanted, recapture):
    """Capture every (candle set, snippet) case a golden file does not hold yet.

    Cases already in a golden file are kept as captured: a new candle set or
    parameter set only appends, so it never changes a published value.

    --recapture recomputes the cases a file holds, on this machine, and
    refuses any value that moves more than machine noise. It exists to move
    goldens onto the capture architecture (CAPTURE_ARCH, CI's); the
    capture-goldens job in .github/workflows/ci.yml runs it.
    """
    arch = machine_arch()
    snippets = json.loads((ROOT / "tools" / "legacy_snippets.json").read_text())
    out = ROOT / "tests" / "golden" / freqtrade.__version__
    out.mkdir(parents=True, exist_ok=True)
    docs = {}
    for s in snippets:
        if wanted and s["id"] not in wanted:
            continue
        if s["id"] not in docs:
            path = out / f"{s['id']}.json"
            doc = (
                json.loads(path.read_text())
                if path.exists()
                else {
                    "id": s["id"],
                    "engine": freqtrade.__version__,
                    "captured_from": "legacy generated code (tools/legacy_snippets.json)",
                    "captured_on": arch,
                    "cases": [],
                }
            )
            if recapture:
                doc["captured_on"] = arch
            elif doc.get("captured_on") != arch:
                raise SystemExit(
                    f"{path.name} was captured on {doc.get('captured_on')}, this is {arch}: "
                    "append on the same architecture (the capture-goldens job), or --recapture there"
                )
            docs[s["id"]] = doc
        doc = docs[s["id"]]
        have = {case_key(c["candles"], c["params"]): c for c in doc["cases"]}
        for name in CANDLE_SETS:
            case = have.get(case_key(name, s["params"]))
            if case is None:
                doc["cases"].append({"candles": name, "params": s["params"], "outputs": run_snippet(s, name)})
            elif recapture:
                outputs = run_snippet(s, name)
                check_noise_only(f"{s['id']} {name} {s['params']}", case["outputs"], outputs)
                case["outputs"] = outputs
    for block_id, doc in docs.items():
        (out / f"{block_id}.json").write_text(json.dumps(doc) + "\n")
        print(f"{freqtrade.__version__} {block_id}: {len(doc['cases'])} cases, captured on {doc['captured_on']}")
    if arch != CAPTURE_ARCH:
        print(f"note: captured on {arch}; CI checks goldens captured on {CAPTURE_ARCH}", file=sys.stderr)


if __name__ == "__main__":
    args = sys.argv[1:]
    main({a for a in args if not a.startswith("--")}, recapture="--recapture" in args)
