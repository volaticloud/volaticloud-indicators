"""Capture golden values for building blocks admitted after the package began.

The 27 original blocks take their goldens from the code VolatiCloud generated
before this package (capture_legacy_goldens.py). A block admitted since has no
such code: its maths is proven correct by its own tests against the published
definition (tests/test_wave0.py for the wave 0 corrections), and its golden
values then freeze what compute() returns at admission. From then on they are
its contract (ADR-0135 of volaticloud): a later change that moves them fails.

tools/block_golden_params.json lists each such block's parameter sets. Run
inside each Freqtrade engine image, from the repository root, exactly like
capture_legacy_goldens.py, with the same rules: only appends; --recapture
recomputes and refuses anything past machine noise; a file is appended to
only on the architecture it was captured on (x86_64, CI's capture-goldens job).
"""

import json
import sys
from pathlib import Path

import freqtrade

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tests"))
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))
from candles import CANDLE_SETS, CAPTURE_ARCH, load_candles, machine_arch  # noqa: E402
from capture_legacy_goldens import as_json, case_key, check_noise_only  # noqa: E402

import volaticloud_indicators as vci  # noqa: E402


def compute(block_id, params, candles):
    out = vci.compute(load_candles(candles), block_id, params)
    return {key: as_json(out[key]) for key in out.columns}


def main(wanted, recapture):
    arch = machine_arch()
    sets = json.loads((ROOT / "tools" / "block_golden_params.json").read_text())
    out = ROOT / "tests" / "golden" / freqtrade.__version__
    out.mkdir(parents=True, exist_ok=True)
    for block_id, param_sets in sets.items():
        if wanted and block_id not in wanted:
            continue
        path = out / f"{block_id}.json"
        doc = (
            json.loads(path.read_text())
            if path.exists()
            else {
                "id": block_id,
                "engine": freqtrade.__version__,
                "captured_from": "compute() at admission (tools/capture_block_goldens.py)",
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
        have = {case_key(c["candles"], c["params"]): c for c in doc["cases"]}
        for params in param_sets:
            for name in CANDLE_SETS:
                case = have.get(case_key(name, params))
                if case is None:
                    doc["cases"].append({"candles": name, "params": params, "outputs": compute(block_id, params, name)})
                elif recapture:
                    outputs = compute(block_id, params, name)
                    check_noise_only(f"{block_id} {name} {params}", case["outputs"], outputs)
                    case["outputs"] = outputs
        path.write_text(json.dumps(doc) + "\n")
        print(f"{freqtrade.__version__} {block_id}: {len(doc['cases'])} cases, captured on {doc['captured_on']}")
    if arch != CAPTURE_ARCH:
        print(f"note: captured on {arch}; CI checks goldens captured on {CAPTURE_ARCH}", file=sys.stderr)


if __name__ == "__main__":
    args = sys.argv[1:]
    main({a for a in args if not a.startswith("--")}, recapture="--recapture" in args)
