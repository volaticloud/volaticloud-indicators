"""What capturing a golden file means, shared by both capture tools.

A golden file is tests/golden/<engine>/<ID>.json: the block's outputs on fixed
candles for fixed parameters, captured inside that engine's image. The rules:

- Capturing only appends: a case a file already holds is never recomputed, so
  a new candle set or parameter set cannot change a published value.
- --recapture recomputes the cases a file holds, on this machine, and refuses a
  value that moves more than machine noise. It exists to move goldens onto the
  capture architecture (x86_64, CI's), and to add an output a minor release
  adds to a block (1.4.0's session_gap_free, #26): a key the case lacks is
  added, a key it holds is held to noise, and a key it holds that the block no
  longer returns is refused.
- A file is appended to only on the architecture it was captured on.
"""

import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tests"))
from candles import CAPTURE_ARCH, machine_arch  # noqa: E402

# How far a recaptured value may move from the published one: the last-bits
# noise between two machines, never a change of what a block computes.
NOISE_RTOL = 1e-7
NOISE_ATOL = 1e-6


def as_json(series):
    return [None if (v is None or math.isnan(v)) else float(v) for v in series.astype(float)]


def case_key(candles, params):
    return candles, json.dumps(params, sort_keys=True)


def check_noise_only(where, old, new):
    """Refuse a recaptured value that is more than machine noise away, and an
    output the case holds that the block no longer returns. A new output is
    reported and kept."""
    gone = sorted(set(old) - set(new))
    if gone:
        raise SystemExit(f"{where}: outputs {gone} are gone; refusing to recapture")
    added = sorted(set(new) - set(old))
    if added:
        print(f"{where}: adds outputs {added}")
    for key, olds in old.items():
        news = new[key]
        for i, (a, b) in enumerate(zip(olds, news, strict=True)):
            if (a is None) != (b is None):
                raise SystemExit(f"{where} {key}[{i}]: NaN moved ({a} -> {b}); refusing to recapture")
            if a is not None and abs(a - b) > NOISE_ATOL + NOISE_RTOL * abs(a):
                raise SystemExit(f"{where} {key}[{i}]: {a} -> {b} is more than noise; refusing to recapture")


class GoldenFiles:
    """The golden files of one engine, opened as capturing needs them."""

    def __init__(self, engine: str, captured_from: str, recapture: bool):
        self.engine = engine
        self.captured_from = captured_from
        self.recapture = recapture
        self.arch = machine_arch()
        self.out = ROOT / "tests" / "golden" / engine
        self.out.mkdir(parents=True, exist_ok=True)
        self.docs = {}

    def _doc(self, block_id):
        if block_id not in self.docs:
            path = self.out / f"{block_id}.json"
            doc = (
                json.loads(path.read_text())
                if path.exists()
                else {
                    "id": block_id,
                    "engine": self.engine,
                    "captured_from": self.captured_from,
                    "captured_on": self.arch,
                    "cases": [],
                }
            )
            if self.recapture:
                doc["captured_on"] = self.arch
            elif doc.get("captured_on") != self.arch:
                raise SystemExit(
                    f"{path.name} was captured on {doc.get('captured_on')}, this is {self.arch}: "
                    "append on the same architecture (the capture-goldens job), or --recapture there"
                )
            self.docs[block_id] = doc
        return self.docs[block_id]

    def capture(self, block_id, candles, params, compute):
        """Append the case if the file lacks it; recompute it on --recapture.
        compute() returns {output key: values}."""
        doc = self._doc(block_id)
        have = {case_key(c["candles"], c["params"]): c for c in doc["cases"]}
        case = have.get(case_key(candles, params))
        if case is None:
            doc["cases"].append({"candles": candles, "params": params, "outputs": compute()})
        elif self.recapture:
            outputs = compute()
            check_noise_only(f"{block_id} {candles} {params}", case["outputs"], outputs)
            case["outputs"] = outputs

    def write(self):
        for block_id, doc in self.docs.items():
            (self.out / f"{block_id}.json").write_text(json.dumps(doc) + "\n")
            print(f"{self.engine} {block_id}: {len(doc['cases'])} cases, captured on {doc['captured_on']}")
        if self.arch != CAPTURE_ARCH:
            print(f"note: captured on {self.arch}; CI checks goldens captured on {CAPTURE_ARCH}", file=sys.stderr)
