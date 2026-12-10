"""Report where two engines' golden values differ.

    python tools/golden_drift.py 2025.10 2026.11

Prints, per block, output and candle set, how many candles differ (value or
NaN position), the largest absolute and relative difference, and how many
candles changed between a value and NaN. A large relative difference with a
tiny absolute one is a value next to zero. An engine bump's PR shows this next
to the reference backtest deltas (decision 9 of volaticloud#5081).
"""

import json
import math
import sys
from pathlib import Path

GOLDEN = Path(__file__).resolve().parent.parent / "tests" / "golden"


def load(engine):
    docs = (json.loads(p.read_text()) for p in (GOLDEN / engine).glob("*.json"))
    return {d["id"]: d for d in docs}


def nan(v):
    return v is None or (isinstance(v, float) and math.isnan(v))


def compare(xs, ys):
    differ, worst_abs, worst_rel, nan_moved = 0, 0.0, 0.0, 0
    for x, y in zip(xs, ys, strict=True):
        if nan(x) != nan(y):
            differ += 1
            nan_moved += 1
        elif not nan(x) and x != y:
            differ += 1
            gap = abs(x - y)
            worst_abs = max(worst_abs, gap)
            worst_rel = max(worst_rel, gap / max(abs(x), abs(y)))
    return differ, worst_abs, worst_rel, nan_moved


def main(old, new):
    a, b = load(old), load(new)
    drift = 0
    for block_id in sorted(set(a) | set(b)):
        if block_id not in a or block_id not in b:
            print(f"{block_id}: only on {old if block_id in a else new}")
            continue
        for ca, cb in zip(a[block_id]["cases"], b[block_id]["cases"], strict=True):
            for key in ca["outputs"]:
                differ, worst_abs, worst_rel, nan_moved = compare(ca["outputs"][key], cb["outputs"][key])
                if differ:
                    drift += 1
                    print(
                        f"{block_id}.{key} {ca['params']} on {ca['candles']}: {differ} candles, "
                        f"max abs {worst_abs:.3g}, max rel {worst_rel:.3g}, NaN moved on {nan_moved}"
                    )
    print(f"{drift} output series differ between {old} and {new}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
