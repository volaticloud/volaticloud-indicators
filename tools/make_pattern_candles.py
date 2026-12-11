"""Write tests/data/patterns.csv: candles on which every candle Pattern fires,
in every direction it declares.

The ordinary candle sets never complete most of TA-Lib's patterns: on them,
29 of the 55 patterns added in 0.11.0 read 0 everywhere, so their look-ahead
check compared zeros with zeros and their golden values froze zeros. This set
is a run of short windows, one per pattern and direction: 16 trending
candles that set TA-Lib's body and shadow averages, a few candles drawn from a
vocabulary of body sizes, shadows and gaps until the pattern fired, and 3
candles after. Each window is scaled to open at the previous window's close,
so the set is one continuous series. Concealing Baby Swallow, which the search
did not reach, is written out by hand from TA-Lib's definition.

The windows were found by a seeded search (numpy 2.5, TA-Lib 0.6.8); they are
kept here as data, not searched again, so the set never changes when a
library does. tests/test_patterns.py checks that every pattern fires on it in
every declared direction. Run from the repository root:

    python tools/make_pattern_candles.py
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
WINDOWS = ROOT / "tools" / "pattern_windows.json"
OUT = ROOT / "tests" / "data" / "patterns.csv"
HOUR = 3_600_000
# 2025-01-01 00:00 UTC.
START = 1735689600000


def main():
    windows = json.loads(WINDOWS.read_text())
    rows = []
    for key in sorted(windows):
        w = np.array(windows[key], dtype=float)
        if rows:
            w = w * (rows[-1][3] / w[0][0])
        rows.extend(w.round(6).tolist())
    df = pd.DataFrame(rows, columns=["open", "high", "low", "close"])
    df.insert(0, "date", [START + i * HOUR for i in range(len(df))])
    df["volume"] = 1000.0 + (np.arange(len(df)) % 7) * 100.0
    df.to_csv(OUT, index=False)
    print(f"{OUT.relative_to(ROOT)}: {len(df)} candles from {len(windows)} windows")


if __name__ == "__main__":
    main()
