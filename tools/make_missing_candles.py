"""Write tests/data/missing_candles.csv, candles with missing values (#7).

600 hourly candles from 2025-01-01 00:00 UTC, a seeded random walk, with three
holes: candle 150 has no open, high, low, close or volume; candles 300 to 309
(a run of ten, the default period of SUPERTREND_TRAILING) have none either; and
candle 450 has every value but its close. A block that reads a missing value as
Pine's na re-seeds after each. Run once from the repository root; the file is
a fixed fixture.
"""

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "tests" / "data"

n = 600
dates = pd.date_range("2025-01-01 00:00", periods=n, freq="1h", tz="UTC")
rng = np.random.default_rng(7)
close = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, n)))
open_ = np.concatenate([[100.0], close[:-1]])
spread = np.abs(rng.normal(0, 0.006, n)) * close
df = pd.DataFrame(
    {
        "date": ((dates - pd.Timestamp(0, tz="UTC")) // pd.Timedelta(milliseconds=1)).astype("int64"),
        "open": open_.round(4),
        "high": (np.maximum(open_, close) + spread).round(4),
        "low": (np.minimum(open_, close) - spread).round(4),
        "close": close.round(4),
        "volume": rng.uniform(5, 50, n).round(4),
    }
)
values = ["open", "high", "low", "close", "volume"]
df.loc[150, values] = np.nan
df.loc[300:309, values] = np.nan
df.loc[450, "close"] = np.nan
df.to_csv(DATA / "missing_candles.csv", index=False)
print(f"missing_candles.csv: {len(df)} candles, holes at 150, 300-309 and 450 (close only)")
