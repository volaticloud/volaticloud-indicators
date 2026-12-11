"""Write tests/data/month_cross.csv, the candle set for session-anchored blocks.

Four-hour candles from 2025-01-15 04:00 UTC to 2025-03-11 20:00 UTC: they cross
two month boundaries (February 1 and March 1) and seven week boundaries, start
inside a day, a week and a month (so the first session of every anchor is
partial), and leave out the whole of Monday 2025-02-10, so a session whose
calendar-previous day is missing is exercised. Prices are a seeded random walk,
volume varies and is never zero. Run once from the repository root; the file is
a fixed fixture.
"""

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "tests" / "data"

dates = pd.date_range("2025-01-15 04:00", "2025-03-11 20:00", freq="4h", tz="UTC")
dates = dates[dates.normalize() != pd.Timestamp("2025-02-10", tz="UTC")]
rng = np.random.default_rng(5110)
close = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, len(dates))))
open_ = np.concatenate([[100.0], close[:-1]])
spread = np.abs(rng.normal(0, 0.006, len(dates))) * close
df = pd.DataFrame(
    {
        "date": ((dates - pd.Timestamp(0, tz="UTC")) // pd.Timedelta(milliseconds=1)).astype("int64"),
        "open": open_.round(4),
        "high": (np.maximum(open_, close) + spread).round(4),
        "low": (np.minimum(open_, close) - spread).round(4),
        "close": close.round(4),
        "volume": rng.uniform(5, 50, len(dates)).round(4),
    }
)
df.to_csv(DATA / "month_cross.csv", index=False)
print(f"month_cross.csv: {len(df)} candles, {df['date'].iloc[0]} to {df['date'].iloc[-1]}, 2025-02-10 left out")
