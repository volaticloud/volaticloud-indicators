"""Write tests/data/zero_volume.csv, the candle set for blocks that divide by volume.

It is btc_usdt_1h with volume 0 on candles 150-399: a run of 250 candles, longer
than VWAP's 200-candle window, so the window holds no volume at all and the
legacy VWAP's division by zero (and its forward fill) is exercised. Prices are
untouched. Run once from the repository root; the file is a fixed fixture.
"""

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "tests" / "data"

df = pd.read_csv(DATA / "btc_usdt_1h.csv")
df.loc[150:399, "volume"] = 0.0
df.to_csv(DATA / "zero_volume.csv", index=False)
print(f"zero_volume.csv: {len(df)} candles, volume 0 on 150-399")
