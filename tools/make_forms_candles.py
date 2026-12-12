"""Write tests/data/forms.csv, the candle set on which every candle Pattern fires.

The original candle sets never complete a morning or evening star, so a golden
captured on them pins nothing (volaticloud-indicators #9). This set is quiet
one-hour candles with small bodies, against which TA-Lib measures "long" and
"small" ones, broken by hand-built forms, each in the trend it needs: a morning
star and a hammer after a decline, an evening star and a shooting star after a
rise, a bullish and a bearish engulfing, and a doji. Every Pattern and Market
event is also captured on it. Run once from the repository root; the file is a
fixed fixture.
"""

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "tests" / "data"


def quiet(level, n=12):
    return [(level, level + 0.6, level - 0.4, level + 0.2)] * n


def decline(start, n=6, step=1.0):
    return [
        (start - i * step, start - i * step + 0.2, start - (i + 1) * step - 0.1, start - (i + 1) * step + 0.1)
        for i in range(n)
    ]


def rise(start, n=6, step=1.0):
    return [
        (start + i * step, start + (i + 1) * step + 0.1, start + i * step - 0.2, start + (i + 1) * step - 0.1)
        for i in range(n)
    ]


rows = []
rows += quiet(100)
# Morning star: a long red candle, a small one gapping below its body, a long
# green one closing deep into the first.
rows += [(110, 110.3, 99.8, 100), (99, 99.3, 98.5, 98.8), (99.5, 107.3, 99.3, 107)]
rows += quiet(100)
# Evening star: the mirror.
rows += [(100, 110.2, 99.7, 110), (111, 111.4, 110.8, 111.2), (110.5, 110.7, 102.8, 103)]
rows += quiet(100)
# Hammer after a decline: a small body at the top of a long lower shadow.
rows += decline(100)
rows += [(93.6, 93.8, 90.0, 93.7)]
rows += quiet(94)
# Shooting star after a rise: a small body at the bottom of a long upper shadow.
rows += rise(94)
rows += [(100.6, 104.4, 100.5, 100.7)]
rows += quiet(100)
# Bullish engulfing: a red candle whose body a green one engulfs.
rows += [(100.5, 101, 99, 100)] * 4 + [(102, 102.5, 99.5, 100), (99.5, 103.5, 99, 103)]
rows += quiet(103)
# Bearish engulfing: a green candle a red one engulfs.
rows += [(103, 104, 102, 103.5)] * 4 + [(103, 105.5, 102.5, 105), (105.5, 106, 101.5, 102)]
rows += quiet(102)
# Doji: open equals close, shadows both ways.
rows += [(102, 103.5, 100.5, 102)]
rows += quiet(102)

df = pd.DataFrame(rows, columns=["open", "high", "low", "close"])
dates = pd.date_range("2025-03-03 00:00", periods=len(df), freq="1h", tz="UTC")
df.insert(0, "date", ((dates - pd.Timestamp(0, tz="UTC")) // pd.Timedelta(milliseconds=1)).astype("int64"))
df["volume"] = [10.0 + (i % 7) for i in range(len(df))]
df.to_csv(DATA / "forms.csv", index=False)
print(f"forms.csv: {len(df)} candles")
