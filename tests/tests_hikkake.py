"""A frame where TA-Lib's hikkake forms and is then confirmed."""

import pandas as pd


def hikkake_frame() -> pd.DataFrame:
    """Quiet candles; a candle, an inside bar (lower high, higher low), a false
    breakout below it (lower high and lower low), then a close above the
    inside bar's high: a bullish hikkake confirmed."""
    rows = [(100, 101, 99, 100)] * 6
    rows += [(100, 104, 96, 101), (101, 103, 97, 102), (101, 102.5, 95, 96), (96, 103.8, 95.5, 103.5)]
    rows += [(103.5, 104, 103, 103.8)] * 3
    df = pd.DataFrame(rows, columns=["open", "high", "low", "close"], dtype=float)
    df["volume"] = 1.0
    df["date"] = pd.date_range("2025-01-01", periods=len(df), freq="1h", tz="UTC")
    return df
