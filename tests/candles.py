"""The fixed candle sets every golden value is computed on.

Each set is a public fixture: a golden case names the set it was computed on,
so adding a set never changes an existing golden file.
"""

from pathlib import Path

import pandas as pd

DATA = Path(__file__).parent / "data"
GOLDEN = Path(__file__).parent / "golden"

CANDLE_SETS = ("btc_usdt_1h", "edge")


def load_candles(name: str) -> pd.DataFrame:
    """Load a fixed candle set as Freqtrade hands it to a strategy."""
    df = pd.read_csv(DATA / f"{name}.csv")
    df["date"] = pd.to_datetime(df["date"], unit="ms", utc=True)
    return df
