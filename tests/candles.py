"""The fixed candle sets every golden value is computed on.

Each set is a public fixture: a golden case names the set it was computed on,
so adding a set never changes an existing golden file.
"""

import os
import platform
from pathlib import Path

import pandas as pd

DATA = Path(__file__).parent / "data"
GOLDEN_ROOT = Path(__file__).parent / "golden"

CANDLE_SETS = ("btc_usdt_1h", "edge", "zero_volume")

# A block admitted after the package began (tools/capture_block_goldens.py) is
# also captured on these: month_cross crosses month and week boundaries, which
# the original sets never do; patterns completes every candle Pattern in every
# direction it declares (tools/make_pattern_candles.py), which the others
# mostly never do. The original blocks' goldens come from code that ran on
# CANDLE_SETS only, and stay as published.
ADMISSION_CANDLE_SETS = CANDLE_SETS + ("month_cross", "patterns")

# A Pattern or Market event is also captured on forms, where every candle
# Pattern completes (tools/make_forms_candles.py): on the sets above some never
# fire, and a golden of zeros pins nothing (#9).
DETECTION_CANDLE_SETS = ADMISSION_CANDLE_SETS + ("forms",)


# Candles whose close is missing, high and low present
# (tools/make_missing_close.py). A block is captured on them once its handling
# of a missing close has been checked against a documented reference, and its
# values there are pinned from then on: SUPERTREND_TRAILING from 1.3.0, against
# Pine's ta.tr(true) (#7). Candles with no high or low are pinned nowhere: Pine
# does not document how its ta.rma resumes after one (#30). Adding a block here
# adds cases and changes none.
MISSING_CLOSE = "missing_close"
MISSING_CLOSE_PINNED = ("SUPERTREND_TRAILING",)


def admission_candle_sets(kind: str, block_id: str | None = None) -> tuple[str, ...]:
    """The candle sets a block of kind admitted after the package began is
    captured on; with its id, missing_close too where that is pinned."""
    sets = ADMISSION_CANDLE_SETS if kind == "indicator" else DETECTION_CANDLE_SETS
    if block_id in MISSING_CLOSE_PINNED:
        sets += (MISSING_CLOSE,)
    return sets


def load_candles(name: str) -> pd.DataFrame:
    """Load a fixed candle set as Freqtrade hands it to a strategy."""
    df = pd.read_csv(DATA / f"{name}.csv")
    df["date"] = pd.to_datetime(df["date"], unit="ms", utc=True)
    return df


# The architecture golden values are captured on: CI's runners. A value is
# checked at full precision only there (see tests/test_golden.py).
CAPTURE_ARCH = "x86_64"

_ARCH_NAMES = {"x86_64": "x86_64", "amd64": "x86_64", "arm64": "arm64", "aarch64": "arm64"}


def machine_arch() -> str:
    """This machine's architecture, under one name whatever the OS calls it."""
    m = platform.machine().lower()
    return _ARCH_NAMES.get(m, m)


def golden_engines() -> list[str]:
    """Every engine golden values were captured on, oldest first."""
    dirs = [d.name for d in GOLDEN_ROOT.iterdir() if d.is_dir()]
    return sorted(dirs, key=lambda v: tuple(int(x) for x in v.split(".")))


def golden_dir() -> Path:
    """The golden values to check against.

    Inside an engine image CI sets VCI_GOLDEN_ENGINE to that image's version.
    Anywhere else the newest engine's values apply: they are what the platform
    pin computes.
    """
    engine = os.environ.get("VCI_GOLDEN_ENGINE") or golden_engines()[-1]
    path = GOLDEN_ROOT / engine
    if not path.is_dir():
        raise FileNotFoundError(
            f"no golden values for engine {engine}; capture them with tools/capture_legacy_goldens.py"
        )
    return path
