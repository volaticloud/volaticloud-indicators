"""Legacy building blocks: frozen, still computed, pointed at their replacement.

A correction ships under a new id. The old id is marked legacy: strategies
that use it keep computing exactly what they computed, and pickers hide it in
favour of replaced_by. These tests use a fixture legacy block, so they hold
whichever real blocks are legacy; the wave 0 ones (SUPERTREND, VWAP, PIVOT) are
checked in tests/test_wave0.py, and their golden values never changed.
"""

import json

import pandas as pd
import pytest
from candles import load_candles

import volaticloud_indicators as vci
from volaticloud_indicators import registry
from volaticloud_indicators.registry import Block, Entry, Lookback, Output


def _rolling_close(df: pd.DataFrame, p: dict) -> pd.DataFrame:
    return pd.DataFrame({"value": df["close"].rolling(3).mean()}, index=df.index)


LEGACY_FIXTURE = Block(
    entry=Entry(
        id="LEGACY_FIXTURE",
        kind="indicator",
        category="trend",
        params=(),
        outputs=(Output("value", ""),),
        legacy=True,
        replaced_by="SMA",
        lookback=Lookback(candles=3),
    ),
    fn=_rolling_close,
)


@pytest.fixture
def with_legacy_fixture(monkeypatch):
    monkeypatch.setitem(registry._BLOCKS, LEGACY_FIXTURE.id, LEGACY_FIXTURE)


@pytest.mark.usefixtures("with_legacy_fixture")
def test_a_legacy_block_still_computes():
    df = load_candles("btc_usdt_1h")
    out = vci.compute(df, "LEGACY_FIXTURE", {})
    pd.testing.assert_series_equal(out["value"], df["close"].rolling(3).mean(), check_names=False)


@pytest.mark.usefixtures("with_legacy_fixture")
def test_a_legacy_block_is_exported_with_its_replacement():
    doc = json.loads(vci.export_catalog())
    entry = next(b for b in doc["blocks"] if b["id"] == "LEGACY_FIXTURE")
    assert entry["legacy"] is True
    assert entry["replaced_by"] == "SMA"


def test_a_legacy_block_must_name_a_replacement():
    with pytest.raises(ValueError, match="replaced_by"):
        Entry(id="X", kind="indicator", category="trend", params=(), outputs=(Output("v", ""),), legacy=True)
