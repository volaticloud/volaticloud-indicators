"""No building block may use future candles (look-ahead).

The property: computing a block on the full candle series and on every
truncated prefix of it must agree on the prefix, values and NaN masks. A
block whose value at candle t moves when candles after t are added reads the
future, and a backtest using it is an artefact.

Each block is checked with its defaults and with the smallest allowed value of
each numeric parameter. The smallest allowed values are the ones every
supported engine's TA-Lib accepts (measured in the Freqtrade images; see
blocks/_params.period), so no check is skipped: a calculation that an engine
refuses fails here instead of passing unchecked.
"""

import pandas as pd
import pytest
from candles import CANDLE_SETS, load_candles

import volaticloud_indicators as vci
from volaticloud_indicators.lookahead import find_lookahead
from volaticloud_indicators.registry import Block


def param_sets(block):
    """Default parameters, plus the smallest allowed value of each numeric parameter."""
    yield {}
    for p in block.entry.params:
        if p.type in ("int", "float") and p.min is not None:
            yield {p.name: p.min if p.type == "float" else int(p.min)}


@pytest.mark.parametrize("candle_set", CANDLE_SETS)
@pytest.mark.parametrize("block_id", vci.block_ids())
def test_block_has_no_lookahead(block_id, candle_set):
    df = load_candles(candle_set).iloc[:300]
    block = vci.registry.get(block_id)
    for params in param_sets(block):
        violations = find_lookahead(block, df, params)
        assert not violations, f"{block_id} {params}: {violations[:3]}"


def _peek_next_close(df: pd.DataFrame, params: dict) -> pd.DataFrame:
    return pd.DataFrame({"value": df["close"].shift(-1)}, index=df.index)


def _backfilled_average(df: pd.DataFrame, params: dict) -> pd.DataFrame:
    # Every value it reports is the honest average, except the warm-up
    # candles: bfill copies the first full average back into them, a value
    # made of candles that come after. Only the NaN mask gives it away: on a
    # prefix shorter than the window there is nothing to copy back.
    return pd.DataFrame({"value": df["close"].rolling(5).mean().bfill()}, index=df.index)


LOOKAHEAD_FIXTURE = Block.fixture("LOOKAHEAD_FIXTURE", _peek_next_close, outputs=["value"])
BACKFILL_FIXTURE = Block.fixture("BACKFILL_FIXTURE", _backfilled_average, outputs=["value"])


def test_lookahead_fixture_is_caught():
    """A block that reads the next candle's close must be reported."""
    df = load_candles("btc_usdt_1h").iloc[:100]
    violations = find_lookahead(LOOKAHEAD_FIXTURE, df, {})
    assert violations, "the look-ahead check passed a block that reads the next candle"


def test_backfill_fixture_is_caught_by_its_nan_mask():
    """A block whose future-made values show only as a NaN mask difference must be reported."""
    df = load_candles("btc_usdt_1h").iloc[:100]
    violations = find_lookahead(BACKFILL_FIXTURE, df, {})
    assert violations, "the look-ahead check passed a block that backfills its warm-up"
    assert all("NaN mask" in v for v in violations), violations[:3]
