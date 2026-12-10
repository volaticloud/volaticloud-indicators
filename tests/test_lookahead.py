"""No building block may use future candles (look-ahead).

The property: computing a block on the full candle series and on every
truncated prefix of it must agree on the prefix, values and NaN masks. A
block whose value at candle t moves when candles after t are added reads the
future, and a backtest using it is an artefact.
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


LOOKAHEAD_FIXTURE = Block.fixture("LOOKAHEAD_FIXTURE", _peek_next_close, outputs=["value"])


def test_lookahead_fixture_is_caught():
    """A block that reads the next candle's close must be reported."""
    df = load_candles("btc_usdt_1h").iloc[:100]
    violations = find_lookahead(LOOKAHEAD_FIXTURE, df, {})
    assert violations, "the look-ahead check passed a block that reads the next candle"
