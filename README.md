# volaticloud-indicators

Building blocks for [Freqtrade](https://www.freqtrade.io) strategies: indicators,
candle patterns and market events. Every block is called the same way, and every
block is tested for look-ahead.

```python
import volaticloud_indicators as vci


def populate_indicators(self, dataframe, metadata):
    dataframe["rsi"] = vci.compute(dataframe, "RSI", {"period": 14})["rsi"]
    return dataframe
```

`compute(dataframe, block_id, params)` returns a dataframe aligned with the
candles, one column per output of the block. A parameter you leave out takes its
default. An unknown block, an unknown parameter or a value outside the allowed
range raises an error and computes nothing.

This package is the maths behind [VolatiCloud](https://volaticloud.com)'s strategy
builder. A strategy exported from VolatiCloud runs on plain Freqtrade once the
package is installed (`pip install volaticloud-indicators`).

## Guarantees

- **No look-ahead.** A block's value at candle *t* never depends on a candle after
  *t*. The test suite checks this for every block at its defaults and at each
  parameter boundary the engine accepts: computing on the full series and on
  each truncated prefix must give the same values and the same NaN positions. A
  block that fails this check cannot ship.
- **Published outputs do not change.** Each block's outputs on fixed candles are
  committed as golden values, per Freqtrade engine (`tests/golden/<engine>/`):
  a block computes on the engine's pandas and TA-Lib, and those can change its
  values. Between 2025.10 and 2026.11 that is float noise everywhere except
  STOCH_RSI on candles with no range, where TA-Lib 0.8 answers differently
  (by up to 100). `python tools/golden_drift.py 2025.10 2026.11` shows where two
  engines differ. When a block turns out to be wrong, the fix ships under a new
  id. The old id stays frozen and is marked
  `legacy`, so strategies that already use it keep computing exactly what they
  computed before.

## The catalog

`python -m volaticloud_indicators` prints `catalog.json`. It describes every
block:

- its id, kind (`indicator`, `pattern` or `market_event`) and category;
- typed parameters with defaults, bounds, and hyperopt ranges for the ones you
  can optimise;
- outputs with their value range and conventional levels (for example RSI's
  30/70);
- the oldest Freqtrade release it runs on;
- i18n keys for its texts;
- for legacy blocks, the id of the replacement.

The committed `catalog.json` is checked against the export in CI.

## Compatibility

Python 3.11+, pandas 2.2+, TA-Lib 0.6.5+. CI also runs the full suite inside the
Freqtrade images VolatiCloud runs (`freqtradeorg/freqtrade:2025.10` and
`:2026.11`).

## Development

```sh
pip install -e ".[test]" ruff
pytest
ruff check . && ruff format --check .
```

To add a block, register its function together with its catalog `Entry` in
`src/volaticloud_indicators/blocks/`. Then commit golden values for it and
re-export `catalog.json`.

Library policy: TA-Lib where it has the calculation; otherwise our own code.
Implementations of indicators that only exist in GPL-licensed code are written
from the published formula, and the block cites that source. No GPL, LGPL or
Commons-Clause code is used.

## Licence

MIT. See [LICENSE](LICENSE).
