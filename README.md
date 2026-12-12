# volaticloud-indicators

Building blocks for [Freqtrade](https://www.freqtrade.io) strategies:
**46 indicators, 61 candle patterns and 5 market events**, every one tested for
look-ahead. These are distinct calculations: the Moving Average is one block
with eight types, so the catalog lists 39 indicator blocks. `counts()` and
catalog.json's `counts` give these numbers for the installed version, one per
kind; quote them per kind, never as one total. Nine more indicators are legacy
(frozen; pickers offer their replacement): the three corrected in wave 0, and
the six single averages the Moving Average now computes. Every block is called
the same way.

```python
import volaticloud_indicators as vci


def populate_indicators(self, dataframe, metadata):
    dataframe["rsi"] = vci.compute(dataframe, "RSI", {"period": 14})["rsi"]
    return dataframe
```

`compute(dataframe, block_id, params)` returns a dataframe aligned with the
candles, one column per output of the block. A parameter you leave out takes its
default. An unknown block raises `UnknownBlockError`. Parameters are read as the
code VolatiCloud generated before this package read them: a key the block does
not know is ignored, and a value of the wrong kind (text for a number, null, a
boolean, a list) takes the default. Only a number that is not finite (NaN,
infinity), or a whole number too large for TA-Lib's C int, raises
`ParameterError`.

The catalog's bounds are what an editor offers. `compute()` itself runs any
number it is given, as the code VolatiCloud generated before this package did:
a fractional value for a whole-number parameter is truncated, and a value
outside the bounds is computed as given (TA-Lib still refuses some, such as a
period of 1 for RSI). A `source` parameter reads any column of the dataframe.

This package is the maths behind [VolatiCloud](https://volaticloud.com)'s strategy
builder. A strategy exported from VolatiCloud runs on plain Freqtrade once the
package is installed:

```sh
pip install "volaticloud-indicators>=1,<2"
```

## Stability and versioning

From 1.0 the package follows [semantic versioning](https://semver.org).

**Same values** means this, and nothing looser: on each supported Freqtrade
engine, every block reproduces its golden values for that engine
(`tests/golden/<engine>/`) to a relative and absolute tolerance of 1e-9, on
x86_64, inside that engine's image as CI pins it by digest
(`freqtradeorg/freqtrade:2025.10` and `:2026.11`). Every 1.x computes the same
values as 1.0 in that sense, on both engines, for every block 1.0 published.

Values are published per engine: each engine's golden values are that
engine's published values. They agree to float noise everywhere except
STOCH_RSI on candles with no range, where TA-Lib 0.8 (Freqtrade 2026.11)
answers differently from TA-Lib 0.6 (2025.10) by up to 100;
`python tools/golden_drift.py 2025.10 2026.11` shows it. VolatiCloud runs
2026.11. Candles with missing values (NaN open, high, low or close) are
pinned only where a block's goldens hold the `missing_close` set, where only
the close is missing: SUPERTREND_TRAILING from 1.3.0, whose true range there
follows Pine's documented `ta.tr(handle_na)` rule. A candle with no high or
low is pinned for no block. SUPERTREND_TRAILING's RMA re-seeds after one as
the documented `pine_rma` equivalent does. That is not part of the 1.x value
promise until a real Pine run verifies it (#30). Two more cases fall
outside the promise:

- **A plain `pip install`** outside an engine image runs on whatever pandas
  and TA-Lib pip resolves. CI checks that against the newest engine's golden
  values (Python 3.11 to 3.13), so with TA-Lib 0.8 or later the values are
  2026.11's. With an older TA-Lib, STOCH_RSI on candles with no range gives
  2025.10's values instead.
- **Another architecture** (an arm64 laptop) rounds the last bits differently:
  up to 1e-7 relative and 1e-6 absolute on long recursive blocks.

**The public interface** is what the promise covers:

- the names `volaticloud_indicators` exports: `compute`, `catalog`,
  `export_catalog`, `counts`, `block_ids`, `__version__`, and the errors
  `BuildingBlockError`, `ParameterError` and `UnknownBlockError`;
- `python -m volaticloud_indicators`, which prints catalog.json;
- catalog.json at its `schema_version`;
- from 1.1, its `categories` (each one's key, `order`, `icon` and `i18n`
  keys; the English `label` and `description` are texts) and every block's
  `ordered` windows, as `tests/contract/1.1.json` records them;
- from 1.2, each category's `palette` slot, as `tests/contract/1.2.json` records it;
- from 1.4, DIVERGENCE's `CMO_CHANDE` oscillator and the session blocks'
  `session_gap_free` and `prev_session_complete` outputs, as
  `tests/contract/1.4.json` records them;
- every published block: its id, kind, `min_engine`, `directions`, the
  kind of its convergence,
  parameters (name, type, default, bounds, select options, `step`,
  `decimals`, `column`, `optimisable` and its hyperopt choices, default range
  and `safe_max`), outputs (key, role) and the values it computes, as above;
- the engines it runs on, Freqtrade 2025.10 and 2026.11, and its dependency
  floors: Python 3.11, numpy 1.26, pandas 2.2 and TA-Lib 0.6.8, the oldest a
  supported engine image ships. A strategy pinned to `>=1,<2` keeps installing
  wherever 1.0 installed.

Everything else is internal and may change in any release: the modules
`registry`, `blocks`, `lookahead`, `events` and `warmup` (the last three are
the test harness this README cites, documented so its checks can be read, not
called), and everything under `tools/`.

**A major release (2.0)** is the only one that may:

- remove or rename a block, a parameter, a select option, a hyperopt choice
  or an output;
- change a parameter's type, default, step, decimals, column flag,
  optimisable flag or hyperopt default range, or an output's role, a
  Pattern's or Market event's directions, or a convergence's kind;
- narrow a parameter's bounds or a hyperopt `safe_max`;
- raise any block's `min_engine`, drop a supported engine, or raise the
  Python or any dependency floor;
- raise `schema_version`;
- change a value a block computes on a supported engine;
- remove a category, or change its key, `order`, `icon`, `i18n` keys or
  `palette` slot;
- change an existing block's `ordered` windows, adding a chain included: a
  host refuses saves by them.

In practice a value never changes: a wrong block is fixed under a new id and
the old one is frozen as legacy (see Guarantees), and legacy is one-way.

**A minor release** may add blocks, parameters whose default keeps every
existing value, select options, outputs, categories and catalog keys; widen bounds or a
hyperopt `safe_max`; mark a block legacy; make a declared `lookback`,
`warmup` or `convergence` more accurate; and support a new Freqtrade engine,
whose golden values are captured and whose differences from the others are
named in the changelog. A reader of catalog.json ignores keys it does not
know.

**A patch release** fixes documentation, texts (`i18n`, `source`) and tests,
and never changes a value.

`tests/contract/1.0.json` records all of the above as 1.0 published it, and
`tests/contract/1.1.json` what 1.1 added, `tests/contract/1.2.json` and
`tests/contract/1.4.json` what 1.2 and 1.4 added; the tests hold every later
1.x to each, each rule mutation-checked. The tests pin each
file's sha256: changing it is an explicit act a review sees, never a
regeneration.

## Guarantees

- **No look-ahead.** A block's value at candle *t* never depends on a candle after
  *t*. The test suite checks this for every block at its defaults and at each
  parameter's smallest allowed value: computing on the full series and on each
  truncated prefix must give the same values and the same NaN positions. A
  block that fails this check cannot ship. The smallest allowed values are the
  ones every supported engine's TA-Lib accepts, so no case is skipped.
- **Published outputs do not change.** Each block's outputs on fixed candles are
  committed as golden values, per Freqtrade engine (`tests/golden/<engine>/`):
  a block computes on the engine's pandas and TA-Lib, and those can change its
  values. Between 2025.10 and 2026.11 that is float noise everywhere except
  STOCH_RSI on candles with no range, where TA-Lib 0.8 answers differently
  (by up to 100). Each engine's golden values are its published values
  (Stability and versioning says to what precision); see the
  [changelog](CHANGELOG.md). `python tools/golden_drift.py 2025.10 2026.11` shows where two
  engines differ. When a block turns out to be wrong, the fix ships under a new
  id. The old id stays frozen and is marked
  `legacy`, so strategies that already use it keep computing exactly what they
  computed before.

## The catalog

`python -m volaticloud_indicators` prints `catalog.json`. Its `categories`
(1.1) are the sections a picker lists blocks under, in palette order: each a
`key` (what a block's `category` names), `order`, an `icon` key (a host draws
its generic glyph for one it does not know), and the English `label` and
`description`, and `i18n`, the keys a host's locales hold their texts at.
From 1.2 each also names its `palette` slot (`categorical-1` to
`categorical-12`): the entry of the host's categorical palette it is drawn
in, resolved per theme and mode by the host, never picked by its place, so a
new category recolours none.
A minor version may add a
category, so a host lists the ones the catalog publishes, never its own.

It describes every block:

- its id, kind (`indicator`, `pattern` or `market_event`), category, and
  `order`, its place in a palette;
- typed parameters with defaults, bounds, hyperopt ranges for the ones you can
  optimise, and `step`/`decimals` for real-valued ones; a `column` parameter
  names a dataframe column;
- outputs with their value range, the `levels` they are conventionally read
  against (RSI's 30 and 70, ADX's 25, MACD's zero line), the `pane` a
  chart draws them in (`price` over the candles, or `own`), and their `role`:
  `signal` (detected), `level` (a Market event's held price) or `line` (a
  series compared as a number). Select outputs by role, never by key: a later
  minor version may add a zone, an event-anchored line or a second signal
  without a new schema;
- the oldest Freqtrade release it runs on;
- i18n keys for its texts;
- for legacy blocks, the id of the replacement;
- `ordered` (1.1): the windows whose meaning depends on their order, each a
  chain of int parameters that must strictly increase: MACD, PPO and ADOSC
  `[["fast", "slow"]]`, ULTOSC `[["fast", "medium", "slow"]]`, `[]` for every
  other block. A host refuses a value out of order, and a hyperopt range whose
  maximum is not below the next window's minimum, when a strategy is saved:
  each such epoch duplicates an ordered one or computes a flat line.
  `compute()` never refuses: a strategy stored with `fast >= slow` keeps
  computing what it did, and a host refuses it only when that block is next
  edited. `ordered` narrows what a host lets a user save, never a value the
  package computes, so it is not a narrowing of bounds. The hyperopt default ranges are frozen and overlap,
  so a host narrows them before it offers them;
- for session-anchored blocks, their `warmup`: how many whole sessions of the
  length their anchor parameter chooses (a UTC day, a week from Monday, or a
  month, counted as 31 days) must be loaded before their first value. A
  session counts as whole once its first candle is in the data, unless the
  data starts inside it: candles missing inside a session (an exchange
  outage, a delisting pause) are not detected, and the block computes over
  the candles that are there. `tests/test_session_gaps.py` pins this;
  folding such gaps into those values would change published values, so only
  2.0 may. From 1.4 a block says whether its session is gap-free in outputs
  of its own, which a strategy can gate on, each 1 or 0:
  `session_gap_free` (the current session so far, through this candle) and
  `prev_session_complete` (the previous session, read after it ended). Both
  read one rule: a session is gap-free when its candles (high, low and close
  present) are exactly the candle grid from the first grid point at or after
  the session start, stepping by the timeframe, with none missing up to this
  candle or up to the session's end. Candles offset from the session start
  (hourly candles at xx:13:20) and a timeframe that does not tile the session
  (1w candles on a month, 3d on a week) are gap-free. The timeframe is the
  smallest spacing of the candle dates so far, so the data's first candle
  reads 0 even when it opens its session; from the second candle on, a
  session reads 1 from its first candle when that is its first grid point.
  What they cannot see: Freqtrade fills a missing candle between the first
  and last it holds with one whose open, high, low and close are the previous
  close and whose volume is 0 (`ohlcv_fill_up_missing_data`), in backtesting,
  hyperopt and live alike. That candle counts as present, so inside Freqtrade
  an exchange outage reads gap-free; these outputs catch only what Freqtrade
  leaves missing, such as data that starts inside a session;
- for every other block, its `lookback`: the candles it needs before its first
  value, the sum of its `stages` (each the largest of the period parameters it
  names: windows side by side share a stage, chained windows are stages of
  their own) plus a fixed number of `candles` (a pattern's TA-Lib lookback).
  Ichimoku is `(conv, base, span)` then `(base)`: its widest window plus its
  shift. A block whose calculation a select parameter chooses (the Moving
  Average's `type`) declares a lookback per option instead (`param`,
  `options`). The tests measure every declaration against the block's output;
- for a recursive block, its `convergence`: the candles after which its value
  no longer depends on where the loaded history starts, within 1e-6 of the
  output's typical size (`warmup.TOLERANCE`), and exactly for an output of
  whole numbers (a direction). An EMA has a value after its period but
  settles only after up to 11 periods, Wilder's RSI and ATR after up to 17;
  a live bot with short history and a backtest with long history disagree
  until then. Same shape as `lookback`, whose stages may carry `scales`, a
  multiplier per period (EMA: 11). `null` for a block that has converged at
  its lookback (a window: SMA, Bollinger Bands). A host must load the
  `lookback`, and loads the convergence where the exchange has that much
  history. `warmup.measure_convergence` measures it. The tests hold every
  declaration to it at every numeric parameter's minimum, default and maximum
  jointly, on ten frames (BTC/USDT and random walks calm to wild, flat and
  trending), and at 30 random mid-grid settings on twenty more walks: never
  short, and never more than twice the need plus 100. A formula declares
  about 20% over the worst measured. SAR and the trailing Supertrend settle at
  a reversal, a heavy-tailed first-passage time no formula bounds: their
  declaration is a **percentile, not a bound**, twice the worst seen over 200
  seeds with dense starts (SAR 3400 candles, Supertrend 16 periods plus 2400),
  and a rarer history can settle later. `SSL`, `QFL` and `PMAX` hold a state
  until an event too: theirs is the 98th percentile over 200 random walks of
  12,000 candles, calm to wild, with ordinary and heavy wicks. No percentile
  declaration exceeds 5000 candles (`registry.PERCENTILE_MAX_CANDLES`), past
  which most exchanges serve no startup history; a calm market with a wide
  multiplier can carry the state longer. A convergence says which it is in
  `kind`: `bound` for a declaration over the worst measured, `percentile`
  for one a history can exceed (SAR, the trailing Supertrend, `SSL`, `QFL`,
  `PMAX`), so a host need not keep its own list. `cumulative` marks a running total (OBV, A/D): its level depends
  on the first candle loaded whatever the history, and only its changes
  converge;
- for patterns and market events, the `directions` their one `signal` output
  fires in. `signal` is +1 on a candle where a bullish form completes, -1
  where a bearish one does, and 0 elsewhere, never NaN: a Pattern reads 0, not
  NaN, during its TA-Lib lookback too, so its warm-up is its declared
  `lookback`, not where its output starts. A block whose `directions` is empty
  (the dojis, Rickshaw Man, and the candle types whose TA-Lib sign is only
  the candle's colour: Spinning Top, Marubozu, Closing Marubozu, Long and
  Short Line, High Wave) has no direction: `signal` reads +1 where it is detected and never
  -1, and that +1 is not "bullish". A consumer offers a direction filter only
  from `directions`, so "bullish Doji" cannot be asked for. A pattern is
  detected, never compared as a number. The key `signal` is reserved for
  this output (MACD's signal line keeps the key it was published with);
- for market events, their `confirmation_delay`: `{"candles": n, "param":
  name}`, the candles between the event and the candle that confirms it,
  `n` plus the value of the int parameter `name` when there is one (a swing
  confirmed after `right` candles). `signal` fires on the confirmation candle,
  never on the event candle, which would read the candles that confirm it;
- for market events, their referenceable levels: every output other than
  `signal`. A level holds the value the latest event that set it gave, from
  that event's confirmation candle until a later event replaces it: NaN before
  the first, never cleared in between, so it changes only on a candle where
  `signal` fires. A block has one signal, so a candle that confirms a bullish
  and a bearish event at once reads 0 and moves no level.
  `volaticloud_indicators.events.find_event_violations` checks a block against
  these rules, at its parameters' corners and on every candle set, as
  `lookahead.find_lookahead` checks the look-ahead property. A held level
  depends on where history starts: a live bot and a backtest read a different
  level until the first event both have seen sets it. That is the data, not
  the block, so convergence covers a Market event's signal and lines, and
  `measure_convergence` compares each level from the first event that sets it
  once those have converged.

The committed `catalog.json` is checked against the export in CI.

## Compatibility

Python 3.11+, pandas 2.2+, TA-Lib 0.6.8+ (the oldest TA-Lib a supported
Freqtrade image ships, 2025.10's). STOCH_RSI on candles with no range gives
2026.11's published values with TA-Lib 0.8+ and 2025.10's with an older one;
every other value is the same on both. CI also runs the full suite inside the Freqtrade images
VolatiCloud runs (`freqtradeorg/freqtrade:2025.10` and `:2026.11`, pinned by
digest).

## Development

```sh
pip install -e ".[test]" ruff==0.17.6
pytest
ruff check . && ruff format --check .
```

To add a block, register its function together with its catalog `Entry` in
`src/volaticloud_indicators/blocks/`, declaring its `lookback` (or a session
block's `warmup`), and for a recursive block its measured `convergence`
(`warmup.measure_convergence`; tests/test_convergence.py holds it), with tests
that check it against its published definition (by hand-worked values or an
independent reference). A Market event also declares its `confirmation_delay`,
and its own tests place events by hand and assert the signal lands that many
candles later; `events.find_event_violations` holds its signal and levels to
the contract on every candle set.
Then add its parameter sets to `tools/block_golden_params.json`, capture its
golden values with `tools/capture_block_goldens.py` (see tools/README.md), and
re-export `catalog.json`. Never regenerate `tests/contract/1.0.json`: it is the
1.0 promise, and a test that fails against it is a major change.

To release, set the version in `src/volaticloud_indicators/_version.py`, open
CHANGELOG.md with it, merge, and push the tag `vX.Y.Z` on that commit of main:
`.github/workflows/release.yml` publishes it to PyPI and refuses a tag that is
not on main or disagrees with either file.

Library policy: TA-Lib where it has the calculation; otherwise our own code. TA-Lib's calculation is not used where it is not the published one (its CMO is 2 * RSI - 100, not Chande's) or loses precision at crypto prices (its STDDEV's running sums); the block's `source` says which, and a test pins the difference.
Implementations of indicators that only exist in GPL-licensed code are written
from the published formula, and the block cites that source. No GPL, LGPL or
Commons-Clause code is used.

## Licence

MIT. See [LICENSE](LICENSE).
