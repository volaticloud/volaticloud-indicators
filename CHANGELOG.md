# Changelog

## 1.4.0

Additive: `schema_version` stays 4, no frozen field changes, and no published
golden value moves. `tests/contract/1.4.json` freezes the additions.

- DIVERGENCE's `CMO` oscillator is TA-Lib's CMO (#29), which smooths as RSI
  does (2 * RSI - 100), not the `CMO` block, Chande's original. Its values
  are published, so it stays, and its `source` now says so. A new select
  option and hyperopt choice, `CMO_CHANDE`, reads the `CMO` block. A strategy
  that hyperopts `oscillator` sees one more choice. Three parameter sets, two
  on `CMO_CHANDE` and one on `CMO` (which no golden case read before), 18
  cases over the six admission candle sets, are appended to each engine's
  `tests/golden/<engine>/DIVERGENCE.json`, captured on x86_64 by the
  capture-goldens job; the cases already there are byte-identical.
- Session completeness (#26). `VWAP_SESSION`, `VWAP_BANDS` and
  `SESSION_LEVELS` gain `session_gap_free`, 1 where the current session is
  gap-free so far (through this candle), else 0. `PIVOT_SESSION` and
  `SESSION_LEVELS` gain `prev_session_complete`, 1 where the
  calendar-previous session was gap-free to its end, else 0. Both read one
  rule: a session is gap-free when its candles (high, low and close present)
  are exactly the candle grid from the first grid point at or after the
  session start, stepping by the timeframe. An offset grid (hourly candles at
  xx:13:20) or a timeframe that does not tile the session (1w on a month, 3d
  on a week) is gap-free. The timeframe is the smallest positive spacing of
  the candle dates so far, so the data's first candle reads 0 and no value
  reads a later candle. They are `line` outputs with range (0, 1): an
  indicator's outputs are all lines. The frozen outputs do not move, and a
  session with candles missing inside it is still computed over the candles
  that are there (#6). On month_cross the gapped week and February read 0
  from the missing Monday on, and the sessions after them read
  `prev_session_complete` 0. Inside Freqtrade these outputs do not see an
  exchange outage: Freqtrade fills a missing candle with one at the previous
  close and volume 0, which counts as present. The capture-goldens job added
  the new keys to the existing cases with `--recapture`, which now adds an
  output a case lacks, holds the keys it has to machine noise and refuses one
  the block no longer returns. The keys already there are byte-identical.

## 1.3.0

A value fix confined to candles no golden held, plus tests and texts:
`schema_version` stays 4, no frozen field changes, and no published golden
value moves.

- `SUPERTREND_TRAILING` after a missing close (#7). Pine's `ta.atr` reads
  `ta.tr(true)`, whose true range after a candle with no close is
  high - low. The block gave NaN there, so its RMA re-seeded `period` candles
  later than it should have. It now uses high - low. Both `line` and
  `direction` can change, and only on frames with a missing close, from the
  candle after it onward. On `missing_close`, `line` moves by more than 0.1%
  for about `period` candles after each hole and by more than 1e-6 relative
  for several times `period`. A smaller difference decays from there and
  lasts until the frame ends. `direction` changes where the moved line
  crosses close, or where 1.2.0 had no ATR yet: rows 310–341 at period 10,
  302–340 at period 7, and 151, 302–309 and 451–452 at period 1. No golden
  held a missing value, so no published value moves. The Pine emulator in
  `tests/test_wave0.py` now models Pine's `na`. A new candle set,
  `missing_close` (`tools/make_missing_close.py`), has its close missing
  alone and in a run of ten, with high and low always present. It pins the
  block's values there from 1.3.0. Three cases on it are appended to each
  engine's existing `tests/golden/<engine>/SUPERTREND_TRAILING.json`,
  captured on x86_64 by the capture-goldens job, and the 15 cases already
  there are byte-identical. A candle with no high or low is not pinned. The
  RMA goes na there and re-seeds from the SMA of the next `period` true
  ranges, as the documented `pine_rma` equivalent does. The built-in's
  reference says it ignores na sources, so that is outside the 1.x value
  promise until a real Pine run settles it (#30). A test marked as current
  behaviour holds it at periods 1, 10 and 100.
- Session blocks state what a whole session is (#6). A session counts as
  whole once its first candle is in the data, unless the data starts inside
  it. Candles missing inside a session are not detected, and `VWAP_SESSION`,
  `VWAP_BANDS`, `PIVOT_SESSION` and `SESSION_LEVELS` compute over the candles
  that are there. Each block's `source`, the module docstring and the README
  say so, and `tests/test_session_gaps.py` pins it on month_cross's gapped
  week and month. Detecting such gaps would move published values, so it
  waits for 2.0.
- `CDL_THREE_LINE_STRIKE`'s `source` states its direction (#18): TA-Lib's,
  +1 for three white candles then a black strike and -1 for three black then
  a white one, the opposite of Bulkowski's names. A test holds the signal to
  that text on the pattern candles.
- `CDL_HIKKAKE_MODIFIED`'s confirmation (±200 in TA-Lib) is now exercised
  (#18). It never fired on the pattern candles, so the test adds one
  confirming candle after each formation and checks that both directions read
  as their sign.
- `CMO` is held to TA-Lib's `CMOU` (#28), Chande's unsmoothed original, which
  TA-Lib added in 0.8.1 (its `CMO` smooths as RSI does). The two agree to
  1e-9, NaN for NaN, on every candle set CMO's goldens hold, at periods 2, 9,
  14 and 100. The test runs where TA-Lib has `CMOU` and must run in the
  2026.11 engine image. Delegating to `CMOU` waits for the engine floor to
  pass 2025.10, whose TA-Lib 0.6.8 lacks it.

## 1.2.0

Additive: `schema_version` stays 4, no frozen field changes, and no golden
value moves.

- `palette` on every category (VolatiCloud #5224): the slot of the host's
  categorical palette the category is drawn in, `categorical-1` to
  `categorical-12`. A host coloured categories by their place in the list, so
  inserting or moving one recoloured every category after it; it now reads
  the category's slot. The slot is semantic, not a colour: the host resolves
  it in its own design system, per theme and light or dark mode. The six take
  slots 1 to 6, the colours VolatiCloud's console already drew them in. The
  registry refuses a malformed or out-of-range slot and two categories in one
  slot.
- `palette` is frozen for the rest of 1.x: `tests/contract/1.2.json` records
  each category's slot as 1.2.0 publishes it, its sha256 pinned. A later 1.x
  may add a category in a free slot, never move one.

## 1.1.2

Tests only: no value, key or catalog field changes.

- The 1.1 contract test asserts that the contract's categories are a subset
  of the live ones, in their order, instead of the same list. A 1.x minor
  may add a category (README), and the test now lets it; removing or
  reordering one still fails. `tests/contract/1.1.json` is unchanged.

## 1.1.1

Tests and documentation: no value, key or catalog field changes.

- `categories` and `ordered` are frozen for the rest of 1.x, as 1.0's fields
  are. `tests/contract/1.1.json` records them as 1.1.0 published them, its
  sha256 pinned, and each rule is mutation-checked: no category may go, move,
  be redrawn or change the keys its texts are at, and no existing block's
  ordered windows may change. README's public interface lists both.
- The registry refuses two categories at one palette `order`.

## 1.1.0

Additive: `schema_version` stays 4, no frozen field changes, and no golden
value moves.

- `categories` in catalog.json (VolatiCloud #5187): the picker's sections in
  palette order, each with its `order`, `icon` key, English `label` and
  `description`, and `i18n`, the keys the console's locales hold their texts
  at. A host lists them from the catalog, so a new category needs
  no change to its code.
- `ordered` on every block (VolatiCloud #5204): the windows whose meaning
  depends on their order. MACD, PPO and ADOSC declare `[["fast", "slow"]]`,
  ULTOSC `[["fast", "medium", "slow"]]`. A host refuses values and hyperopt
  ranges out of that order when a strategy is saved; `compute()` still runs
  any stored value as before. The registry refuses a chain that names a
  missing or non-int parameter, or whose defaults do not strictly increase.
- `SUPERTREND_TRAILING` runs its trailing recursion over Python floats instead
  of indexing numpy arrays row by row: about 8.6 times faster on a month of 1m
  candles (127 ms to 15 ms per compute, so 6.4 s to 0.7 s for 50 hyperopt
  candidates). The values are bit-identical to 1.0.0's, held to the 1.0 loop
  by `tests/test_supertrend_fast_path.py` with missing candles included.

## 1.0.0

The interface is stable (VolatiCloud #5120). No block computes anything
differently from 0.13.0, and no golden value moves.

- Semantic versioning from here. README's "Stability and versioning" says
  what "same values" means: each engine's golden values at 1e-9, on x86_64,
  in the engine images CI pins (Freqtrade 2025.10 and 2026.11). It names the
  two cases outside the promise: STOCH_RSI on candles with no range under a
  plain pip install with TA-Lib older than 0.8, and last-bit differences on
  other architectures. It also says what each kind of release may change.
  Raising a block's `min_engine`, dropping 2025.10 or 2026.11, or raising the
  Python, numpy, pandas or TA-Lib floor is a major release. `registry`,
  `blocks`, `lookahead`, `events`, `warmup` and `tools/` are internal.
- `tests/contract/1.0.json` freezes everything 1.0 publishes:
  - the 114 blocks, with their kinds, `min_engine`, directions and legacy
    flags;
  - every parameter's type, default, bounds, options, step, decimals,
    column and optimisable flags, and hyperopt ranges and choices;
  - outputs, with their keys and roles;
  - the engines and the dependency floors.
  Each of its 24 rules is mutation-checked, and the tests pin the file's
  sha256.
- `counts()`, and `counts` in catalog.json: distinct calculations per kind,
  legacy left out, so a page states "46 indicators, 61 candle patterns and 5
  market events" from the catalog and never one blended total. The Moving
  Average counts as its eight types. Additive: `schema_version` stays 4.
- A convergence declares its `kind`: `bound` (a formula over the worst
  measured) or `percentile` (SAR, `SUPERTREND_TRAILING`, `SSL`, `QFL` and
  `PMAX`: a heavy-tailed first-passage time a history can exceed). It was
  prose only, so a host had to keep its own list. The key is added, so
  `schema_version` stays 4 (README: a minor-shaped addition a reader may
  ignore; a reader of 4 reads every convergence as before). The kind is
  frozen with the rest of the contract.
- On PyPI: `pip install "volaticloud-indicators>=1,<2"`. A `vX.Y.Z` tag
  publishes through PyPI trusted publishing. Publishing waits until the
  tagged commit is on main, every CI job on that commit has passed, and the
  tag, `_version.py` and this changelog agree. CI builds and installs the
  wheel on every change.
- Development Status is Production/Stable.

## 0.13.0

Wave 2: our own blocks (VolatiCloud #5115 to #5119), floor-safe on every
supported engine, golden values on both captured on x86_64.

- The first Market events, category `market_events`, each stamped on its
  confirming candle with held levels: `DIVERGENCE` (regular or hidden, price
  against RSI, MFI, CCI, MOM, ROC, WILLR or CMO; confirmed `right` candles
  later), `SWING` (confirmed swing lows and highs), `STRUCTURE` (break of
  structure / change of character on a close beyond the latest swing), `FVG`
  (three-candle fair-value gaps, confirmed on the third) and `QFL` (a base
  cracked below its bounce). All are look-ahead free: no swing is known
  before its `right` candles have closed.
- `VWAP_BANDS` (session VWAP with volume-weighted sigma bands) and
  `SESSION_LEVELS` (the session's open and running high and low, and the
  previous session's high, low and close), anchored at the UTC day, week or
  month.
- `ATH_DRAWDOWN`: percent below the highest high of the last `period`
  candles; a true all-time high would depend on the history loaded.
- `LAGUERRE_RSI` (Ehlers 2004), `SSL` (Beckers), `VFI` (Katsanos 2004) and
  `PMAX` (Ozbilgic), clean-room from their published formulas.
- A block's category is one of trend, momentum, volatility, volume, patterns
  and market_events, and a Pattern is in patterns and a Market event in
  market_events: each kind has its own picker section.
- Convergence measured as 0.11.0 measures it (joint corners, every select
  option, ten frames, 30 mid-grid settings on twenty more walks, and the
  review's 60-walk stress), about 20% over the worst measured: `DIVERGENCE`
  7 oscillator periods plus its swing and gap candles, `VFI`
  1.2 x each length window + 8 x its signal + 30. Empirical worst cases, not
  bounded by any formula in the periods, for `STRUCTURE` and `LAGUERRE_RSI`.
- `SSL`, `QFL` and `PMAX` hold a state until an event (a close leaving the
  channel, a base bouncing then cracking, a trailing stop flipping): a
  heavy-tailed first-passage time. Their declaration is a **percentile, not a
  bound**: the 98th percentile over 200 random walks of 12,000 candles
  (volatility 0.05% to 3% per candle, wicks one and five times it, dense
  starts, every parameter corner and every PMAX MA type, which measured
  alike), rounded up and never above 5000 candles, past which most exchanges
  serve no startup history (`registry.PERCENTILE_MAX_CANDLES`; a test holds
  every percentile declaration to it). `SSL` 2n + 1000, `QFL` left + right +
  900, `PMAX` 5000, its 98th percentile being past the cap at every
  multiplier-10 corner. A calm market with a wide multiplier can carry the
  state longer.
- `VFI` is undefined where no volume traded over its window: TA-Lib's running
  average leaves a residue there where it should give 0, which read as noise
  over noise. Its smoothing skips the undefined candles and carries on after
  them.
- A swing needs a candle after it: `right` below 1 raises `ParameterError`
  for `SWING`, `STRUCTURE`, `DIVERGENCE` and `QFL`.
- `VWAP_BANDS` and `SESSION_LEVELS` warm up in whole sessions, which a host
  converts to candles; a harness that reads their convergence in candles
  reads 0.
- The look-ahead test also runs every option of each select parameter.
- No existing block computes anything differently.

## 0.12.0

Wave 1d: every TA-Lib candle pattern (VolatiCloud #5114).

- The 55 candle patterns TA-Lib has beyond the six already shipped, each one
  Pattern block with one `signal` (+1 bullish, -1 bearish, 0 none), the
  directions TA-Lib fires it in, and TA-Lib's own lookback. With them all 61
  of TA-Lib's candle functions are Pattern blocks, once each.
- Patterns compute at TA-Lib's defaults; a penetration is cited in `source`
  (Abandoned Baby, Evening and Morning Doji Star 0.3; Dark Cloud Cover and
  Mat Hold 0.5).
- Hikkake marks the candle where the pattern forms and, again, the candle
  that confirms it; both read as its direction.
- Dragonfly, Gravestone and Long-Legged Doji and Rickshaw Man report only
  "detected" (+1), as Doji does.
- Spinning Top, Marubozu, Closing Marubozu, Long Line, Short Line and High
  Wave report only "detected" (+1), as Doji does: TA-Lib's sign for each is
  the colour of the candle, not a direction (measured: it equals the
  candle's colour on every firing), so they declare no `directions`.
- A new admission candle set, `patterns` (tools/make_pattern_candles.py), on
  which every Pattern fires in every direction it declares: on the ordinary
  sets 29 of the 55 never fired, so their look-ahead check and golden values
  were zeros. Every admitted block gains golden values on it; none already
  published changed.
- All run on every supported engine. Golden values on both engines, captured
  on x86_64. No existing block computes anything differently.

## 0.11.0

The Market event contract (#9) and warm-up that means converged (#11), for
VolatiCloud #5081. catalog.json's `schema_version` is now 4, which breaks a
schema-3 reader: `confirmation_delay` was a number and is an object.

- `confirmation_delay` is `{candles, param}`: a fixed number of candles plus,
  where a parameter sets it, that parameter's value (a swing confirmed
  `right` candles later).
- Every output has a `role`: `signal`, `level` or `line`. A reader selects
  outputs by role, never by key, so a zone, an event-anchored line or a
  signal per direction can come in a minor version. Schema 4 carries one
  signal per block, keyed `signal`.
- A Market event's signal is stamped on the candle that confirms it, reads 0
  (never NaN) and only in its declared directions; a candle that confirms
  both directions reads 0. Its levels are held from the event that sets
  them, NaN before the first, never cleared, and move only where the signal
  fires. `events.find_event_violations` checks all of it, and every Market
  event is held to it at its parameters' corners on every candle set. A
  held level depends on where history starts: live and backtest may read a
  different level until the next event both see.
- An output key is declared once, a field written once, and `signal` is
  reserved for detectable blocks (MACD's and PPO's published `signal` lines
  keep the key, as lines).
- Pattern goldens gain a `forms` candle set on which every Pattern fires in
  each direction it declares; the earlier cases are byte-identical.
- `convergence`: for a recursive block, the candles after which its value no
  longer depends on where the loaded history starts, within 1e-6 of the
  output's size and exactly for a direction. Same shape as `lookback`, whose
  stages gain `scales` (an EMA of n settles after up to 11n). MA declares one
  per type. `cumulative` marks OBV and A/D: their level never converges.
- `warmup.measure_convergence` measures it, with a noise floor per output
  (1e-9 of the price scale on the price pane, of the output's own size on
  its own), and compares a level from the first event after the rest has
  converged. The tests hold every declaration at every numeric parameter's
  minimum, default and maximum jointly, on ten frames (BTC/USDT 1h and random
  walks calm to wild, flat and trending), and at 30 random mid-grid settings
  per block on twenty more walks: never short, and at most twice the need
  plus 100. KAMA, whose settling is concave in its period, declares the safe
  line, 16n + 120.
- Measured declarations, each about 20% over the worst measured across the
  tests and a 60-walk stress: EMA 11n, DEMA 12n, TEMA 14n, T3 15n; RSI 17n;
  ATR 17n, NATR 18n; ADX 21n + 200; STOCH_RSI 22 RSI periods; MACD and PPO
  13 x the slower average + 10 x the signal, PPO's signal 8 (a slow signal
  settles on its own); TRIX 15n; KC 10 x its period and 16 x its ATR
  period; the Supertrend bands 18n; ADOSC 11 x the slower average.
- No formula bounds SAR (it settles at a reversal) or the trailing
  Supertrend (its line holds until it flips, rarely at a wide multiplier):
  each settle time is a heavy-tailed first-passage time, so each declares a
  **percentile, not a bound**, twice the worst seen over 200 seeds with dense
  starts: SAR 3400 candles (1696 worst) and Supertrend 16n + 2400 (1276 worst
  at period 10, 1907 at period 100). A rarer history can settle later.
- `lookback` keeps meaning the first value: a host must load it, and loads the
  convergence where the exchange has that much history.
- No block computes anything differently.

## 0.10.0

Wave 1c: volatility and volume blocks (VolatiCloud #5113).

- `NATR`: Wilder's average true range as a percent of the close, so one
  threshold reads the same on every pair.
- `STDDEV`: the population standard deviation of a source over the period,
  computed two-pass per window. TA-Lib's STDDEV is not used: its running
  sums of squares cancel at crypto prices, 5% off on a near-flat window of BTC
  near 94,000, and differently on x86 and arm.
- `ZSCORE`: a source's distance from its simple average in standard
  deviations, the deviation as `STDDEV` computes it; 0 where the window is
  flat.
- `ADOSC`: the Chaikin oscillator, the fast minus the slow EMA of the
  accumulation/distribution line.
- `NATR` at period 1 is 100 * true range / close, computed here: TA-Lib's
  NATR returns the raw true range at period 1, in price units.
- `ZSCORE` starts at period 3: over two values the z-score is always +-1.
- `STDDEV` and `ZSCORE` read exactly 0 on a flat window (every value equal),
  where an average an ulp off the value made the deviation 1e-12.
- `ADOSC` takes the shorter period as the fast one whatever order they are
  given in: TA-Lib subtracts its averages as given, so a swap flipped the
  sign.
- Golden values: ULTOSC gains a 2/2/2 case. PPO's 2/2/2 case, which read 0
  everywhere (fast equal to slow), is replaced by 2/3/2. 0.9.0 was never
  tagged, so no published release carried the removed cases.
- All four run on every supported engine. Golden values on both engines,
  captured on x86_64. No existing block computes anything differently.

## 0.9.0

Wave 1b: momentum and oscillator blocks (VolatiCloud #5112).

- `ULTOSC`: Larry Williams' Ultimate Oscillator, its three windows each a
  parameter, from 2 (at 1 TA-Lib's first value depends on the machine).
- `PPO`: the percentage price oscillator over exponential averages, with an
  EMA signal line and the histogram, as StockCharts defines it (Appel).
- `CMO`: the Chande Momentum Oscillator from its published formula, gains and
  losses summed over the period; 0 where price did not move. TA-Lib's CMO is
  not used: it smooths as RSI does and equals 2 * RSI - 100, up to 45 points
  away from Chande's on ordinary candles.
- `TRIX`: Hutson's one-candle percent change of a triple EMA.
- All four run on every supported engine. Golden values on both engines,
  captured on x86_64. No existing block computes anything differently.

## 0.7.0

Wave 1a: the Moving Average family and trend blocks (VolatiCloud #5111).

- `MA`, one Moving Average with a `type` over TA-Lib's classic averages that
  share a period and a source (SMA, EMA, WMA, DEMA, TEMA, TRIMA, KAMA, T3,
  mapped to `talib.MA_Type` by name). The type is a categorical hyperopt
  parameter. Period starts at 2: at 1 every type is the price itself. MAMA is
  not a type: it has no period and two lines, and will be a block of its own.
- SMA, EMA, WMA, DEMA, TEMA and KAMA are legacy, replaced by `MA` (decision
  35 of VolatiCloud #5081: one Moving Average in pickers). They compute
  exactly as before; their golden values are unchanged.
- `AROON`: Aroon up, down and its oscillator in one block (Chande).
- `LINREG`: the least-squares line (LSMA), its slope and its next-candle
  forecast (TSF). TA-Lib's angle is left out: it is the slope's arctangent in
  price units per candle, so its degrees mean different things on every pair.
- A lookback may choose by a select parameter: `param` names it and
  `options` holds one lookback per option, because T3 needs six windows of its
  period and SMA one. catalog.json's
  `schema_version` is now 3: a reader of 2 would size these blocks at 0.
- All three run on every supported engine (TA-Lib 0.6.8 and up). Golden values
  on both engines, captured on x86_64.
- No existing block computes anything differently.

## 0.6.0

Every block declares the history it needs (VolatiCloud #5081, train F review).

- An entry declares exactly one of `warmup` (a session block, in sessions) and
  `lookback` (every other block, in candles). A lookback is the sum of its
  `stages`, each the largest of the period parameters it names, plus a fixed
  number of `candles`: windows computed side by side share a stage, chained
  windows are stages of their own. Ichimoku needs its widest window plus its
  shift (`(conv, base, span)` then `(base)`), not the sum of its periods; MACD
  its slow window plus its signal; DEMA and TEMA two and three of their period.
- Candle Patterns declare TA-Lib's own lookback as candles (Engulfing 2, Doji
  10, Hammer and Shooting star 11, Morning and Evening star 12), so a host
  loads that history before a pattern is read.
- tests/test_catalog.py measures every declaration against what the block
  computes, at its defaults, its bounds and random periods: never short, and
  long by at most a candle a stage and two.
- No block computes anything differently; golden values are unchanged.

## 0.5.0

Candle Patterns and the contract every Pattern and Market event keeps
(VolatiCloud #5104).

- Six candle Patterns from TA-Lib's candlestick recognition, each one output,
  `signal`: +1 on the candle that completes a bullish form, -1 a bearish one,
  0 elsewhere. `CDL_ENGULFING` (bullish and bearish), `CDL_HAMMER` and
  `CDL_MORNING_STAR` (bullish), `CDL_SHOOTING_STAR` and `CDL_EVENING_STAR`
  (bearish), and `CDL_DOJI`, which has no direction and reads +1 where it is
  detected.
- The catalog carries each entry's `directions` (empty for an indicator).
- The registry holds each kind to its contract: a Pattern is one bare
  `signal` output with range (-1, 1); a Market event declares its
  `confirmation_delay` and has a `signal`, its other outputs being the levels
  a condition may compare prices with; an indicator has neither directions
  nor a delay.
- The candle sets never complete a morning or evening star, so their
  look-ahead is also proven on a hand-built frame where every pattern fires.

## 0.4.0

Wave 0: the three original blocks that computed the wrong thing get corrections
under new ids (VolatiCloud #5110). The originals are frozen as legacy: they
compute exactly what they computed, their golden values are unchanged, and the
catalog points each one at its correction (`replaced_by`).

- `SUPERTREND_TRAILING` replaces `SUPERTREND`. It computes what TradingView's
  `ta.supertrend` computes, warm-up included: true range and Wilder's RMA
  seeded as Pine seeds them (the first value at candle `period - 1`, one candle
  before TA-Lib's ATR), bands around (high + low) / 2 that move only toward
  price, and a `line` on the lower band in an uptrend and the upper band in a
  downtrend. `direction` is +1 in an uptrend and -1 in a downtrend: the
  inverse of Pine's sign. Like Pine's, it is defined (-1) before the line is.
- `VWAP_SESSION` replaces `VWAP`: volume-weighted average of the typical price,
  restarting each UTC day, week (from Monday) or month (`anchor`). A candle
  without a price adds nothing to it and has no VWAP.
- `PIVOT_SESSION` replaces `PIVOT`: classic floor-trader pivot points (P,
  R1-R3, S1-S3) of the calendar-previous UTC day, week or month (`anchor`).
  When that session is not in the data whole (missing, begun before the data,
  or holding a candle without a price), the levels are missing; an older
  session never stands in for it.
- The session blocks declare their `warmup` in the catalog: one session for
  `VWAP_SESSION`, two for `PIVOT_SESSION`, so a host can load that much
  history before trading.
- `tests/data/month_cross.csv`, a candle set crossing month and week
  boundaries, with a missing day. Blocks admitted from now on are captured on
  it too; the original blocks' goldens are unchanged.
- `tools/capture_block_goldens.py` freezes the golden values of a block
  admitted after the package began; the capture-goldens job runs it too.

## 0.3.0

- Hyperopt from the catalog (VolatiCloud #5103): a `source` parameter is an
  optimisable categorical parameter. Its catalog entry carries
  `"hyperopt": {"choices": [...]}`, the options hyperopt picks among; a user
  may narrow them but never add one. No block computes anything differently.
- Every whole-number lookback parameter is declared `"period": true`, so a
  strategy's startup candles can be sized from the periods its blocks use.

## 0.2.1

- The smallest accepted value follows the platform engine, Freqtrade 2026.11:
  the moving averages (SMA, EMA, WMA, DEMA, TEMA, KAMA), KC's period and
  MACD's signal accept 1 again, which 2026.11 computes. No strategy the
  builder accepted before 0.2.0 is refused for them. MACD fast and slow, ADX,
  CCI, WILLR, MFI and BB stay at 2: TA-Lib refuses 1 on every engine.

## 0.2.0

- The remaining 26 original VolatiCloud indicators: SMA, EMA, WMA, DEMA, TEMA,
  KAMA, MACD, ADX, ICHIMOKU, SAR, SUPERTREND, PIVOT, STOCH, STOCH_RSI, CCI,
  WILLR, MOM, ROC, ATR, BB, KC, OBV, MFI, VWAP, CMF and AD. Each one computes
  what VolatiCloud's generated code computed for it, checked against golden
  values captured from that code on Freqtrade 2025.10 and 2026.11.
- Golden values are kept per engine in `tests/golden/<engine>/`.
- The smallest accepted period is 2, not 1, where TA-Lib refuses 1: MACD fast
  and slow, ADX, CCI, WILLR, MFI and BB. A value of 1 never computed.
- A legacy block must name its replacement.
- VWAP carries its last value forward through a window with no volume, as
  `qtpylib.rolling_vwap` did; it was NaN there.
- `compute()` accepts every value the code VolatiCloud generated before this
  package accepted: a fractional value for an int parameter is truncated, a
  value outside the catalog's bounds is computed as given, and `source` reads
  any column of the dataframe (`volume` included), an unknown parameter key is
  ignored, and a value of the wrong kind (text, null, a boolean, a list) takes
  the default. Only a number that is not finite, or a whole number beyond
  TA-Lib's C int, raises `ParameterError` (a huge one raised `OverflowError`).
- The smallest accepted period is also 2 for the moving averages, KC's period
  and MACD's signal, which TA-Lib on Freqtrade 2025.10 refuses at 1. A stored 1
  still computes where the engine accepts it.
- Catalog schema 2: outputs carry `levels` (a list, replacing the `bands` pair)
  and a `pane` hint; real-valued parameters carry `step` and `decimals`;
  `source` parameters are marked `column`; blocks carry an explicit `order` and
  the catalog lists them in it.
- Golden values gain a candle set with 250 candles of zero volume, and more
  parameter sets per block: source variants, a `volume` source, a fractional
  period and values outside the bounds, all captured from the legacy code.
- The look-ahead check no longer skips parameters an engine refuses: every
  boundary it checks runs on every supported engine. A block that only shows
  look-ahead in its NaN mask is caught (tested with a fixture).

### Differences between engines

On Freqtrade 2026.11 every block computes the same values as on 2025.10, to
float noise (at most 6e-6), with one exception:

- **STOCH_RSI when RSI has no range.** When price is flat long enough that RSI
  does not move over the last k candles, %K is 0 on 2026.11. On 2025.10, RSI
  differed in its last bit on such stretches, and %K came out 0 or 100 from
  that noise (%D followed). The 2026.11 value is the published one. A strategy
  that compares STOCH_RSI against a level on flat markets can enter or exit on
  different candles after the engine bump. `tools/golden_drift.py` lists the
  candles.

## 0.1.0

- `compute(dataframe, block_id, params)`, the catalog export and the
  look-ahead check, with RSI as the first block.
