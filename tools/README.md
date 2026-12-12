# tools

`legacy_snippets.json` is the `populate_indicators` code VolatiCloud's strategy
generator emitted for each of its 27 original building blocks, for an indicator
with id `x`. It was dumped from volaticloud/volaticloud at commit `97a370ddc`, the
last commit before generated strategies called this package. For each block it
holds the default parameters and one non-default set, and, appended from the same
commit, a third set per block plus the inputs saved strategies can hold that the
editor no longer offers: other `source` columns (`volume` included), a period
outside the bounds and a fractional period. The legacy generator truncated a
fractional period, which the snippet records.

`capture_legacy_goldens.py` only appends: a case already in a golden file is
never recomputed, so a new candle set or parameter set cannot change a published
value. `make_zero_volume_candles.py` wrote `tests/data/zero_volume.csv`, and
`make_month_cross_candles.py` wrote `tests/data/month_cross.csv`, and
`make_forms_candles.py` wrote `tests/data/forms.csv`, where every candle
Pattern completes, and `make_missing_close.py` wrote
`tests/data/missing_close.csv`, candles whose close is missing (high and low
present). A block in `MISSING_CLOSE_PINNED` (`tests/candles.py`) is also
captured on it once its handling of a missing close has been checked against a
documented reference: SUPERTREND_TRAILING from 1.3.0, against Pine's
`ta.tr(true)`. No set pins a candle with no high or low (#30).

A block admitted after the package began has no legacy code to be compared
with. Its maths is proven by its own tests against its published definition;
`capture_block_goldens.py` then freezes what compute() returns, for the
parameter sets in `block_golden_params.json`, on every set in
`ADMISSION_CANDLE_SETS` (the original sets plus `month_cross`), and a Pattern
or Market event also on `forms` (`admission_candle_sets(kind)`), so its golden
pins a signal that fires. From then on
those values are its contract. Both tools follow the same rules, which live in
`golden_capture.py`.

It is the reference for those blocks' golden values. `capture_legacy_goldens.py`
runs each snippet inside the Freqtrade engine image and writes what it computed to
`tests/golden/`. compute() then has to reproduce those values. The snippets are
frozen: never regenerate them from a newer generator, because that generator
calls this package and would only test the package against itself.

Golden values are captured on CI's architecture, x86_64, and checked there at
1e-9. Values captured on an arm64 laptop differ in the last bits (Bollinger
Bands on Freqtrade 2025.10 by up to 3.8e-7), so never commit goldens captured
locally: run the CI workflow by hand (`gh workflow run ci.yml --ref <branch>`),
whose `capture-goldens` job runs `capture_legacy_goldens.py --recapture` and
`capture_block_goldens.py --recapture` in both pinned images, and commit the `goldens-<engine>` artifacts into
`tests/golden/<engine>/`. `--recapture` recomputes the cases a file holds and
refuses a value that moves more than machine noise (1e-7 relative plus 1e-6
absolute), so it can only move goldens between machines, never change what a
block computes. It also adds an output a minor release adds to a block
(1.4.0's session completeness outputs, #26) to the cases a file holds, and
refuses a case whose block no longer returns an output the case holds. Each file records `captured_on`. Off x86_64 the golden test
uses a looser local-only tolerance (`OFF_ARCH_*` in tests/test_golden.py).
