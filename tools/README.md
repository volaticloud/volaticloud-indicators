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
value. `make_zero_volume_candles.py` wrote `tests/data/zero_volume.csv`.

It is the reference for those blocks' golden values. `capture_legacy_goldens.py`
runs each snippet inside the Freqtrade engine image and writes what it computed to
`tests/golden/`. compute() then has to reproduce those values. The snippets are
frozen: never regenerate them from a newer generator, because that generator
calls this package and would only test the package against itself.
