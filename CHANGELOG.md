# Changelog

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
