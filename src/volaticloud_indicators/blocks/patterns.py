"""Candle Patterns: TA-Lib's candlestick recognition, one signal each.

TA-Lib reads +100 (or +80 for a weaker form) on the candle that completes a
bullish pattern and -100 (-80) on a bearish one, from that candle and the ones
before it only. A Pattern's signal is its sign: +1 bullish, -1 bearish, 0 none;
a pattern with no direction reads +1 where it is detected. Doji has none, and
neither do the candle types whose TA-Lib sign is only the candle's colour
(Spinning Top, Marubozu, Closing Marubozu, Long and Short Line, High Wave): a
white spinning top is no more bullish than a black one is bearish.
"""

import numpy as np
import pandas as pd
import talib

from ..registry import SIGNAL, Entry, Lookback, Output, block
from ._order import ORDER


def _pattern(block_id: str, function: str, directions: tuple, lookback: int, source: str):
    """Register the Pattern block_id, computed by TA-Lib's function.

    lookback is the candles TA-Lib reads before the function's first
    detection (its averages of body and shadow sizes), TA-Lib's own
    lookback, which tests/test_patterns.py holds it to."""
    entry = Entry(
        id=block_id,
        order=ORDER[block_id],
        kind="pattern",
        category="patterns",
        params=(),
        outputs=(Output(SIGNAL, "", range=(-1, 1)),),
        directions=directions,
        lookback=Lookback(candles=lookback),
        source=source,
    )
    detect = getattr(talib, function)

    def compute(df: pd.DataFrame, p: dict) -> pd.DataFrame:
        ohlc = [df[c].to_numpy(dtype=float) for c in ("open", "high", "low", "close")]
        sign = np.sign(detect(*ohlc)).astype(float)
        return pd.DataFrame({SIGNAL: sign if directions else np.abs(sign)}, index=df.index)

    block(entry)(compute)


_pattern("CDL_ENGULFING", "CDLENGULFING", ("bullish", "bearish"), 2, "TA-Lib CDLENGULFING (Nison)")
_pattern("CDL_HAMMER", "CDLHAMMER", ("bullish",), 11, "TA-Lib CDLHAMMER (Nison)")
_pattern("CDL_SHOOTING_STAR", "CDLSHOOTINGSTAR", ("bearish",), 11, "TA-Lib CDLSHOOTINGSTAR (Nison)")
_pattern("CDL_MORNING_STAR", "CDLMORNINGSTAR", ("bullish",), 12, "TA-Lib CDLMORNINGSTAR, penetration 0.3 (Nison)")
_pattern("CDL_EVENING_STAR", "CDLEVENINGSTAR", ("bearish",), 12, "TA-Lib CDLEVENINGSTAR, penetration 0.3 (Nison)")
_pattern("CDL_DOJI", "CDLDOJI", (), 10, "TA-Lib CDLDOJI (Nison)")


# Wave 1d (VolatiCloud #5114): the rest of TA-Lib's candle patterns, at TA-Lib's defaults.
_pattern("CDL_TWO_CROWS", "CDL2CROWS", ("bearish",), 12, "TA-Lib CDL2CROWS")
_pattern("CDL_THREE_BLACK_CROWS", "CDL3BLACKCROWS", ("bearish",), 13, "TA-Lib CDL3BLACKCROWS")
_pattern("CDL_THREE_INSIDE", "CDL3INSIDE", ("bullish", "bearish"), 12, "TA-Lib CDL3INSIDE")
_pattern(
    "CDL_THREE_LINE_STRIKE",
    "CDL3LINESTRIKE",
    ("bullish", "bearish"),
    8,
    "TA-Lib CDL3LINESTRIKE, in TA-Lib's direction: +1 is three white candles then a black strike, "
    "-1 is three black candles then a white strike (Bulkowski names these the other way round)",
)
_pattern("CDL_THREE_OUTSIDE", "CDL3OUTSIDE", ("bullish", "bearish"), 3, "TA-Lib CDL3OUTSIDE")
_pattern("CDL_THREE_STARS_IN_SOUTH", "CDL3STARSINSOUTH", ("bullish",), 12, "TA-Lib CDL3STARSINSOUTH")
_pattern("CDL_THREE_WHITE_SOLDIERS", "CDL3WHITESOLDIERS", ("bullish",), 12, "TA-Lib CDL3WHITESOLDIERS")
_pattern(
    "CDL_ABANDONED_BABY", "CDLABANDONEDBABY", ("bullish", "bearish"), 12, "TA-Lib CDLABANDONEDBABY, penetration 0.3"
)
_pattern("CDL_ADVANCE_BLOCK", "CDLADVANCEBLOCK", ("bearish",), 12, "TA-Lib CDLADVANCEBLOCK")
_pattern("CDL_BELT_HOLD", "CDLBELTHOLD", ("bullish", "bearish"), 10, "TA-Lib CDLBELTHOLD")
_pattern("CDL_BREAKAWAY", "CDLBREAKAWAY", ("bullish", "bearish"), 14, "TA-Lib CDLBREAKAWAY")
_pattern("CDL_CLOSING_MARUBOZU", "CDLCLOSINGMARUBOZU", (), 10, "TA-Lib CDLCLOSINGMARUBOZU")
_pattern("CDL_CONCEALING_BABY_SWALLOW", "CDLCONCEALBABYSWALL", ("bullish",), 13, "TA-Lib CDLCONCEALBABYSWALL")
_pattern("CDL_COUNTERATTACK", "CDLCOUNTERATTACK", ("bullish", "bearish"), 11, "TA-Lib CDLCOUNTERATTACK")
_pattern("CDL_DARK_CLOUD_COVER", "CDLDARKCLOUDCOVER", ("bearish",), 11, "TA-Lib CDLDARKCLOUDCOVER, penetration 0.5")
_pattern("CDL_DOJI_STAR", "CDLDOJISTAR", ("bullish", "bearish"), 11, "TA-Lib CDLDOJISTAR")
_pattern("CDL_DRAGONFLY_DOJI", "CDLDRAGONFLYDOJI", (), 10, "TA-Lib CDLDRAGONFLYDOJI")
_pattern("CDL_EVENING_DOJI_STAR", "CDLEVENINGDOJISTAR", ("bearish",), 12, "TA-Lib CDLEVENINGDOJISTAR, penetration 0.3")
_pattern("CDL_GAP_SIDE_BY_SIDE_WHITE", "CDLGAPSIDESIDEWHITE", ("bullish", "bearish"), 7, "TA-Lib CDLGAPSIDESIDEWHITE")
_pattern("CDL_GRAVESTONE_DOJI", "CDLGRAVESTONEDOJI", (), 10, "TA-Lib CDLGRAVESTONEDOJI")
_pattern("CDL_HANGING_MAN", "CDLHANGINGMAN", ("bearish",), 11, "TA-Lib CDLHANGINGMAN")
_pattern("CDL_HARAMI", "CDLHARAMI", ("bullish", "bearish"), 11, "TA-Lib CDLHARAMI")
_pattern("CDL_HARAMI_CROSS", "CDLHARAMICROSS", ("bullish", "bearish"), 11, "TA-Lib CDLHARAMICROSS")
_pattern("CDL_HIGH_WAVE", "CDLHIGHWAVE", (), 10, "TA-Lib CDLHIGHWAVE")
_pattern("CDL_HIKKAKE", "CDLHIKKAKE", ("bullish", "bearish"), 5, "TA-Lib CDLHIKKAKE")
_pattern("CDL_HIKKAKE_MODIFIED", "CDLHIKKAKEMOD", ("bullish", "bearish"), 10, "TA-Lib CDLHIKKAKEMOD")
_pattern("CDL_HOMING_PIGEON", "CDLHOMINGPIGEON", ("bullish",), 11, "TA-Lib CDLHOMINGPIGEON")
_pattern("CDL_IDENTICAL_THREE_CROWS", "CDLIDENTICAL3CROWS", ("bearish",), 12, "TA-Lib CDLIDENTICAL3CROWS")
_pattern("CDL_IN_NECK", "CDLINNECK", ("bearish",), 11, "TA-Lib CDLINNECK")
_pattern("CDL_INVERTED_HAMMER", "CDLINVERTEDHAMMER", ("bullish",), 11, "TA-Lib CDLINVERTEDHAMMER")
_pattern("CDL_KICKING", "CDLKICKING", ("bullish", "bearish"), 11, "TA-Lib CDLKICKING")
_pattern("CDL_KICKING_BY_LENGTH", "CDLKICKINGBYLENGTH", ("bullish", "bearish"), 11, "TA-Lib CDLKICKINGBYLENGTH")
_pattern("CDL_LADDER_BOTTOM", "CDLLADDERBOTTOM", ("bullish",), 14, "TA-Lib CDLLADDERBOTTOM")
_pattern("CDL_LONG_LEGGED_DOJI", "CDLLONGLEGGEDDOJI", (), 10, "TA-Lib CDLLONGLEGGEDDOJI")
_pattern("CDL_LONG_LINE", "CDLLONGLINE", (), 10, "TA-Lib CDLLONGLINE")
_pattern("CDL_MARUBOZU", "CDLMARUBOZU", (), 10, "TA-Lib CDLMARUBOZU")
_pattern("CDL_MATCHING_LOW", "CDLMATCHINGLOW", ("bullish",), 6, "TA-Lib CDLMATCHINGLOW")
_pattern("CDL_MAT_HOLD", "CDLMATHOLD", ("bullish",), 14, "TA-Lib CDLMATHOLD, penetration 0.5")
_pattern("CDL_MORNING_DOJI_STAR", "CDLMORNINGDOJISTAR", ("bullish",), 12, "TA-Lib CDLMORNINGDOJISTAR, penetration 0.3")
_pattern("CDL_ON_NECK", "CDLONNECK", ("bearish",), 11, "TA-Lib CDLONNECK")
_pattern("CDL_PIERCING", "CDLPIERCING", ("bullish",), 11, "TA-Lib CDLPIERCING")
_pattern("CDL_RICKSHAW_MAN", "CDLRICKSHAWMAN", (), 10, "TA-Lib CDLRICKSHAWMAN")
_pattern(
    "CDL_RISING_FALLING_THREE_METHODS", "CDLRISEFALL3METHODS", ("bullish", "bearish"), 14, "TA-Lib CDLRISEFALL3METHODS"
)
_pattern("CDL_SEPARATING_LINES", "CDLSEPARATINGLINES", ("bullish", "bearish"), 11, "TA-Lib CDLSEPARATINGLINES")
_pattern("CDL_SHORT_LINE", "CDLSHORTLINE", (), 10, "TA-Lib CDLSHORTLINE")
_pattern("CDL_SPINNING_TOP", "CDLSPINNINGTOP", (), 10, "TA-Lib CDLSPINNINGTOP")
_pattern("CDL_STALLED_PATTERN", "CDLSTALLEDPATTERN", ("bearish",), 12, "TA-Lib CDLSTALLEDPATTERN")
_pattern("CDL_STICK_SANDWICH", "CDLSTICKSANDWICH", ("bullish",), 7, "TA-Lib CDLSTICKSANDWICH")
_pattern("CDL_TAKURI", "CDLTAKURI", ("bullish",), 10, "TA-Lib CDLTAKURI")
_pattern("CDL_TASUKI_GAP", "CDLTASUKIGAP", ("bullish", "bearish"), 7, "TA-Lib CDLTASUKIGAP")
_pattern("CDL_THRUSTING", "CDLTHRUSTING", ("bearish",), 11, "TA-Lib CDLTHRUSTING")
_pattern("CDL_TRISTAR", "CDLTRISTAR", ("bullish", "bearish"), 12, "TA-Lib CDLTRISTAR")
_pattern("CDL_UNIQUE_THREE_RIVER", "CDLUNIQUE3RIVER", ("bullish",), 12, "TA-Lib CDLUNIQUE3RIVER")
_pattern("CDL_UPSIDE_GAP_TWO_CROWS", "CDLUPSIDEGAP2CROWS", ("bearish",), 12, "TA-Lib CDLUPSIDEGAP2CROWS")
_pattern("CDL_GAP_THREE_METHODS", "CDLXSIDEGAP3METHODS", ("bullish", "bearish"), 2, "TA-Lib CDLXSIDEGAP3METHODS")
