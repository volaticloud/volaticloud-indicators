"""Every block's place in the builder's palette (Entry.order).

The original 27 keep the order the builder always listed them in, ten apart so
a new block can go between two without renumbering. A correction sits right
after the legacy block it replaces.
"""

ORDER = {
    "SMA": 10,
    "EMA": 20,
    "WMA": 30,
    "DEMA": 40,
    "TEMA": 50,
    "KAMA": 60,
    # Wave 1 (#5111): the Moving Average family after the averages it generalises.
    "MA": 62,
    "LINREG": 64,
    "MACD": 70,
    "ADX": 80,
    "AROON": 85,
    "ICHIMOKU": 90,
    "SAR": 100,
    "SUPERTREND": 110,
    "SUPERTREND_TRAILING": 115,
    "PIVOT": 120,
    "PIVOT_SESSION": 125,
    "SESSION_LEVELS": 127,
    "RSI": 130,
    "STOCH": 140,
    "STOCH_RSI": 150,
    "CCI": 160,
    "WILLR": 170,
    "MOM": 180,
    "ROC": 190,
    # Wave 1 (#5112).
    "ULTOSC": 192,
    "PPO": 194,
    "CMO": 196,
    "TRIX": 198,
    "ATR": 200,
    # Wave 1 (#5113).
    "NATR": 202,
    "STDDEV": 204,
    "ZSCORE": 206,
    "ATH_DRAWDOWN": 205,
    "BB": 210,
    "KC": 220,
    "OBV": 230,
    "MFI": 240,
    "VWAP": 250,
    "VWAP_SESSION": 255,
    "VWAP_BANDS": 257,
    "CMF": 260,
    "AD": 270,
    "ADOSC": 275,
    # Candle Patterns (#5104 in the monorepo).
    "CDL_ENGULFING": 300,
    "CDL_HAMMER": 310,
    "CDL_SHOOTING_STAR": 320,
    "CDL_MORNING_STAR": 330,
    "CDL_EVENING_STAR": 340,
    "CDL_DOJI": 350,
    # Market events (wave 2, #5115-#5118 in the monorepo).
    "DIVERGENCE": 400,
    "SWING": 410,
    "STRUCTURE": 420,
    "FVG": 430,
    "QFL": 440,
    "LAGUERRE_RSI": 450,
    "SSL": 460,
    "VFI": 470,
    "PMAX": 480,
}
