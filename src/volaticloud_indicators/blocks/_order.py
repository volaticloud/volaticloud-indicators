"""Every block's place in the builder's palette (Entry.order).

The original 27 keep the order the builder always listed them in, ten apart so
a new block can go between two without renumbering.
"""

ORDER = {
    "SMA": 10,
    "EMA": 20,
    "WMA": 30,
    "DEMA": 40,
    "TEMA": 50,
    "KAMA": 60,
    "MACD": 70,
    "ADX": 80,
    "ICHIMOKU": 90,
    "SAR": 100,
    "SUPERTREND": 110,
    "PIVOT": 120,
    "RSI": 130,
    "STOCH": 140,
    "STOCH_RSI": 150,
    "CCI": 160,
    "WILLR": 170,
    "MOM": 180,
    "ROC": 190,
    "ATR": 200,
    "BB": 210,
    "KC": 220,
    "OBV": 230,
    "MFI": 240,
    "VWAP": 250,
    "CMF": 260,
    "AD": 270,
}
