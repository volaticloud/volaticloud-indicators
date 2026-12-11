"""Parameter constructors shared by the block modules."""

from ..registry import Param

SOURCES = ("open", "high", "low", "close")


def period(name: str, default: int, lo: int, hi: int) -> Param:
    """An optimisable whole-number parameter.

    lo is the smallest value the calculation accepts on the platform engine,
    Freqtrade 2026.11 (measured in its image; tests/test_engine_behaviour.py).
    The builder's reference allowed 1 for TA-Lib periods that TA-Lib refuses
    below 2 on every engine: MACD fast and slow, ADX, CCI, WILLR, MFI and BB.
    Those bounds are 2 here: a 1 never computed. The moving averages, KC's
    period and MACD's signal keep 1, which 2026.11 computes (2025.10 refuses
    it for all but MACD's signal). compute() runs a stored value as the
    generated code did, where the engine accepts it.

    The default hyperopt range is half to double the default, kept inside the
    bounds; the safe maximum is the bounds themselves. It is declared a period,
    a lookback length in candles.
    """
    start = max(lo, default // 2)
    stop = min(hi, default * 2)
    return Param(
        name,
        "int",
        default,
        lo,
        hi,
        optimisable=True,
        hyperopt_default=(start, stop),
        hyperopt_safe_max=(lo, hi),
        period=True,
    )


def factor(name: str, default: float, lo: float, hi: float, decimals: int) -> Param:
    """An optimisable real-valued parameter, ranged like period().

    decimals is the precision the editor offers; its step is 10 ** -decimals.
    """
    start = max(lo, round(default / 2, 6))
    stop = min(hi, round(default * 2, 6))
    return Param(
        name,
        "float",
        default,
        lo,
        hi,
        optimisable=True,
        hyperopt_default=(start, stop),
        hyperopt_safe_max=(lo, hi),
        decimals=decimals,
    )


def source(default: str = "close") -> Param:
    """The candle column a block reads, optimisable among the four prices."""
    return Param("source", "select", default, options=SOURCES, column=True, optimisable=True)
