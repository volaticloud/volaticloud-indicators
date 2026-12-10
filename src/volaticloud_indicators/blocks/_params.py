"""Parameter constructors shared by the block modules."""

from ..registry import Param

SOURCES = ("open", "high", "low", "close")


def period(name: str, default: int, lo: int, hi: int) -> Param:
    """An optimisable whole-number parameter.

    lo is the smallest value the calculation accepts on every engine the block
    supports (measured in the Freqtrade images). The builder's reference
    allowed 1 for TA-Lib periods that TA-Lib refuses below 2: MACD fast and
    slow, ADX, CCI, WILLR, MFI and BB on every engine, and on 2025.10 also the
    moving averages, KC's period and MACD's signal. Those bounds are 2 here.
    compute() still runs a stored 1 as the generated code did, where the
    engine accepts it.

    The default hyperopt range is half to double the default, kept inside the
    bounds; the safe maximum is the bounds themselves.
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
    return Param("source", "select", default, options=SOURCES, column=True)
