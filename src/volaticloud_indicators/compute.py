from __future__ import annotations

import math
from collections.abc import Collection

import pandas as pd

from . import registry
from .errors import BuildingBlockError, ParameterError


def compute(dataframe: pd.DataFrame, block_id: str, params: dict | None = None) -> pd.DataFrame:
    """Compute one building block on a candle dataframe.

    dataframe holds Freqtrade's candle columns (open, high, low, close,
    volume). params are the block's parameters by name; a missing parameter
    takes its catalog default. Returns a dataframe aligned with the input,
    one column per catalog output key. The input is never modified.

    compute() accepts every value the code VolatiCloud generated before this
    package accepted, because saved strategies hold such values: an int
    parameter truncates a fractional value, a value outside the catalog's
    bounds is computed as given, and a column parameter (source) reads any
    column of the dataframe, a key the block does not know is ignored, and a
    value of the wrong kind (text for a number, null, a boolean, a list)
    takes the parameter's default. The bounds are for the editor and for the
    API, which checks them when a strategy is saved. Only a number that is not
    finite (NaN, infinity), or a whole number too large for TA-Lib's C int,
    raises ParameterError.
    """
    block = registry.get(block_id)
    resolved = resolve_params(block.entry, params or {}, dataframe.columns)
    out = block.fn(dataframe, resolved)
    want = [o.key for o in block.entry.outputs]
    if list(out.columns) != want:
        raise BuildingBlockError(f"{block_id} returned {list(out.columns)}, its catalog declares {want}")
    return out


def resolve_params(entry: registry.Entry, params: dict, columns: Collection[str] = ()) -> dict:
    """The parameters a block's function is called with: defaults filled in,
    numbers coerced to the parameter's type. columns are the dataframe's, which
    a column parameter may name."""
    # Keys the block does not know are ignored, as the generated code ignored
    # them: it read only the names it knew.
    return {p.name: _coerce(entry.id, p, params.get(p.name, p.default), columns) for p in entry.params}


# TA-Lib takes its integer parameters as a C int.
_C_INT_MAX = 2**31 - 1


def _coerce(block_id: str, p: registry.Param, v, columns: Collection[str]):
    where = f"{block_id}.{p.name}"
    if p.type == "select":
        # getStringParam took the default for a value that is not text.
        if not isinstance(v, str):
            return p.default
        if v in p.options or (p.column and v in columns):
            return v
        allowed = "one of the candle columns" if p.column else f"one of {list(p.options)}"
        raise ParameterError(f"{where}: {v!r} is not {allowed}")
    if not isinstance(v, (int, float)) and hasattr(v, "item"):
        v = v.item()  # numpy scalars, as hyperopt hands them over
    # getIntParam and getFloatParam took the default for a value that is not a
    # number (text, null, a boolean, a list).
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return p.default
    if not math.isfinite(v):
        raise ParameterError(f"{where}: expected a finite number, got {v!r}")
    if p.type == "int":
        if abs(v) > _C_INT_MAX:
            raise ParameterError(f"{where}: {v!r} is too large for an integer parameter")
        return int(v)
    return float(v)
