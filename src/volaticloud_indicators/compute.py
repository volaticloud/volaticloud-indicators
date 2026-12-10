from __future__ import annotations

import pandas as pd

from . import registry
from .errors import BuildingBlockError, ParameterError


def compute(dataframe: pd.DataFrame, block_id: str, params: dict | None = None) -> pd.DataFrame:
    """Compute one building block on a candle dataframe.

    dataframe holds Freqtrade's candle columns (open, high, low, close,
    volume). params are the block's parameters by name; a missing parameter
    takes its catalog default. Returns a dataframe aligned with the input,
    one column per catalog output key. The input is never modified.
    """
    block = registry.get(block_id)
    resolved = resolve_params(block.entry, params or {})
    out = block.fn(dataframe, resolved)
    want = [o.key for o in block.entry.outputs]
    if list(out.columns) != want:
        raise BuildingBlockError(f"{block_id} returned {list(out.columns)}, its catalog declares {want}")
    return out


def resolve_params(entry: registry.Entry, params: dict) -> dict:
    known = {p.name: p for p in entry.params}
    unknown = sorted(set(params) - set(known))
    if unknown:
        raise ParameterError(f"{entry.id}: unknown parameter(s) {unknown}; expected {sorted(known)}")
    out = {}
    for p in entry.params:
        v = params.get(p.name, p.default)
        out[p.name] = _coerce(entry.id, p, v)
    return out


def _coerce(block_id: str, p: registry.Param, v):
    where = f"{block_id}.{p.name}"
    if p.type == "select":
        if v not in p.options:
            raise ParameterError(f"{where}: {v!r} is not one of {list(p.options)}")
        return v
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        # numpy scalars (hyperopt) are numbers too
        try:
            v = v.item()
        except AttributeError:
            raise ParameterError(f"{where}: expected a number, got {v!r}") from None
    if p.type == "int":
        if float(v) != int(v):
            raise ParameterError(f"{where}: expected a whole number, got {v!r}")
        v = int(v)
    else:
        v = float(v)
    if (p.min is not None and v < p.min) or (p.max is not None and v > p.max):
        raise ParameterError(f"{where}: {v} is outside [{p.min}, {p.max}]")
    return v
