"""The exported catalog: catalog.json, the contract VolatiCloud embeds."""

from __future__ import annotations

import json

from . import registry
from ._version import __version__

# Bumped when the shape of catalog.json changes, not when a block is added.
# 3: a lookback may choose by a select parameter (param, options); a reader of
# 2 would read such a block's need as 0 candles.
# 4: confirmation_delay is {candles, param}, not a number (#9); a lookback
# carries scales, and an entry its convergence and whether it is cumulative (#11).
# Not bumped for an added key a reader may ignore: convergence.kind (1.0.0)
# leaves a reader of 4 reading every convergence as it did before; categories
# and a block's ordered (1.1.0) are declarations a reader of 4 may skip.
SCHEMA_VERSION = 4


def _param(p: registry.Param) -> dict:
    d = {"name": p.name, "type": p.type, "default": p.default}
    if p.type == "select":
        d["options"] = list(p.options)
        if p.column:
            d["column"] = True
    else:
        d["min"], d["max"] = p.min, p.max
    if p.type == "float":
        d["step"], d["decimals"] = p.step, p.decimals
    if p.period:
        d["period"] = True
    d["optimisable"] = p.optimisable
    if p.optimisable and p.type == "select":
        # Categorical: the choices hyperopt explores, every one of them by
        # default. A user narrows them; there is nothing to widen to.
        d["hyperopt"] = {"choices": list(p.options)}
    elif p.optimisable:
        d["hyperopt"] = {"default": list(p.hyperopt_default), "safe_max": list(p.hyperopt_safe_max)}
    return d


def _output(o: registry.Output) -> dict:
    return {
        "key": o.key,
        "field": o.field,
        "range": list(o.range) if o.range else None,
        "levels": list(o.levels),
        "pane": o.pane,
        "role": o.role,
    }


def _lookback(lb: registry.Lookback) -> dict:
    d = {
        "stages": [list(st) for st in lb.stages],
        "scales": [[lb.scale_of(i, j) for j in range(len(st))] for i, st in enumerate(lb.stages)],
        "candles": lb.candles,
    }
    if lb.param is not None:
        d["param"] = lb.param
        d["options"] = {name: _lookback(option) for name, option in lb.options}
    return d


def _entry(e: registry.Entry) -> dict:
    return {
        "id": e.id,
        "order": e.order,
        "kind": e.kind,
        "category": e.category,
        "params": [_param(p) for p in e.params],
        "outputs": [_output(o) for o in e.outputs],
        "min_engine": e.min_engine,
        "legacy": e.legacy,
        "replaced_by": e.replaced_by,
        "confirmation_delay": (
            {"candles": e.confirmation_delay.candles, "param": e.confirmation_delay.param}
            if e.confirmation_delay
            else None
        ),
        "directions": list(e.directions),
        "warmup": {"sessions": e.warmup.sessions, "param": e.warmup.param} if e.warmup else None,
        "lookback": _lookback(e.lookback) if e.lookback else None,
        "convergence": _lookback(e.convergence) | {"kind": e.convergence_kind} if e.convergence else None,
        "cumulative": e.cumulative,
        "ordered": [list(chain) for chain in e.ordered],
        "i18n": e.i18n(),
        "source": e.source,
    }


# The key each kind is counted under, in the order a page states them.
_COUNTED_AS = {"indicator": "indicators", "pattern": "patterns", "market_event": "market_events"}


def counts() -> dict[str, int]:
    """Distinct calculations per kind, legacy blocks left out.

    What a page states as "N indicators, M patterns, K market events": one
    count per kind, never a blended total (VolatiCloud #5081, decisions 31
    and 35). The Moving Average is one block and eight calculations.
    """
    totals = dict.fromkeys(_COUNTED_AS.values(), 0)
    for b in registry.all_blocks():
        if not b.entry.legacy:
            totals[_COUNTED_AS[b.entry.kind]] += b.entry.calculations()
    return totals


def catalog() -> dict:
    return {
        "schema_version": SCHEMA_VERSION,
        "package_version": __version__,
        "counts": counts(),
        "categories": [
            {
                "key": c.key,
                "order": c.order,
                "icon": c.icon,
                "label": c.label,
                "description": c.description,
                "i18n": c.i18n(),
                "palette": c.palette,
            }
            for c in sorted(registry.CATEGORY_SPECS, key=lambda c: c.order)
        ],
        "blocks": [_entry(b.entry) for b in registry.all_blocks()],
    }


def export_catalog() -> str:
    return json.dumps(catalog(), indent=2, ensure_ascii=False) + "\n"
