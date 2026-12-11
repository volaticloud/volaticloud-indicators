"""The exported catalog: catalog.json, the contract VolatiCloud embeds."""

from __future__ import annotations

import json

from . import registry
from ._version import __version__

# Bumped when the shape of catalog.json changes, not when a block is added.
SCHEMA_VERSION = 2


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
    }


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
        "confirmation_delay": e.confirmation_delay,
        "directions": list(e.directions),
        "warmup": {"sessions": e.warmup.sessions, "param": e.warmup.param} if e.warmup else None,
        "lookback": (
            {"stages": [list(st) for st in e.lookback.stages], "candles": e.lookback.candles} if e.lookback else None
        ),
        "i18n": e.i18n(),
        "source": e.source,
    }


def catalog() -> dict:
    return {
        "schema_version": SCHEMA_VERSION,
        "package_version": __version__,
        "blocks": [_entry(b.entry) for b in registry.all_blocks()],
    }


def export_catalog() -> str:
    return json.dumps(catalog(), indent=2, ensure_ascii=False) + "\n"
