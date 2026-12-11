"""Deterministic parameter samples the contract tests share."""


def _numeric_corners(p):
    lo, hi = p.min, p.max
    if p.type == "int":
        return sorted({int(lo), int(p.default), int(hi)})
    return sorted({float(lo), float(p.default), float(hi)})


def corners(entry):
    """Deterministic samples (#16 review): every numeric parameter at its
    minimum, default and maximum, jointly (a declaration that holds for each
    alone may not hold for the slowest of all at once); under each option of
    a select parameter the declarations choose by (the Moving Average's type),
    since each is a calculation of its own."""
    numeric = [p for p in entry.params if p.type in ("int", "float") and p.min is not None and p.max is not None]
    samples = [{}]
    for p in numeric:
        samples = [{**params, p.name: v} for params in samples for v in _numeric_corners(p)]
    chooser = next((lb.param for lb in (entry.lookback, entry.convergence) if lb and lb.param), None)
    if chooser is None:
        yield from samples
        return
    for option in next(p for p in entry.params if p.name == chooser).options:
        for params in samples:
            yield {**params, chooser: option}


def with_options(entry):
    """corners(entry), then each option of every select parameter that is not
    a column, the others at their defaults: a select picks a calculation (an
    oscillator, a break type), each held to the contract."""
    yield from corners(entry)
    for p in entry.params:
        if p.type == "select" and not p.column:
            for option in p.options:
                if option != p.default:
                    yield {p.name: option}
