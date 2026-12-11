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


def convergence_samples(entry):
    """corners(entry), then each other option of every select parameter that
    is neither a column nor the declarations' chooser (DIVERGENCE's
    oscillator, PMAX's average), with every numeric parameter at its default
    and at its maximum: a declaration must hold for each calculation, and the
    slowest settings are where it is tightest."""
    yield from corners(entry)
    chooser = next((lb.param for lb in (entry.lookback, entry.convergence) if lb and lb.param), None)
    numeric = [q for q in entry.params if q.type in ("int", "float") and q.min is not None and q.max is not None]
    slowest = {q.name: (int(q.max) if q.type == "int" else float(q.max)) for q in numeric}
    defaults = {q.name: (int(q.default) if q.type == "int" else float(q.default)) for q in numeric}
    for q in entry.params:
        if q.type == "select" and not q.column and q.name != chooser:
            for option in q.options:
                if option != q.default:
                    yield {**defaults, q.name: option}
                    yield {**slowest, q.name: option}
