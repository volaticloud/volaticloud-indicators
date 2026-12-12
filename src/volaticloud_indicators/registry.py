"""Building blocks and their catalog entries.

A building block is one calculation plus its catalog entry: the typed
contract (parameters, outputs, scales) that VolatiCloud's builder, backend and
generated strategies all read. The entry is declared next to the maths, with
the block's function, so the two cannot drift.
"""

from __future__ import annotations

import math
import re
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from itertools import pairwise
from typing import Literal

import pandas as pd

Kind = Literal["indicator", "pattern", "market_event"]
ConvergenceKind = Literal["bound", "percentile"]
ParamType = Literal["int", "float", "select"]
Pane = Literal["price", "own"]
# What a reader does with an output (catalog schema 4). A signal is detected
# (+1 bullish, -1 bearish, 0 otherwise); a level holds the price of the latest
# event that set it; a line is a series compared as a number. A reader selects
# outputs by role, never by key.
Role = Literal["signal", "level", "line"]
ROLES = ("signal", "level", "line")
Direction = Literal["bullish", "bearish"]
DIRECTIONS = ("bullish", "bearish")


@dataclass(frozen=True)
class Category:
    """A section a host's picker lists blocks under (catalog key categories,
    1.1.0, VolatiCloud #5187). The catalog publishes them so that a new one
    reaches the picker with no change to the host's code.

    order is its place in the palette, lowest first. icon names a glyph the
    host draws; a host draws its generic one for a key it does not know.
    label and description are the English texts, which a host shows where its
    locale has no text at the i18n keys. palette (1.2.0, VolatiCloud #5224)
    is the slot of the host's categorical palette the category is drawn in,
    "categorical-1" to "categorical-12": a semantic slot, not a colour, so the
    host resolves it per theme and mode, and a new or moved category takes no
    other category's slot.
    """

    key: str
    order: int
    icon: str
    label: str
    description: str
    palette: str

    def i18n(self) -> dict:
        # The keys VolatiCloud's console already holds its 13 locales' texts at.
        base = f"indicators.categories.{self.key}"
        return {"label": f"{base}.label", "description": f"{base}.description"}


# The sections, in palette order. A Pattern is in patterns and a Market event
# in market_events, so each kind has its own section.
CATEGORY_SPECS = (
    Category("trend", 10, "trend", "Trend", "Identify market direction", "categorical-1"),
    Category("momentum", 20, "momentum", "Momentum", "Measure speed of price changes", "categorical-2"),
    Category("volatility", 30, "volatility", "Volatility", "Measure price variability", "categorical-3"),
    Category("volume", 40, "volume", "Volume", "Analyze trading volume", "categorical-4"),
    Category(
        "patterns",
        50,
        "patterns",
        "Patterns",
        "Candle patterns, detected on a candle or within the last few",
        "categorical-5",
    ),
    Category(
        "market_events",
        60,
        "market_events",
        "Market events",
        "Structure in price, confirmed once its candles have closed: swings, breaks, gaps and divergences",
        "categorical-6",
    ),
)


# The slots of a host's categorical palette a category may take: VolatiCloud's
# design system defines categorical-1 to categorical-12 in each mode. A host
# palette that grows lets a later minor widen this; narrowing it is a break.
PALETTE_SLOTS = 12


def check_categories(specs: tuple[Category, ...]) -> None:
    """Each category once, each in a palette place and a palette slot of its
    own: two at one order would leave a host's palette to the order it
    happened to read them in, and two in one slot cannot be told apart."""
    keys, orders, slots = set(), set(), set()
    for c in specs:
        if c.key in keys:
            raise ValueError(f"category {c.key} is declared twice")
        if c.order in orders:
            raise ValueError(f"category {c.key}: another category already has order {c.order}")
        m = re.fullmatch(r"categorical-([1-9][0-9]*)", c.palette)
        if not m or int(m.group(1)) > PALETTE_SLOTS:
            raise ValueError(
                f"category {c.key}: palette {c.palette!r} is not categorical-1 to categorical-{PALETTE_SLOTS}"
            )
        if c.palette in slots:
            raise ValueError(f"category {c.key}: another category already has palette slot {c.palette}")
        keys.add(c.key)
        orders.add(c.order)
        slots.add(c.palette)


check_categories(CATEGORY_SPECS)
CATEGORIES = tuple(c.key for c in CATEGORY_SPECS)
KIND_CATEGORY = {"pattern": "patterns", "market_event": "market_events"}
# The value a signal reads where a form of that direction fires.
DIRECTION_SIGN = {"bullish": 1.0, "bearish": -1.0}
# The output of a Pattern or Market event that says where it fired: +1 a
# bullish form, -1 a bearish one, 0 none, never NaN. A block with no
# directions (Doji) reads +1 for "detected", which is not "bullish": consumers
# offer a direction filter only from an entry's directions.
SIGNAL = "signal"

# Indicators published with an output keyed signal before the key was
# reserved for detection (MACD's signal line, and PPO's, released in 0.9.0
# alongside). Their output is a contract, so
# they keep it; a consumer tells them apart by kind, never by the key. No other
# indicator may use the key.
SIGNAL_KEY_GRANDFATHERED = frozenset({"MACD", "PPO"})

# The oldest Freqtrade engine every block in this package runs on unless its
# entry says otherwise.
DEFAULT_MIN_ENGINE = "2025.10"


@dataclass(frozen=True)
class Param:
    """One typed parameter of a block."""

    name: str
    type: ParamType
    default: int | float | str
    min: float | None = None
    max: float | None = None
    options: tuple[str, ...] = ()
    # A column parameter names a dataframe column. Its options are the ones
    # the editor offers; compute() reads any column the candles have, as the
    # generated code before this package did.
    column: bool = False
    # optimisable parameters carry the hyperopt ranges a user starts from
    # (default) and may never widen past (safe_max). An optimisable select
    # parameter is categorical: hyperopt picks among its options, and a user
    # may narrow them but never add one.
    optimisable: bool = False
    hyperopt_default: tuple[float, float] | None = None
    hyperopt_safe_max: tuple[float, float] | None = None
    # float parameters only: the editor's increment, 10 ** -decimals.
    decimals: int | None = None
    # A period is a lookback length in candles. VolatiCloud sizes a
    # strategy's startup candles from the periods its blocks declare.
    period: bool = False

    @property
    def step(self) -> float | None:
        return None if self.decimals is None else 10**-self.decimals


@dataclass(frozen=True)
class Output:
    """One named output column of a block.

    key is the column compute() returns. field is the suffix VolatiCloud's
    generated strategy appends to the indicator's id for this column ("" for
    the output the id names bare); it is a published contract of the builder.
    range is the value range by construction. levels are the conventional
    values it is read against (RSI's 30 and 70, ADX's 25, MACD's zero line).
    pane says where a chart draws it: "price" over the candles, because it is
    on the price scale, or "own", a pane of its own.

    role is what a reader does with it (Role). Left unset, the block's kind
    gives it: a detectable block's signal output is its signal, a Market
    event's other outputs are levels, and every other output is a line. A
    Market event declares role="line" for an output that is a series rather
    than a held level.
    """

    key: str
    field: str
    range: tuple[float, float] | None = None
    levels: tuple[float, ...] = ()
    pane: Pane = "own"
    role: Role | None = None


@dataclass(frozen=True)
class SessionWarmup:
    """History a session-anchored block needs before its first value: whole
    sessions of the length its anchor parameter (param: day, week or month)
    chooses. A host converts it to candles of its timeframe, counting a month
    as 31 days, and loads that much before trading."""

    sessions: int
    param: str = "anchor"


@dataclass(frozen=True)
class ConfirmationDelay:
    """Candles between a Market event and the candle that confirms it.

    A swing high is known only once `right` lower highs follow it, so its delay
    is a parameter: param names the block's int parameter whose value is the
    delay, plus a fixed number of candles (a gap read on its third candle is
    confirmed one candle after its middle one). The event's signal is stamped
    on the confirmation candle, delay candles after the event, never on the
    event candle itself: that would read the future."""

    candles: int = 0
    param: str | None = None

    def delay(self, params: dict) -> int:
        """The delay with params (the block's parameter values)."""
        return self.candles + (int(params[self.param]) if self.param is not None else 0)


# A block whose state persists until an event (a trailing stop flipping, a
# base cracking) has no convergence a formula bounds: its declaration is a
# percentile, not a bound. It is the 98th percentile of PERCENTILE_METHOD,
# rounded up, and never above PERCENTILE_MAX_CANDLES: past that a host cannot
# load the history from most exchanges, and loading less never stops a
# strategy starting (a host refuses only below the lookback). A calm market
# with an extreme multiplier can carry the state longer.
PERCENTILE_MAX_CANDLES = 5000
PERCENTILE_METHOD = (
    "200 random walks of 12,000 candles, volatility 0.05% to 3% per candle, wicks of one and five times "
    "it, starts every 149 candles, at the corners of every parameter"
)


@dataclass(frozen=True)
class Lookback:
    """Candles a block needs before its first value, so a host loads that much
    history before a strategy reads it (its startup candles).

    The need is the sum of the stages plus a fixed number of candles. A stage
    is a step of the calculation whose window is the largest of the period
    parameters it names: windows computed side by side share a stage (MACD's
    fast and slow averages), windows chained one after another are stages of
    their own (MACD's signal line smooths their difference). A stage counts a
    window of n as n candles, one more than the n - 1 TA-Lib's rolling windows
    take, so a host is never short. Ichimoku's spans are its widest window
    shifted forward by the base period: stages (conv, base, span) then (base).

    candles is a need no parameter sets: a candle Pattern's TA-Lib lookback,
    a fixed window (the legacy VWAP's 200 candles, the 199 before its
    first value), SAR's first candle.
    tests/test_catalog.py measures every declaration against what the block
    computes."""

    stages: tuple[tuple[str, ...], ...] = ()
    candles: int = 0
    # A block whose calculation a select parameter chooses (the Moving
    # Average's type) needs the history of the calculation chosen: param names
    # that parameter, and options holds one Lookback per option, in its
    # order. Such a lookback has no stages or candles of its own.
    param: str | None = None
    options: tuple[tuple[str, Lookback], ...] = ()
    # A multiplier per name of each stage, in the stages' shape; 1 when left
    # out. A convergence declaration needs them: an EMA of n settles within
    # 1e-6 after about 6n candles, not n.
    scales: tuple[tuple[float, ...], ...] = ()

    def scale_of(self, i: int, j: int) -> float:
        return self.scales[i][j] if self.scales else 1

    def need(self, params: dict) -> int:
        """The candles needed with params (each period parameter's value, and
        the chosen option of param)."""
        if self.param is not None:
            return dict(self.options)[params[self.param]].need(params)
        return (
            sum(
                math.ceil(max(self.scale_of(i, j) * int(params[name]) for j, name in enumerate(stage)))
                for i, stage in enumerate(self.stages)
            )
            + self.candles
        )


@dataclass(frozen=True)
class Entry:
    id: str
    kind: Kind
    category: str
    params: tuple[Param, ...]
    outputs: tuple[Output, ...]
    # The block's place in the builder's palette, lowest first; unique. Set
    # explicitly so the palette never depends on the order modules import in.
    order: int = 0
    min_engine: str = DEFAULT_MIN_ENGINE
    # legacy blocks are frozen: they keep computing exactly as published for
    # the strategies that use them, and pickers hide them in favour of
    # replaced_by.
    legacy: bool = False
    replaced_by: str | None = None
    # Market events only: candles between the event and the candle that
    # confirms it, fixed or set by a parameter.
    confirmation_delay: ConfirmationDelay | None = None
    # Patterns and Market events only: the directions their signal fires in;
    # none for one that only says "detected" (Doji).
    directions: tuple[Direction, ...] = ()
    # Session-anchored blocks only: their warm-up in sessions, which a period
    # parameter cannot express.
    warmup: SessionWarmup | None = None
    # Every other block: the candles it needs before its first value, from
    # its period parameters. A block declares exactly one of the two.
    lookback: Lookback | None = None
    # A recursive block's convergence (#11): the candles after which its
    # value no longer depends on where the loaded history starts, within
    # warmup.TOLERANCE. None for a block that has converged at its lookback (a
    # window: SMA, Bollinger Bands). A host must load the lookback, and loads
    # the convergence too where the exchange has that much history.
    convergence: Lookback | None = None
    # A running total from the first candle loaded (OBV, A/D): its level never
    # converges, whatever the history; only its changes do, at its lookback.
    cumulative: bool = False
    # What the convergence is: "bound", a formula in the periods over the
    # worst measured, or "percentile", a heavy-tailed first-passage time (a
    # reversal, a flip, a base cracking) no formula bounds, declared as a
    # percentile capped at PERCENTILE_MAX_CANDLES: a history can settle later.
    convergence_kind: ConvergenceKind = "bound"
    source: str = ""
    # Windows whose meaning depends on their order (1.1.0, VolatiCloud #5204):
    # each chain names int parameters that must strictly increase (MACD's
    # fast < slow, ULTOSC's fast < medium < slow). A declaration for the host,
    # which refuses a value or hyperopt range out of order when a strategy is
    # saved; compute() runs any stored value as it always did.
    ordered: tuple[tuple[str, ...], ...] = ()

    def __post_init__(self):
        object.__setattr__(self, "outputs", tuple(self._with_role(o) for o in self.outputs))
        self._check_kind()
        if self.legacy and not self.replaced_by:
            raise ValueError(f"legacy block {self.id} must name its replacement (replaced_by)")
        if self.replaced_by and not self.legacy:
            raise ValueError(f"block {self.id} names a replacement but is not legacy")
        if self.warmup is not None:
            anchor = next((p for p in self.params if p.name == self.warmup.param), None)
            if anchor is None or anchor.type != "select" or not set(anchor.options) <= {"day", "week", "month"}:
                raise ValueError(f"block {self.id}: warmup.param must be a day/week/month select parameter")
            if self.warmup.sessions < 1:
                raise ValueError(f"block {self.id}: warmup.sessions must be at least 1")
        self._check_lookback()
        if self.convergence_kind not in ("bound", "percentile"):
            raise ValueError(f"block {self.id}: convergence_kind is bound or percentile")
        if self.convergence_kind == "percentile" and self.convergence is None:
            raise ValueError(f"block {self.id}: a percentile convergence_kind needs a convergence")
        self._check_ordered()

    def _check_ordered(self):
        params = {p.name: p for p in self.params}
        for chain in self.ordered:
            if len(chain) < 2:
                raise ValueError(f"block {self.id}: an ordered chain names at least two parameters")
            if len(set(chain)) != len(chain):
                raise ValueError(f"block {self.id}: an ordered chain names a parameter twice")
            for name in chain:
                if name not in params:
                    raise ValueError(f"block {self.id}: ordered names {name!r}, which is not a parameter")
                if params[name].type != "int":
                    raise ValueError(f"block {self.id}: ordered parameter {name} must be an int")
            defaults = [params[name].default for name in chain]
            if any(a >= b for a, b in pairwise(defaults)):
                raise ValueError(f"block {self.id}: the defaults of {list(chain)} must strictly increase")

    def _check_lookback(self):
        """A block says how much history it needs, one way: in sessions
        (warmup) or in candles (lookback), whose stages name period
        parameters."""
        if (self.warmup is None) == (self.lookback is None):
            raise ValueError(f"block {self.id}: declare exactly one of warmup and lookback")
        if self.cumulative and (self.kind != "indicator" or self.convergence is not None):
            raise ValueError(f"block {self.id}: a cumulative indicator never converges; it declares no convergence")
        if self.lookback is None:
            if self.convergence is not None or self.cumulative:
                raise ValueError(f"block {self.id}: a session block converges at its warmup")
            return
        for name, lb in (("lookback", self.lookback), ("convergence", self.convergence)):
            if lb is not None:
                self._check_declaration(name, lb)

    def _check_declaration(self, name: str, lb: Lookback):
        """A lookback or convergence: stages of period parameters, or one
        declaration per option of the select parameter that chooses."""
        if lb.param is None:
            if lb.options:
                raise ValueError(f"block {self.id}: {name} options need the select parameter that chooses them")
            self._check_stages(name, lb)
            return
        if lb.stages or lb.candles:
            raise ValueError(f"block {self.id}: a {name} has stages or options, not both")
        chooser = next((p for p in self.params if p.name == lb.param), None)
        if chooser is None or chooser.type != "select" or chooser.column:
            raise ValueError(f"block {self.id}: {name}.param must name a select parameter, got {lb.param}")
        if [option for option, _ in lb.options] != list(chooser.options):
            raise ValueError(f"block {self.id}: a {name} by {lb.param} declares every option, in its order")
        for _, option in lb.options:
            if option.param is not None:
                raise ValueError(f"block {self.id}: a {name} option cannot choose again")
            self._check_stages(name, option)

    def _check_stages(self, name: str, lb: Lookback):
        periods = {p.name for p in self.params if p.period}
        for stage in lb.stages:
            if not stage or not set(stage) <= periods:
                raise ValueError(f"block {self.id}: a {name} stage names period parameters, got {stage}")
        if lb.candles < 0:
            raise ValueError(f"block {self.id}: {name}.candles must not be negative")
        if lb.scales and (
            len(lb.scales) != len(lb.stages)
            or any(len(sc) != len(st) for sc, st in zip(lb.scales, lb.stages, strict=True))
            or any(v < 1 for sc in lb.scales for v in sc)
        ):
            raise ValueError(f"block {self.id}: {name}.scales must match its stages, each at least 1")

    def converged_need(self, params: dict) -> int:
        """The candles after which the block's value no longer depends on
        where its history starts: its convergence, never less than its
        lookback."""
        need = self.lookback.need(params) if self.lookback else 0
        return max(need, self.convergence.need(params)) if self.convergence else need

    def _with_role(self, o: Output) -> Output:
        if o.role is not None:
            return o
        if self.kind != "indicator" and o.key == SIGNAL:
            return replace(o, role="signal")
        return replace(o, role="level" if self.kind == "market_event" else "line")

    def _check_kind(self):
        """Each kind's contract: what a condition may do with the block depends
        on it (a Pattern is detected, never compared as a number)."""
        if self.category not in CATEGORIES:
            raise ValueError(f"block {self.id}: category {self.category!r} is not one of {CATEGORIES}")
        own = KIND_CATEGORY.get(self.kind)
        if own is not None and self.category != own:
            raise ValueError(f"block {self.id}: a {self.kind} is in category {own}")
        if own is None and self.category in KIND_CATEGORY.values():
            raise ValueError(f"block {self.id}: category {self.category} is for {self.category.replace('_', ' ')}")
        if len(set(self.directions)) != len(self.directions) or not set(self.directions) <= set(DIRECTIONS):
            raise ValueError(f"block {self.id}: directions must be distinct, from {DIRECTIONS}")
        keys = [o.key for o in self.outputs]
        if len(set(keys)) != len(keys):
            raise ValueError(f"block {self.id}: an output key is declared twice")
        fields = [o.field for o in self.outputs]
        if len(set(fields)) != len(fields):
            raise ValueError(f"block {self.id}: two outputs share a field (the column a strategy writes)")
        roles = [o.role for o in self.outputs]
        if not set(roles) <= set(ROLES):
            raise ValueError(f"block {self.id}: an output's role must be one of {ROLES}")
        if self.kind == "indicator" and set(roles) - {"line"}:
            raise ValueError(f"indicator {self.id}: every output is a line")
        if self.kind == "indicator":
            if self.directions:
                raise ValueError(f"indicator {self.id} cannot have directions")
            if self.confirmation_delay is not None:
                raise ValueError(f"indicator {self.id} cannot have a confirmation_delay")
            if SIGNAL in keys and self.id not in SIGNAL_KEY_GRANDFATHERED:
                raise ValueError(f"indicator {self.id}: the output key {SIGNAL} is reserved for detectable blocks")
            return
        if self.kind == "pattern":
            if keys != [SIGNAL]:
                raise ValueError(f"pattern {self.id} must have one output, {SIGNAL}")
            if self.confirmation_delay is not None:
                raise ValueError(f"pattern {self.id} cannot have a confirmation_delay")
        if self.kind == "market_event":
            self._check_confirmation_delay()
            if SIGNAL not in keys:
                raise ValueError(f"market event {self.id} must have a {SIGNAL} output")
        # Schema 4 carries one signal per block, keyed signal, firing both ways:
        # a later minor version may add a second, which readers that select by
        # role already take.
        if [o.key for o in self.outputs if o.role == "signal"] != [SIGNAL]:
            raise ValueError(f"block {self.id}: one signal output, keyed {SIGNAL}, has the signal role")
        signal = next(o for o in self.outputs if o.key == SIGNAL)
        if signal.range != (-1, 1) or signal.levels or signal.field != "":
            raise ValueError(f"block {self.id}: {SIGNAL} must be the bare output with range (-1, 1) and no levels")

    def _check_confirmation_delay(self):
        d = self.confirmation_delay
        if not isinstance(d, ConfirmationDelay) or d.candles < 0:
            raise ValueError(f"market event {self.id} must declare its confirmation_delay (candles >= 0)")
        if d.param is not None:
            p = next((p for p in self.params if p.name == d.param), None)
            if p is None or p.type != "int" or p.min is None or p.min < 0:
                raise ValueError(
                    f"market event {self.id}: confirmation_delay.param must name a non-negative int parameter"
                )

    def levels(self) -> tuple[Output, ...]:
        """A Market event's referenceable levels: the outputs other than its
        signal, which a condition may compare prices with. None for the other
        kinds."""
        if self.kind != "market_event":
            return ()
        return tuple(o for o in self.outputs if o.role == "level")

    def calculations(self) -> int:
        """The distinct calculations this block offers: one per option of the
        select parameter that chooses its calculation (the Moving Average's
        type, which declares a lookback per option), otherwise one. What a
        public count of the block's kind counts (VolatiCloud #5081, decision
        35)."""
        if self.lookback is not None and self.lookback.param is not None:
            return len(self.lookback.options)
        return 1

    def i18n(self) -> dict:
        base = f"buildingBlocks.{self.id}"
        return {
            "name": f"{base}.name",
            "description": f"{base}.description",
            "params": {p.name: f"{base}.params.{p.name}" for p in self.params},
            "outputs": {o.key: f"{base}.outputs.{o.key}" for o in self.outputs},
        }


Compute = Callable[[pd.DataFrame, dict], pd.DataFrame]


@dataclass(frozen=True)
class Block:
    entry: Entry
    fn: Compute = field(repr=False)

    @property
    def id(self) -> str:
        return self.entry.id

    @classmethod
    def fixture(cls, block_id: str, fn: Compute, outputs: list[str]) -> Block:
        """An unregistered block for tests of the harness itself."""
        entry = Entry(
            id=block_id,
            kind="indicator",
            category="trend",
            params=(),
            outputs=tuple(Output(key=k, field=k) for k in outputs),
            lookback=Lookback(),
        )
        return cls(entry=entry, fn=fn)


_BLOCKS: dict[str, Block] = {}


def block(entry: Entry) -> Callable[[Compute], Compute]:
    """Register fn as the implementation of entry."""

    def register(fn: Compute) -> Compute:
        if entry.id in _BLOCKS:
            raise ValueError(f"building block {entry.id} registered twice")
        _BLOCKS[entry.id] = Block(entry=entry, fn=fn)
        return fn

    return register


def get(block_id: str) -> Block:
    from .errors import UnknownBlockError

    try:
        return _BLOCKS[block_id]
    except KeyError:
        raise UnknownBlockError(f"unknown building block {block_id!r}") from None


def all_blocks() -> list[Block]:
    """Every registered block, in palette order."""
    return sorted(_BLOCKS.values(), key=lambda b: b.entry.order)
