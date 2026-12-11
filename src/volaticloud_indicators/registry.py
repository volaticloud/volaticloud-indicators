"""Building blocks and their catalog entries.

A building block is one calculation plus its catalog entry: the typed
contract (parameters, outputs, scales) that VolatiCloud's builder, backend and
generated strategies all read. The entry is declared next to the maths, with
the block's function, so the two cannot drift.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Literal

import pandas as pd

Kind = Literal["indicator", "pattern", "market_event"]
ParamType = Literal["int", "float", "select"]
Pane = Literal["price", "own"]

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
    """

    key: str
    field: str
    range: tuple[float, float] | None = None
    levels: tuple[float, ...] = ()
    pane: Pane = "own"


@dataclass(frozen=True)
class SessionWarmup:
    """History a session-anchored block needs before its first value: whole
    sessions of the length its anchor parameter (param: day, week or month)
    chooses. A host converts it to candles of its timeframe, counting a month
    as 31 days, and loads that much before trading."""

    sessions: int
    param: str = "anchor"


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
    # confirms it.
    confirmation_delay: int | None = None
    # Session-anchored blocks only: their warm-up in sessions, which a period
    # parameter cannot express.
    warmup: SessionWarmup | None = None
    source: str = ""

    def __post_init__(self):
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
            category="test",
            params=(),
            outputs=tuple(Output(key=k, field=k) for k in outputs),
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
