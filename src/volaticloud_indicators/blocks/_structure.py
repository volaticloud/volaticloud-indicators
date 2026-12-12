"""Causal swing points, shared by the Market events built on them.

A swing low is a candle whose low is strictly below the `left` lows before it
and not above the `right` lows after it; a swing high the mirror on highs
(Williams' fractal, generalised to any number of candles each side, as
TradingView's ta.pivotlow and ta.pivothigh define it). Of two equal lows the
first is the swing. A swing is only known once its `right` candles have
closed, so it is reported on its confirmation candle, t + right, never on t.
"""

from __future__ import annotations

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from ..errors import ParameterError


def _swings(x: np.ndarray, left: int, right: int, below: bool) -> np.ndarray:
    """Whether each candle is a swing (low when below, else high), for
    candles that have left candles before them and right after them."""
    n = len(x)
    out = np.zeros(n, dtype=bool)
    if n < left + right + 1:
        return out
    v = x if below else -x
    windows = sliding_window_view(v, left + right + 1)
    centre = windows[:, left]
    with np.errstate(invalid="ignore"):
        ok = (centre[:, None] < windows[:, :left]).all(axis=1) & (centre[:, None] <= windows[:, left + 1 :]).all(axis=1)
    ok &= ~np.isnan(windows).any(axis=1)
    out[left : n - right] = ok
    return out


def confirmed_swings(low: np.ndarray, high: np.ndarray, left: int, right: int) -> tuple[np.ndarray, np.ndarray]:
    """Swing lows and highs, each marked on its confirmation candle: element
    c is True when candle c - right is a swing that candle c confirms. A
    swing needs at least one candle after it: right below 1 is refused."""
    if right < 1:
        raise ParameterError(f"right: a swing needs at least 1 candle after it, got {right}")
    lows = _swings(np.asarray(low, dtype=float), left, right, below=True)
    highs = _swings(np.asarray(high, dtype=float), left, right, below=False)
    shift = lambda a: np.r_[np.zeros(right, dtype=bool), a[: len(a) - right]]  # noqa: E731
    return shift(lows), shift(highs)
