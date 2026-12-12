"""A session with missing candles inside it (#6).

The session blocks' definition: a session is whole once the data holds its
first candle, unless the data starts inside it. Candles missing later in the
session (an exchange outage, a delisting pause) are not detected: the session
blocks compute over the candles that are there. month_cross leaves out Monday
2025-02-10 whole, which at the day anchor is a missing session (its pivots are
missing, tests/test_wave0.py) and at the week and month anchors is a gap
inside a session: the week of 2025-02-10 has no Monday, but its first candle
(Tuesday 00:00) is in the data, so it counts as whole, and so does February.

These tests pin that definition, so it is enforced rather than incidental.
Detecting the gap would change published golden values, so it is 2.0 work.
Expectations are computed here from the candles, never read from the package.
"""

import numpy as np
import pandas as pd
import pytest
from candles import load_candles

import volaticloud_indicators as vci

SESSION_BLOCKS = ("VWAP_SESSION", "VWAP_BANDS", "PIVOT_SESSION", "SESSION_LEVELS")

# (anchor, the gapped session, the session after it)
GAPPED = [
    ("week", "2025-02-10", "2025-02-17"),
    ("month", "2025-02-01", "2025-03-01"),
]


def _session(df, start, anchor):
    """The candles of the calendar session that starts at start."""
    lo = pd.Timestamp(start, tz="UTC")
    hi = lo + (pd.DateOffset(months=1) if anchor == "month" else pd.Timedelta(days=7))
    return (df["date"] >= lo) & (df["date"] < hi)


def test_month_cross_has_a_gap_inside_its_week_and_month():
    df = load_candles("month_cross")
    days = set(df["date"].dt.normalize())
    assert pd.Timestamp("2025-02-10", tz="UTC") not in days
    assert pd.Timestamp("2025-02-09", tz="UTC") in days and pd.Timestamp("2025-02-11", tz="UTC") in days


@pytest.mark.parametrize(("anchor", "gapped", "_"), GAPPED)
def test_vwap_reads_a_gapped_session_over_the_candles_there(anchor, gapped, _):
    df = load_candles("month_cross")
    rows = _session(df, gapped, anchor)
    tp = (df["high"] + df["low"] + df["close"]) / 3
    want = (tp * df["volume"])[rows].cumsum() / df["volume"][rows].cumsum()
    out = vci.compute(df, "VWAP_SESSION", {"anchor": anchor})
    np.testing.assert_allclose(out["vwap"][rows].to_numpy(), want.to_numpy(), rtol=1e-12)
    bands = vci.compute(df, "VWAP_BANDS", {"anchor": anchor})
    assert bands[rows].notna().all().all(), "VWAP_BANDS left the gapped session out"


@pytest.mark.parametrize(("anchor", "gapped", "after"), GAPPED)
def test_the_next_session_reads_the_gapped_one_as_its_previous(anchor, gapped, after):
    df = load_candles("month_cross")
    prev = df[_session(df, gapped, anchor)]
    h, low, c = prev["high"].max(), prev["low"].min(), prev["close"].iloc[-1]
    rows = _session(df, after, anchor)
    pivots = vci.compute(df, "PIVOT_SESSION", {"anchor": anchor})[rows]
    np.testing.assert_allclose(pivots["pivot"].to_numpy(), (h + low + c) / 3, rtol=1e-12)
    levels = vci.compute(df, "SESSION_LEVELS", {"anchor": anchor})[rows]
    np.testing.assert_allclose(levels["prev_high"].to_numpy(), h, rtol=0)
    np.testing.assert_allclose(levels["prev_low"].to_numpy(), low, rtol=0)
    np.testing.assert_allclose(levels["prev_close"].to_numpy(), c, rtol=0)


@pytest.mark.parametrize("block_id", SESSION_BLOCKS)
def test_each_session_block_states_the_definition(block_id):
    source = vci.registry.get(block_id).entry.source
    assert "whole once its first candle is in the data" in source, block_id
    assert "candles missing inside a session are not detected" in source, block_id
