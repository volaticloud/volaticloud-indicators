"""The catalog: every building block's typed contract, exported as catalog.json."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import talib

import volaticloud_indicators as vci
from volaticloud_indicators import registry

ROOT = Path(__file__).parent.parent


def test_committed_catalog_json_is_the_export():
    """catalog.json at the repo root is what export_catalog() produces now."""
    committed = (ROOT / "catalog.json").read_text()
    assert committed == vci.export_catalog(), (
        "catalog.json is stale: run `python -m volaticloud_indicators > catalog.json`"
    )


def test_catalog_names_the_package_version():
    assert json.loads(vci.export_catalog())["package_version"] == vci.__version__


def test_every_entry_is_well_formed():
    doc = json.loads(vci.export_catalog())
    ids = [b["id"] for b in doc["blocks"]]
    assert len(ids) == len(set(ids)), "duplicate block id"
    for b in doc["blocks"]:
        assert b["kind"] in ("indicator", "pattern", "market_event"), b["id"]
        assert b["outputs"], f"{b['id']} has no outputs"
        assert b["i18n"]["name"] and b["i18n"]["description"], b["id"]
        if b["legacy"]:
            assert b["replaced_by"] in ids, f"legacy {b['id']} must point at its replacement"
        for p in b["params"]:
            if p["type"] in ("int", "float"):
                assert p["min"] <= p["default"] <= p["max"], f"{b['id']}.{p['name']} default outside bounds"
                if p["optimisable"]:
                    lo, hi = p["hyperopt"]["default"]
                    slo, shi = p["hyperopt"]["safe_max"]
                    assert slo <= lo <= hi <= shi, f"{b['id']}.{p['name']} hyperopt range"
            if p["type"] == "select":
                assert p["default"] in p["options"], f"{b['id']}.{p['name']}"
        keys = [o["key"] for o in b["outputs"]]
        assert len(keys) == len(set(keys)), b["id"]


# The shape the 1.0 contract settles on (PR #2 review, item 6). Expectations
# are written out by hand from the indicators' definitions, not read back from
# the code that produces the catalog.

# Outputs drawn on the price chart; every other output gets its own pane.
PRICE_PANE = {
    ("SMA", "sma"),
    ("EMA", "ema"),
    ("WMA", "wma"),
    ("DEMA", "dema"),
    ("TEMA", "tema"),
    ("KAMA", "kama"),
    ("MA", "ma"),
    ("LINREG", "line"),
    ("LINREG", "forecast"),
    ("ICHIMOKU", "tenkan"),
    ("ICHIMOKU", "kijun"),
    ("ICHIMOKU", "senkou_a"),
    ("ICHIMOKU", "senkou_b"),
    ("SAR", "sar"),
    ("SUPERTREND", "upper"),
    ("SUPERTREND", "lower"),
    ("SUPERTREND_TRAILING", "line"),
    ("PIVOT", "pivot"),
    ("PIVOT", "r1"),
    ("PIVOT", "s1"),
    ("PIVOT_SESSION", "pivot"),
    ("PIVOT_SESSION", "r1"),
    ("PIVOT_SESSION", "s1"),
    ("PIVOT_SESSION", "r2"),
    ("PIVOT_SESSION", "s2"),
    ("PIVOT_SESSION", "r3"),
    ("PIVOT_SESSION", "s3"),
    ("BB", "upper"),
    ("BB", "middle"),
    ("BB", "lower"),
    ("KC", "upper"),
    ("KC", "middle"),
    ("KC", "lower"),
    ("VWAP", "vwap"),
    ("VWAP_SESSION", "vwap"),
    ("VWAP_BANDS", "vwap"),
    ("VWAP_BANDS", "upper"),
    ("VWAP_BANDS", "lower"),
    ("SESSION_LEVELS", "open"),
    ("SESSION_LEVELS", "high"),
    ("SESSION_LEVELS", "low"),
    ("SESSION_LEVELS", "prev_high"),
    ("SESSION_LEVELS", "prev_low"),
    ("SESSION_LEVELS", "prev_close"),
    ("DIVERGENCE", "low"),
    ("DIVERGENCE", "high"),
    ("SWING", "low"),
    ("SWING", "high"),
    ("STRUCTURE", "low"),
    ("STRUCTURE", "high"),
    ("FVG", "bull_top"),
    ("FVG", "bull_bottom"),
    ("FVG", "bear_top"),
    ("FVG", "bear_bottom"),
    ("QFL", "base"),
    ("SSL", "up"),
    ("SSL", "down"),
    ("PMAX", "pmax"),
    ("PMAX", "mavg"),
}

# The conventional levels an output is read against.
LEVELS = {
    ("RSI", "rsi"): [30, 70],
    ("LAGUERRE_RSI", "rsi"): [0.2, 0.8],
    ("SSL", "direction"): [0],
    ("PMAX", "direction"): [0],
    ("VFI", "vfi"): [0],
    ("VFI", "ma"): [0],
    ("STOCH", "k"): [20, 80],
    ("STOCH", "d"): [20, 80],
    ("STOCH_RSI", "k"): [20, 80],
    ("STOCH_RSI", "d"): [20, 80],
    ("CCI", "cci"): [-100, 100],
    ("WILLR", "willr"): [-80, -20],
    ("MFI", "mfi"): [20, 80],
    ("ADX", "adx"): [25],
    ("MACD", "macd"): [0],
    ("MACD", "histogram"): [0],
    ("MOM", "mom"): [0],
    ("ROC", "roc"): [0],
    ("CMF", "cmf"): [0],
    ("SUPERTREND_TRAILING", "direction"): [0],
    ("AROON", "up"): [30, 70],
    ("AROON", "down"): [30, 70],
    ("AROON", "oscillator"): [0],
    ("LINREG", "slope"): [0],
    ("ULTOSC", "ultosc"): [30, 70],
    ("PPO", "ppo"): [0],
    ("PPO", "histogram"): [0],
    ("CMO", "cmo"): [-50, 50],
    ("TRIX", "trix"): [0],
    ("ADOSC", "adosc"): [0],
    ("ZSCORE", "zscore"): [-2, 2],
}

# The order the builder's palette has always listed the original blocks in,
# each wave 0 correction right after the legacy block it replaces, then the
# candle Patterns.
PALETTE = [
    "SMA",
    "EMA",
    "WMA",
    "DEMA",
    "TEMA",
    "KAMA",
    "MA",
    "LINREG",
    "MACD",
    "ADX",
    "AROON",
    "ICHIMOKU",
    "SAR",
    "SUPERTREND",
    "SUPERTREND_TRAILING",
    "PIVOT",
    "PIVOT_SESSION",
    "SESSION_LEVELS",
    "RSI",
    "STOCH",
    "STOCH_RSI",
    "CCI",
    "WILLR",
    "MOM",
    "ROC",
    "ULTOSC",
    "PPO",
    "CMO",
    "TRIX",
    "ATR",
    "NATR",
    "STDDEV",
    "ATH_DRAWDOWN",
    "ZSCORE",
    "BB",
    "KC",
    "OBV",
    "MFI",
    "VWAP",
    "VWAP_SESSION",
    "VWAP_BANDS",
    "CMF",
    "AD",
    "ADOSC",
    "CDL_ENGULFING",
    "CDL_HAMMER",
    "CDL_SHOOTING_STAR",
    "CDL_MORNING_STAR",
    "CDL_EVENING_STAR",
    "CDL_DOJI",
    "CDL_TWO_CROWS",
    "CDL_THREE_BLACK_CROWS",
    "CDL_THREE_INSIDE",
    "CDL_THREE_LINE_STRIKE",
    "CDL_THREE_OUTSIDE",
    "CDL_THREE_STARS_IN_SOUTH",
    "CDL_THREE_WHITE_SOLDIERS",
    "CDL_ABANDONED_BABY",
    "CDL_ADVANCE_BLOCK",
    "CDL_BELT_HOLD",
    "CDL_BREAKAWAY",
    "CDL_CLOSING_MARUBOZU",
    "CDL_CONCEALING_BABY_SWALLOW",
    "CDL_COUNTERATTACK",
    "CDL_DARK_CLOUD_COVER",
    "CDL_DOJI_STAR",
    "CDL_DRAGONFLY_DOJI",
    "CDL_EVENING_DOJI_STAR",
    "CDL_GAP_SIDE_BY_SIDE_WHITE",
    "CDL_GRAVESTONE_DOJI",
    "CDL_HANGING_MAN",
    "CDL_HARAMI",
    "CDL_HARAMI_CROSS",
    "CDL_HIGH_WAVE",
    "CDL_HIKKAKE",
    "CDL_HIKKAKE_MODIFIED",
    "CDL_HOMING_PIGEON",
    "CDL_IDENTICAL_THREE_CROWS",
    "CDL_IN_NECK",
    "CDL_INVERTED_HAMMER",
    "CDL_KICKING",
    "CDL_KICKING_BY_LENGTH",
    "CDL_LADDER_BOTTOM",
    "CDL_LONG_LEGGED_DOJI",
    "CDL_LONG_LINE",
    "CDL_MARUBOZU",
    "CDL_MATCHING_LOW",
    "CDL_MAT_HOLD",
    "CDL_MORNING_DOJI_STAR",
    "CDL_ON_NECK",
    "CDL_PIERCING",
    "CDL_RICKSHAW_MAN",
    "CDL_RISING_FALLING_THREE_METHODS",
    "CDL_SEPARATING_LINES",
    "CDL_SHORT_LINE",
    "CDL_SPINNING_TOP",
    "CDL_STALLED_PATTERN",
    "CDL_STICK_SANDWICH",
    "CDL_TAKURI",
    "CDL_TASUKI_GAP",
    "CDL_THRUSTING",
    "CDL_TRISTAR",
    "CDL_UNIQUE_THREE_RIVER",
    "CDL_UPSIDE_GAP_TWO_CROWS",
    "CDL_GAP_THREE_METHODS",
    "DIVERGENCE",
    "SWING",
    "STRUCTURE",
    "FVG",
    "QFL",
    "LAGUERRE_RSI",
    "SSL",
    "VFI",
    "PMAX",
]


def _doc():
    return json.loads(vci.export_catalog())


def test_schema_version_names_the_1_0_shape():
    # 3: a lookback may choose by a select parameter (the Moving Average's type).
    # 4: confirmation_delay is {candles, param} (#9).
    assert _doc()["schema_version"] == 4


def test_every_output_says_which_pane_it_is_drawn_in():
    for b in _doc()["blocks"]:
        for o in b["outputs"]:
            want = "price" if (b["id"], o["key"]) in PRICE_PANE else "own"
            assert o["pane"] == want, f"{b['id']}.{o['key']}"


def test_levels_are_a_list_and_replace_bands():
    for b in _doc()["blocks"]:
        for o in b["outputs"]:
            assert "bands" not in o, f"{b['id']}.{o['key']} still has bands"
            assert o["levels"] == LEVELS.get((b["id"], o["key"]), []), f"{b['id']}.{o['key']}"


def test_float_parameters_carry_step_and_decimals():
    for b in _doc()["blocks"]:
        for p in b["params"]:
            if p["type"] != "float":
                assert "step" not in p and "decimals" not in p, f"{b['id']}.{p['name']}"
                continue
            assert isinstance(p["decimals"], int) and p["decimals"] >= 0, f"{b['id']}.{p['name']}"
            assert p["step"] == 10 ** -p["decimals"], f"{b['id']}.{p['name']}"
            for v in (p["default"], p["min"], p["max"]):
                assert round(v, p["decimals"]) == v, f"{b['id']}.{p['name']}: {v} too precise"


def test_source_parameters_are_column_parameters():
    for b in _doc()["blocks"]:
        for p in b["params"]:
            assert p.get("column", False) == (p["name"] == "source"), f"{b['id']}.{p['name']}"


def test_blocks_carry_an_explicit_order_and_are_exported_in_it():
    blocks = _doc()["blocks"]
    orders = [b["order"] for b in blocks]
    assert all(isinstance(o, int) and o > 0 for o in orders)
    assert len(orders) == len(set(orders)), "two blocks share an order"
    assert orders == sorted(orders), "catalog.json is not in palette order"
    assert [b["id"] for b in blocks] == PALETTE


# Hyperopt (decision 29 of VolatiCloud #5081): the catalog says what a user may
# optimise and how far. Expectations written out by hand.


def test_every_lookback_parameter_is_declared_a_period():
    """VolatiCloud sizes a strategy's startup candles from the declared
    periods, so every whole-number lookback length says it is one."""
    for b in _doc()["blocks"]:
        for p in b["params"]:
            assert p.get("period", False) == (p["type"] == "int"), f"{b['id']}.{p['name']}"


def test_source_is_an_optimisable_categorical_parameter():
    """A categorical parameter is optimisable: hyperopt picks among its
    choices, and a user may narrow them but never add one."""
    seen = 0
    for b in _doc()["blocks"]:
        for p in b["params"]:
            if p["name"] != "source":
                continue
            seen += 1
            assert p["optimisable"] is True, b["id"]
            assert p["hyperopt"] == {"choices": ["open", "high", "low", "close"]}, b["id"]
    assert seen == 12  # SMA, EMA, WMA, DEMA, TEMA, KAMA, MA, LINREG, STDDEV, ZSCORE, KC, LAGUERRE_RSI


def test_a_categorical_hyperopt_offers_only_the_parameters_options():
    for b in _doc()["blocks"]:
        for p in b["params"]:
            if p["type"] == "select" and p["optimisable"]:
                assert set(p["hyperopt"]["choices"]) <= set(p["options"]), f"{b['id']}.{p['name']}"
                assert p["default"] in p["hyperopt"]["choices"], f"{b['id']}.{p['name']}"


# Warm-up (VolatiCloud #5081 train F review): a host sizes a strategy's startup
# candles from each block's declared need, so the declaration is measured
# against what the block computes, never trusted.


def _random_walk(n: int = 3000):
    rng = np.random.default_rng(5081)
    close = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, n)))
    open_ = np.r_[close[0], close[:-1]]
    return pd.DataFrame(
        {
            "date": pd.date_range("2024-01-01", periods=n, freq="1h", tz="UTC"),
            "open": open_,
            "high": np.maximum(open_, close) * (1 + rng.uniform(0, 0.01, n)),
            "low": np.minimum(open_, close) * (1 - rng.uniform(0, 0.01, n)),
            "close": close,
            "volume": rng.uniform(100, 1000, n),
        }
    )


def _period_samples(entry):
    """The defaults, every period at its minimum and at its maximum together,
    then each period at its minimum, midpoint and maximum with the others at
    their defaults: deterministic corners, not random draws (#11)."""
    periods = [p for p in entry.params if p.period]
    base = {p.name: int(p.default) for p in periods}
    samples = [base, {p.name: int(p.min) for p in periods}, {p.name: int(p.max) for p in periods}]
    for p in periods:
        samples += [{**base, p.name: v} for v in (int(p.min), (int(p.min) + int(p.max)) // 2, int(p.max))]
    return samples if periods else samples[:1]


def _choice_samples(entry):
    """_period_samples, under each option of the select parameter a lookback
    chooses by (the Moving Average's type): each is a calculation of its own."""
    lb = entry.lookback
    if lb is None or lb.param is None:
        yield from _period_samples(entry)
        return
    for option, _ in lb.options:
        for params in _period_samples(entry):
            yield {**params, lb.param: option}


TALIB_08 = tuple(int(x) for x in talib.__version__.split(".")[:2]) >= (0, 8)


@pytest.mark.parametrize("block_id", [b.entry.id for b in registry.all_blocks() if b.entry.kind == "indicator"])
def test_a_declared_lookback_is_what_the_block_needs(block_id):
    """Before its declared lookback a block may still be warming up; from it
    on, every output has a value. The declaration is never short, and never
    long by more than a candle a stage (TA-Lib's windows take n - 1) and two, so
    Ichimoku's need is its widest window plus its shift, not the sum of its
    three periods."""
    entry = registry.get(block_id).entry
    if entry.lookback is None:
        assert entry.warmup is not None, f"{block_id} declares no history at all"
        return
    df = _random_walk()
    samples = list(_choice_samples(entry))
    for params in samples:
        need = entry.lookback.need(params)
        try:
            out = vci.compute(df, block_id, params)
        except Exception:
            # Only an engine older than the platform's refuses a bound: 2025.10's
            # TA-Lib refuses a period of 1 (#11: the default sample always runs).
            if TALIB_08 or params == samples[0] or 1 not in params.values():
                raise
            continue
        valid = out.notna().all(axis=1).to_numpy()
        assert valid[need:].all(), f"{block_id} {params}: NaN after its declared {need} candles"
        first = int(valid.argmax())
        # A stage may count a candle TA-Lib's window does not take, and an
        # older TA-Lib starts a one-candle signal a candle or two early.
        chosen = entry.lookback
        if chosen.param is not None:
            chosen = dict(chosen.options)[params[chosen.param]]
        slack = len(chosen.stages) + 2
        assert need - first <= slack, f"{block_id} {params}: declares {need}, has values from candle {first}"


def test_a_block_declares_its_history_one_way():
    for b in _doc()["blocks"]:
        assert (b["warmup"] is None) != (b["lookback"] is None), b["id"]
