"""The catalog: every building block's typed contract, exported as catalog.json."""

import json
from pathlib import Path

import volaticloud_indicators as vci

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
}

# The conventional levels an output is read against.
LEVELS = {
    ("RSI", "rsi"): [30, 70],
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
    "MACD",
    "ADX",
    "ICHIMOKU",
    "SAR",
    "SUPERTREND",
    "SUPERTREND_TRAILING",
    "PIVOT",
    "PIVOT_SESSION",
    "RSI",
    "STOCH",
    "STOCH_RSI",
    "CCI",
    "WILLR",
    "MOM",
    "ROC",
    "ATR",
    "BB",
    "KC",
    "OBV",
    "MFI",
    "VWAP",
    "VWAP_SESSION",
    "CMF",
    "AD",
    "CDL_ENGULFING",
    "CDL_HAMMER",
    "CDL_SHOOTING_STAR",
    "CDL_MORNING_STAR",
    "CDL_EVENING_STAR",
    "CDL_DOJI",
]


def _doc():
    return json.loads(vci.export_catalog())


def test_schema_version_names_the_1_0_shape():
    assert _doc()["schema_version"] == 2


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
    assert seen == 7  # SMA, EMA, WMA, DEMA, TEMA, KAMA, KC


def test_a_categorical_hyperopt_offers_only_the_parameters_options():
    for b in _doc()["blocks"]:
        for p in b["params"]:
            if p["type"] == "select" and p["optimisable"]:
                assert set(p["hyperopt"]["choices"]) <= set(p["options"]), f"{b['id']}.{p['name']}"
                assert p["default"] in p["hyperopt"]["choices"], f"{b['id']}.{p['name']}"
