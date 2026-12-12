"""1.x: the interface is stable (VolatiCloud #5120).

What holds the promise README's "Stability and versioning" makes:

- the public names are exactly the ones it lists;
- every 1.x is held to tests/contract/1.0.json, written once at 1.0 and never
  regenerated: every block 1.0 published, with its parameters, outputs,
  directions and min_engine, the engines it runs on and the dependency floors.
  The file's sha256 is pinned here, so changing it is an explicit act;
- each rule of that freeze is mutation-checked: a copy of the catalog broken
  in exactly that way must be reported;
- the counts a page states per kind come from the catalog, never typed.
"""

import copy
import hashlib
import json
import re
import tomllib
from pathlib import Path

import pytest
from candles import golden_engines

import volaticloud_indicators as vci

ROOT = Path(__file__).parent.parent
CONTRACT_PATH = ROOT / "tests" / "contract" / "1.0.json"
CONTRACT = json.loads(CONTRACT_PATH.read_text())

# Changing tests/contract/1.0.json means changing this line in the same
# review. Only a correction of the file to what 1.0.0 really published is a
# reason to; anything else is a 2.0.
CONTRACT_SHA256 = "0fe3310a34d43b37739a5b95334149421417b3651ba4f78810062b98609843d7"


def _doc():
    return json.loads(vci.export_catalog())


def _project():
    return tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]


def _version_file():
    text = (ROOT / "src" / "volaticloud_indicators" / "_version.py").read_text()
    return re.search(r'__version__ = "(.+)"', text).group(1)


def _widened(now, was):
    """A [low, high] range that still covers the frozen one."""
    return now[0] <= was[0] and now[1] >= was[1]


def contract_violations(doc, project, engines, contract=CONTRACT):
    """Every way the catalog `doc`, the project metadata and the supported
    engines break the 1.0 contract. Empty when 1.x keeps its promise."""
    out = []
    if doc["schema_version"] != contract["schema_version"]:
        out.append("schema_version changed")
    for engine in contract["engines"]:
        if engine not in engines:
            out.append(f"engine {engine} is no longer supported")
    if project["requires-python"] != contract["requires_python"]:
        out.append("requires-python changed")
    if sorted(project["dependencies"]) != sorted(contract["dependencies"]):
        out.append("a dependency floor changed")

    blocks = {b["id"]: b for b in doc["blocks"]}
    for block_id, was in contract["blocks"].items():
        if block_id not in blocks:
            out.append(f"{block_id} is gone")
            continue
        now = blocks[block_id]
        for field in ("kind", "min_engine"):
            if now[field] != was[field]:
                out.append(f"{block_id} changed {field}")
        kind = (now["convergence"] or {}).get("kind")
        if kind != was["convergence_kind"]:
            out.append(f"{block_id} changed its convergence kind")
        if sorted(now["directions"]) != sorted(was["directions"]):
            out.append(f"{block_id} changed directions")
        if was["legacy"] and not now["legacy"]:
            out.append(f"{block_id} is no longer legacy")

        outputs = {o["key"]: o["role"] for o in now["outputs"]}
        for key, role in was["outputs"].items():
            if key not in outputs:
                out.append(f"{block_id} output {key} is gone")
            elif outputs[key] != role:
                out.append(f"{block_id} output {key} changed role")

        params = {p["name"]: p for p in now["params"]}
        for name, w in was["params"].items():
            where = f"{block_id}.{name}"
            if name not in params:
                out.append(f"{where} is gone")
                continue
            p = params[name]
            for field in ("type", "default", "optimisable", "step", "decimals"):
                if field in w and p.get(field) != w[field]:
                    out.append(f"{where} changed {field}")
            if "column" in w and p.get("column", False) != w["column"]:
                out.append(f"{where} changed column")
            if "options" in w and set(w["options"]) - set(p.get("options", [])):
                out.append(f"{where} lost options")
            if "min" in w and not _widened([p["min"], p["max"]], [w["min"], w["max"]]):
                out.append(f"{where} narrowed its bounds")
            wh, ph = w.get("hyperopt"), p.get("hyperopt")
            if wh is None:
                continue
            if ph is None:
                out.append(f"{where} lost its hyperopt")
            elif "choices" in wh and set(wh["choices"]) - set(ph.get("choices", [])):
                out.append(f"{where} lost hyperopt choices")
            elif "default" in wh and ph.get("default") != wh["default"]:
                out.append(f"{where} changed its hyperopt default")
            elif "safe_max" in wh and not _widened(ph.get("safe_max", [0, 0]), wh["safe_max"]):
                out.append(f"{where} narrowed its hyperopt safe_max")
    return out


# --- version ---------------------------------------------------------------------


def test_the_version_is_one_version_everywhere():
    """_version.py, the installed package, the first CHANGELOG entry and the
    exported catalog name the same release."""
    first = next(line for line in (ROOT / "CHANGELOG.md").read_text().splitlines() if line.startswith("## "))
    assert vci.__version__ == _version_file()
    assert first == f"## {_version_file()}"
    assert _doc()["package_version"] == _version_file()


def test_this_release_is_held_to_its_majors_contract():
    """A 1.x is held to the 1.0 contract; a 2.0 would bring a contract of its own."""
    major = _version_file().split(".")[0]
    assert re.fullmatch(r"\d+\.\d+\.\d+", _version_file())
    assert major == CONTRACT["version"].split(".")[0]


def test_the_package_says_it_is_stable():
    assert "Development Status :: 5 - Production/Stable" in _project()["classifiers"]


def test_the_public_names_are_the_ones_the_readme_promises():
    assert sorted(vci.__all__) == sorted(
        [
            "BuildingBlockError",
            "ParameterError",
            "UnknownBlockError",
            "__version__",
            "block_ids",
            "catalog",
            "compute",
            "counts",
            "export_catalog",
        ]
    )
    readme = (ROOT / "README.md").read_text()
    for name in vci.__all__:
        assert f"`{name}" in readme, f"README's stability section does not name {name}"


# --- the contract freeze -------------------------------------------------------------


def test_the_contract_file_is_the_one_1_0_published():
    assert hashlib.sha256(CONTRACT_PATH.read_bytes()).hexdigest() == CONTRACT_SHA256, (
        "tests/contract/1.0.json changed: it is the 1.0 promise, never regenerated"
    )


def test_the_contract_covers_the_whole_1_0_catalog():
    assert len(CONTRACT["blocks"]) == 114
    assert CONTRACT["engines"] == ["2025.10", "2026.11"]


def test_this_release_keeps_the_1_0_contract():
    violations = contract_violations(_doc(), _project(), golden_engines())
    assert not violations, "\n".join(violations)


def _param(doc, block_id, name):
    block = next(b for b in doc["blocks"] if b["id"] == block_id)
    return next(p for p in block["params"] if p["name"] == name)


def _block(doc, block_id):
    return next(b for b in doc["blocks"] if b["id"] == block_id)


def _drop_block(doc, project, engines):
    doc["blocks"] = [b for b in doc["blocks"] if b["id"] != "RSI"]


def _drop_output(doc, project, engines):
    _block(doc, "MACD")["outputs"].pop()


def _change_role(doc, project, engines):
    _block(doc, "DIVERGENCE")["outputs"][-1]["role"] = "line"


def _change_kind(doc, project, engines):
    _block(doc, "CDL_DOJI")["kind"] = "indicator"


def _raise_min_engine(doc, project, engines):
    _block(doc, "RSI")["min_engine"] = "2026.11"


def _change_directions(doc, project, engines):
    _block(doc, "CDL_ENGULFING")["directions"] = ["bullish"]


def _unlegacy(doc, project, engines):
    _block(doc, "SMA")["legacy"] = False


def _drop_param(doc, project, engines):
    _block(doc, "RSI")["params"].pop()


def _change_type(doc, project, engines):
    _param(doc, "RSI", "period")["type"] = "float"


def _change_default(doc, project, engines):
    _param(doc, "RSI", "period")["default"] = 15


def _narrow_bounds(doc, project, engines):
    _param(doc, "RSI", "period")["min"] = 5


def _drop_option(doc, project, engines):
    _param(doc, "MA", "type")["options"].remove("T3")


def _change_column(doc, project, engines):
    _param(doc, "MA", "source")["column"] = False


def _change_optimisable(doc, project, engines):
    _param(doc, "RSI", "period")["optimisable"] = False


def _change_step(doc, project, engines):
    _param(doc, "SUPERTREND", "multiplier")["step"] = 0.5


def _change_decimals(doc, project, engines):
    _param(doc, "SUPERTREND", "multiplier")["decimals"] = 7


def _change_hyperopt_default(doc, project, engines):
    _param(doc, "RSI", "period")["hyperopt"]["default"] = [5, 50]


def _narrow_safe_max(doc, project, engines):
    _param(doc, "RSI", "period")["hyperopt"]["safe_max"] = [10, 20]


def _drop_hyperopt_choice(doc, project, engines):
    _param(doc, "MA", "type")["hyperopt"]["choices"].remove("SMA")


def _change_convergence_kind(doc, project, engines):
    _block(doc, "SAR")["convergence"]["kind"] = "bound"


def _bump_schema(doc, project, engines):
    doc["schema_version"] += 1


def _drop_engine(doc, project, engines):
    engines.remove("2025.10")


def _raise_python(doc, project, engines):
    project["requires-python"] = ">=3.12"


def _raise_floor(doc, project, engines):
    project["dependencies"] = ["numpy>=2", "pandas>=2.2", "TA-Lib>=0.6.8"]


BREAKS = [
    (_drop_block, "RSI is gone"),
    (_drop_output, "MACD output"),
    (_change_role, "changed role"),
    (_change_kind, "CDL_DOJI changed kind"),
    (_raise_min_engine, "RSI changed min_engine"),
    (_change_directions, "CDL_ENGULFING changed directions"),
    (_unlegacy, "SMA is no longer legacy"),
    (_drop_param, "RSI."),
    (_change_type, "RSI.period changed type"),
    (_change_default, "RSI.period changed default"),
    (_narrow_bounds, "RSI.period narrowed its bounds"),
    (_drop_option, "MA.type lost options"),
    (_change_column, "MA.source changed column"),
    (_change_optimisable, "RSI.period changed optimisable"),
    (_change_step, "SUPERTREND.multiplier changed step"),
    (_change_decimals, "SUPERTREND.multiplier changed decimals"),
    (_change_hyperopt_default, "RSI.period changed its hyperopt default"),
    (_narrow_safe_max, "RSI.period narrowed its hyperopt safe_max"),
    (_drop_hyperopt_choice, "MA.type lost hyperopt choices"),
    (_change_convergence_kind, "SAR changed its convergence kind"),
    (_bump_schema, "schema_version changed"),
    (_drop_engine, "engine 2025.10 is no longer supported"),
    (_raise_python, "requires-python changed"),
    (_raise_floor, "a dependency floor changed"),
]


@pytest.mark.parametrize(("breaks", "reported"), BREAKS, ids=[b.__name__.strip("_") for b, _ in BREAKS])
def test_the_contract_catches_each_way_of_breaking_it(breaks, reported):
    doc, project, engines = _doc(), copy.deepcopy(_project()), list(golden_engines())
    breaks(doc, project, engines)
    violations = contract_violations(doc, project, engines)
    assert any(reported in v for v in violations), violations


def test_widening_is_not_a_break():
    """A minor release may widen a bound or a hyperopt safe_max and add an option."""
    doc, project, engines = _doc(), copy.deepcopy(_project()), list(golden_engines())
    period = _param(doc, "RSI", "period")
    period["min"], period["max"] = period["min"] - 1, period["max"] + 100
    period["hyperopt"]["safe_max"] = [period["hyperopt"]["safe_max"][0] - 1, period["hyperopt"]["safe_max"][1] + 1]
    _param(doc, "MA", "type")["options"].append("NEW")
    engines.append("2027.01")
    assert contract_violations(doc, project, engines) == []


# --- counts per kind ---------------------------------------------------------------


def _current(kind):
    return [b for b in _doc()["blocks"] if b["kind"] == kind and not b["legacy"]]


def test_patterns_and_market_events_count_one_per_block_without_legacy():
    assert vci.counts()["patterns"] == len(_current("pattern"))
    assert vci.counts()["market_events"] == len(_current("market_event"))


def test_the_moving_average_counts_as_its_eight_types():
    """The one family: its type chooses among SMA, EMA, WMA, DEMA, TEMA,
    TRIMA, KAMA and T3 (MAMA is no type: it has no period). Every other
    current indicator is one calculation; the nine legacy ones are none."""
    assert vci.counts()["indicators"] == len(_current("indicator")) + 7


def test_only_the_moving_average_chooses_its_calculation_by_a_select():
    """counts() reads a block that declares a lookback per option as one
    calculation per option. Today that is the Moving Average alone; a second
    such block must be checked to really be a family before it is counted so.
    """
    families = [b["id"] for b in _doc()["blocks"] if "param" in (b["lookback"] or {})]
    assert families == ["MA"]


def test_the_catalog_carries_the_counts():
    """A host reads the counts from catalog.json and never re-derives them."""
    assert _doc()["counts"] == vci.counts()


def test_the_counts_are_never_one_blended_total():
    assert set(vci.counts()) == {"indicators", "patterns", "market_events"}


def test_the_readme_states_the_counts_the_catalog_has():
    readme = (ROOT / "README.md").read_text()
    m = re.search(r"\*\*(\d+) indicators, (\d+) candle patterns and (\d+) market events\*\*", readme)
    assert m, "README's opening count sentence is missing"
    c = vci.counts()
    assert [int(g) for g in m.groups()] == [c["indicators"], c["patterns"], c["market_events"]]
