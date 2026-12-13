"""The model calculator's inputs: its rules file, the hardware settings and the level parity."""

from __future__ import annotations

import copy
import json
import shutil
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from kamerton_quality.docs_site.checks import check_level_parity, page_differences
from kamerton_quality.docs_site.facts.configurator_rules import load_configurator_rules
from kamerton_quality.docs_site.facts.hardware_settings import load_hardware
from kamerton_quality.docs_site.pages import Page

_ROOT = Path(__file__).resolve().parents[5]
_SOURCE = _ROOT / "tools/docs-site"
RuleChange = Callable[[dict[str, Any], dict[str, Any]], None]
DocumentChange = Callable[[dict[str, Any]], None]
Damage = Callable[[Path], None]


def _rules_source(tmp_path: Path, change: RuleChange) -> Path:
    document = json.loads((_SOURCE / "data/configurator-rules.json").read_bytes())
    change(document["rules"][0], document)
    (tmp_path / "data").mkdir()
    (tmp_path / "data/configurator-rules.json").write_text(json.dumps(document), encoding="utf-8")
    return tmp_path


def _set(key: str, value: object) -> RuleChange:
    def change(rule: dict[str, Any], _: dict[str, Any]) -> None:
        rule[key] = value

    return change


def _duplicate(_: dict[str, Any], document: dict[str, Any]) -> None:
    document["rules"].append(copy.deepcopy(document["rules"][0]))


def test_should_load_every_rule_when_the_rules_file_is_the_repository_file() -> None:
    # Given: the calculator's rules file as committed.
    source = _SOURCE
    # When: the build loads it.
    document = load_configurator_rules(source)
    # Then: every rule carries a verdict, both reasons and a basis.
    rules = document["rules"]
    assert isinstance(rules, list) and len(rules) == len({rule["id"] for rule in rules})
    assert {rule["verdict"] for rule in rules} == {"not_possible", "not_recommended", "unusual"}


@pytest.mark.parametrize(
    ("change", "pattern"),
    [
        pytest.param(_set("verdict", "forbidden"), "verdict must be one of", id="unknown-verdict"),
        pytest.param(
            _set("basis", "Because we said so."), "basis must cite", id="basis-without-citation"
        ),
        pytest.param(_set("guided", " "), "non-empty text", id="empty-guided-reason"),
        pytest.param(_set("when", [{"colour": "red"}]), "unknown clause", id="unknown-clause"),
        pytest.param(
            _set("when", [{"wider": ["working", "engine"]}]), "invalid arguments", id="unknown-role"
        ),
        pytest.param(
            _set("when", [{"narrower_than": ["master", 8.5]}]),
            "invalid arguments",
            id="fractional-bits",
        ),
        pytest.param(_set("when", []), "non-empty list", id="no-clauses"),
        pytest.param(_set("extra", 1), "fields must be exactly", id="unknown-field"),
        pytest.param(_duplicate, "used twice", id="duplicate-id"),
    ],
)
def test_should_refuse_the_rules_file_when_a_rule_is_malformed(
    tmp_path: Path, change: RuleChange, pattern: str
) -> None:
    # Given: the rules file with one planted defect.
    source = _rules_source(tmp_path, change)
    # When: the build loads it.
    with pytest.raises(ValueError, match=pattern) as refused:
        load_configurator_rules(source)
    # Then: the refusal names the rule.
    assert "configurator rule" in str(refused.value)


def _hardware_root(tmp_path: Path) -> Path:
    shutil.copytree(_ROOT / "benchmarks/hardware", tmp_path / "benchmarks/hardware")
    shutil.copytree(_ROOT / "benchmarks/schemas", tmp_path / "benchmarks/schemas")
    return tmp_path


def _edit(path: str, change: DocumentChange) -> Damage:
    def apply(root: Path) -> None:
        target = root / "benchmarks/hardware" / path
        document = json.loads(target.read_bytes())
        change(document)
        target.write_text(json.dumps(document, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    return apply


def _drop_device(root: Path) -> None:
    (root / "benchmarks/hardware/devices/h100-sxm.json").unlink()


def _device(change: DocumentChange) -> Damage:
    return _edit("devices/strix-halo.json", change)


@pytest.mark.parametrize(
    "damage",
    [
        pytest.param(_drop_device, id="listed-device-missing"),
        pytest.param(_device(lambda doc: doc.update(id="other")), id="id-differs-from-file"),
        pytest.param(
            _device(lambda doc: doc["instructions"]["bf16"]["matrix"].update(status="maybe")),
            id="unknown-instruction-status",
        ),
        pytest.param(
            _device(lambda doc: doc["memory"]["usable_bytes"].update(kind="rumour")),
            id="unknown-provenance-kind",
        ),
        pytest.param(
            _device(lambda doc: doc["instructions"]["bf16"]["matrix"].update(source="S9")),
            id="missing-source",
        ),
    ],
)
def test_should_refuse_the_site_when_the_hardware_settings_fail_their_validator(
    tmp_path: Path, damage: Damage
) -> None:
    # Given: the repository's hardware settings with one planted defect.
    root = _hardware_root(tmp_path)
    damage(root)
    # When: the build loads them.
    with pytest.raises(ValueError, match="hardware settings are refused") as refused:
        load_hardware(root)
    # Then: the refusal names a file of the settings.
    assert "benchmarks/hardware/" in str(refused.value)


def test_should_bundle_every_device_in_catalogue_order_when_the_settings_are_valid() -> None:
    # Given: the repository's hardware settings.
    root = _ROOT
    # When: the build loads them.
    loaded = load_hardware(root)
    # Then: the devices follow the catalogue's groups, each once.
    catalog = json.loads((root / "benchmarks/hardware/catalog.json").read_bytes())
    order = [name for group in catalog["groups"] for name in group["devices"]]
    devices = loaded["devices"]
    assert isinstance(devices, list)
    assert [device["id"] for device in devices] == order
    assert loaded["available"] is True and len(set(order)) == len(order)


def _page(fragment: str) -> Page:
    return Page("planted", "Planted", "Learn", "s", "", fragment=fragment)


_PARITY = (
    '<div data-level="simple"><p>{{fact:story.rows}} rows</p>{extra}</div>\n'
    '<div data-level="expert"><p>{{fact:story.rows|int}} rows</p></div>'
)


@pytest.mark.parametrize(
    ("extra", "item"),
    [
        pytest.param("<p>{{fact:story.seed}}</p>", "fact story.seed", id="fact-in-one-level"),
        pytest.param(
            '<div class="figure-stage" data-figure="nn-config"></div>',
            "figure nn-config",
            id="figure-in-one-level",
        ),
        pytest.param("<table><tr><td>a</td></tr></table>", "table", id="table-in-one-level"),
        pytest.param(
            '<aside class="callout" data-kind="warning"><p>w</p></aside>',
            "warning warning",
            id="warning-in-one-level",
        ),
        pytest.param(
            "<details><summary>m</summary></details>", "disclosure", id="disclosure-in-one-level"
        ),
    ],
)
def test_should_name_the_page_and_item_when_one_level_holds_more(
    tmp_path: Path, extra: str, item: str
) -> None:
    # Given: a page whose guided version holds one item more, and an empty known list.
    page = _page(_PARITY.replace("{extra}", extra))
    (tmp_path / "data").mkdir()
    (tmp_path / "data/level-parity-known.json").write_text(
        json.dumps({"schema": "kamerton.docs-level-parity-known/v1", "pages": {}}), encoding="utf-8"
    )
    # When: the parity check runs.
    with pytest.raises(ValueError) as refused:
        check_level_parity([page], tmp_path)
    # Then: the refusal names the page and the item, and the same page without it passes.
    assert f"planted: {item}: 1 in the guided version, 0 in the expert version" in str(
        refused.value
    )
    assert page_differences(_page(_PARITY.replace("{extra}", ""))) == {}


def test_should_refuse_a_stale_entry_when_a_listed_difference_is_fixed(tmp_path: Path) -> None:
    # Given: a page that now matches, still listed as differing.
    page = _page(_PARITY.replace("{extra}", ""))
    (tmp_path / "data").mkdir()
    (tmp_path / "data/level-parity-known.json").write_text(
        json.dumps(
            {"schema": "kamerton.docs-level-parity-known/v1", "pages": {"planted": ["table"]}}
        ),
        encoding="utf-8",
    )
    # When: the parity check runs.
    with pytest.raises(ValueError) as refused:
        check_level_parity([page], tmp_path)
    # Then: the list must shrink.
    assert "planted: table now matches" in str(refused.value)
