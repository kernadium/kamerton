"""The TUI stays a separate client: framework-free core, no harness code, recorded fixtures."""

from __future__ import annotations

import ast
import hashlib
import json
import runpy
from collections.abc import Callable
from pathlib import Path
from typing import cast

import jsonschema
import pytest
from recorded_harness import FIXTURES, MANIFEST
from referencing import Registry

PACKAGE = Path(__file__).parents[1] / "src" / "kamerton_benchmark_tui"
REPOSITORY = Path(__file__).parents[3]
SCHEMAS = REPOSITORY / "benchmarks" / "schemas"
_SCHEMA_REGISTRY = cast(
    Callable[[Path], Registry[object]],
    runpy.run_path(str(Path(__file__).parents[1] / "scripts" / "recording_identity.py"))[
        "schema_registry"
    ],
)


def imported_roots(path: Path) -> set[str]:
    roots: set[str] = set()
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.Import):
            roots.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            roots.add(node.module.split(".")[0])
    return roots


@pytest.mark.parametrize(
    "layer",
    [
        pytest.param("machine_interface", id="machine-interface"),
        pytest.param("presentation", id="presentation"),
    ],
)
def test_should_import_no_ui_framework_when_a_layer_must_survive_a_framework_change(
    layer: str,
) -> None:
    # Given:
    modules = sorted((PACKAGE / layer).glob("*.py"))

    # When:
    imported = set().union(*(imported_roots(module) for module in modules))

    # Then:
    assert modules
    assert not imported & {"textual", "rich"}


def test_should_never_import_harness_code_when_any_module_talks_to_the_harness() -> None:
    # Given:
    modules = sorted(PACKAGE.rglob("*.py"))

    # When:
    imported = set().union(*(imported_roots(module) for module in modules))

    # Then:
    assert not {root for root in imported if root.startswith("kamerton_benchmark")} - {
        "kamerton_benchmark_tui"
    }


def test_should_list_every_fixture_with_its_digest_when_fixtures_are_recorded() -> None:
    # Given:
    listed = {str(entry["file"]): str(entry["sha256"]) for entry in MANIFEST["fixtures"]}

    # When:
    present = {
        path.name: hashlib.sha256(path.read_bytes()).hexdigest()
        for path in FIXTURES.iterdir()
        if path.name != "manifest.json"
    }

    # Then:
    assert present == listed


def test_should_retain_content_provenance_when_fixtures_have_no_public_commit_yet() -> None:
    # Given: the recorder retained a bounded snapshot, not an unpublishable Git history identity.
    snapshot = MANIFEST["recording_source_snapshot"]
    # When: its source paths and content identities are inspected independently of current HEAD.
    digests = list(snapshot.values())
    # Then: the original source identities remain usable after the public history is created.
    assert snapshot and list(snapshot) == sorted(snapshot)
    assert "tools/benchmark-tui/scripts/record_fixtures.py" in snapshot
    assert all(len(digest) == hashlib.sha256().digest_size * 2 for digest in digests)
    assert all(set(digest) <= set("0123456789abcdef") for digest in digests)


def test_should_match_the_harness_published_schemas_when_fixtures_are_current() -> None:
    # Given:
    registry = _SCHEMA_REGISTRY(SCHEMAS)
    envelopes = jsonschema.Draft202012Validator(
        json.loads((SCHEMAS / "command-envelope.schema.json").read_text()),
        registry=registry,
    )
    events = jsonschema.Draft202012Validator(
        json.loads((SCHEMAS / "event.schema.json").read_text()),
        registry=registry,
    )
    current = [
        entry
        for entry in MANIFEST["fixtures"]
        if entry["origin"] != "synthetic_unsupported_version"
    ]

    # When:
    invalid = [
        (str(entry["file"]), error.message)
        for entry in current
        for line in (FIXTURES / str(entry["file"])).read_text().splitlines()
        for error in (events if str(entry["file"]).endswith(".jsonl") else envelopes).iter_errors(
            json.loads(line)
        )
    ]

    # Then:
    assert len(current) == len(MANIFEST["fixtures"]) - 1
    assert invalid == []
