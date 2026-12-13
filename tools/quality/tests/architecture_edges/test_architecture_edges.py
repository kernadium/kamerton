"""Behavior of the registry-derived ARCH-001 edge audit over every recorded unit."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, cast

import pytest
from kamerton_quality.architecture_edges.architecture_edges import (
    check_architecture_edges,
    write_report,
)
from kamerton_quality.architecture_edges.architecture_edges_fixtures import (
    RUST_ROOT,
    fixture_engine_row,
    write_known_good_fixture,
)
from kamerton_quality.architecture_edges.architecture_edges_model import ArchitectureEdgeError
from kamerton_quality.source_ownership.source_ownership import (
    SourceOwnershipError,
    load_source_ownership,
    owner_for_path,
)

_REPOSITORY_ROOT = Path(__file__).resolve().parents[4]
_FIXTURE_UNIT_COUNT = 7


@pytest.mark.parametrize(
    "mutation",
    ("none", "missing-owner", "unregistered-owner"),
    ids=("one-shared-owner", "missing-shared-owner", "unregistered-engine-owner"),
)
def test_should_require_actual_family_owner_when_shared_python_source_is_resolved(
    tmp_path: Path,
    mutation: str,
) -> None:
    # Given: a real shared helper and ordinary current owner declarations, not a module byte pin.
    relative = "src/python/shared/src/kamerton_python_shared/diagnostics.py"
    source = tmp_path / relative
    source.parent.mkdir(parents=True)
    source.write_text("value_name = 1\n")
    registry = tmp_path / "spec/source-ownership.json"
    registry.parent.mkdir()
    entries = [{"owner": "shared", "path": "src/python/shared/src/kamerton_python_shared"}]
    if mutation == "missing-owner":
        entries = [{"owner": "shared", "path": "tools/quality/src/kamerton_quality"}]
    elif mutation == "unregistered-owner":
        entries[0]["owner"] = "engine:python_third"
    registry.write_text(
        json.dumps({"entries": entries, "ownership_model": "longest_prefix", "revision": 1})
    )
    # When: the real current parser and longest-prefix resolver inspect the actual source path.
    # Then: only the declared shared owner passes; missing and unregistered ownership still fail.
    if mutation == "none":
        assert owner_for_path(relative, load_source_ownership(registry)) == "shared"
    else:
        with pytest.raises(SourceOwnershipError, match=r"OWN10[25]"):
            owner_for_path(relative, load_source_ownership(registry))


def _fixture(tmp_path: Path) -> Path:
    return write_known_good_fixture(_REPOSITORY_ROOT, tmp_path / "fixture")


def test_should_pass_every_unit_when_the_known_good_fixture_is_audited(tmp_path: Path) -> None:
    # Given: the known-good fixture with one .NET, Rust and Python-layout engine
    root = _fixture(tmp_path)
    # When: the registry-derived audit runs
    result = check_architecture_edges(root)
    # Then: every derived unit passes, audits edges and names where its facade map came from
    sources = {unit.unit_id: unit.map_source for unit in result.units}
    assert result.status == "passed"
    assert result.findings == ()
    assert sorted(sources) == [
        "canonical_reference",
        "csharp_shared",
        "dotnet_educational",
        "python_triton",
        "rust_educational",
        "rust_shared:kamerton-contracts",
        "rust_shared:kamerton-tensorpack",
    ]
    assert sources["rust_educational"].startswith("tooling constant")
    assert sources["canonical_reference"].startswith("tooling constant")
    assert sources["dotnet_educational"] == "record spec/dotnet-package-layout.json"
    assert all(unit.edge_count for unit in result.units if unit.engine_id is not None)


def test_should_fail_when_a_registered_engine_is_absent_from_every_layout(tmp_path: Path) -> None:
    # Given: an engine registry naming one more engine than the designated layouts declare
    root = _fixture(tmp_path)
    registry = cast(dict[str, Any], json.loads((root / "spec/engines.json").read_text()))
    registry["engines"].append(fixture_engine_row("zz_unlisted"))
    (root / "spec/engines.json").write_text(json.dumps(registry), encoding="utf-8")
    # When: the audit runs
    findings = check_architecture_edges(root).findings
    # Then: the registry itself carries the completeness failure
    assert [(item.rule_id, item.path) for item in findings] == [
        ("ARCH_EDGE_UNIT_MISSING", "spec/engines.json")
    ]
    assert "zz_unlisted" in findings[0].message


def test_should_fail_when_a_shared_unit_has_no_source_file(tmp_path: Path) -> None:
    # Given: a recorded shared crate whose production root holds no source
    root = _fixture(tmp_path)
    for path in (root / RUST_ROOT / "contracts/src").glob("*.rs"):
        path.unlink()
    # When: the audit runs
    findings = check_architecture_edges(root).findings
    # Then: the empty unit is a completeness failure anchored at its layout record
    assert [(item.rule_id, item.path) for item in findings] == [
        ("ARCH_EDGE_UNIT_MISSING", "spec/rust-package-layout.json")
    ]


def test_should_refuse_when_arch_001_designates_an_unaudited_projection(tmp_path: Path) -> None:
    # Given: an ARCH-001 designation for a projection the checker has no audit for
    root = _fixture(tmp_path)
    decision_path = root / "spec/decisions/ARCH-001.json"
    decision = cast(dict[str, Any], json.loads(decision_path.read_text()))
    decision["normative_value"]["architecture_conformance_artifacts"].append(
        {"path": "spec/java-package-layout.json", "projection_id": "java"}
    )
    decision_path.write_text(json.dumps(decision), encoding="utf-8")
    # When: the audit runs
    # Then: it refuses instead of passing an unaudited projection
    with pytest.raises(ArchitectureEdgeError, match="java"):
        check_architecture_edges(root)


def test_should_write_findings_units_and_observations_when_reported(tmp_path: Path) -> None:
    # Given: a fixture with one seeded kernels-to-runner edge
    root = _fixture(tmp_path)
    kernels = root / RUST_ROOT / "educational/src/kernels.rs"
    kernels.write_text("use crate::runner::Runner;\n" + kernels.read_text(), encoding="utf-8")
    output = tmp_path / "report.json"
    # When: the audit report is written
    write_report(check_architecture_edges(root), output)
    report = cast(dict[str, Any], json.loads(output.read_text()))
    # Then: the report carries the finding, every unit and the reviewed admitted categories
    categories = {
        (row["unit_id"], row["category"], row["target"]) for row in report["observations"]
    }
    assert report["status"] == "failed"
    assert [row["rule_id"] for row in report["findings"]] == ["ARCH_EDGE_FORBIDDEN"]
    assert report["findings"][0]["path"] == "src/rust/educational/src/kernels.rs"
    assert len(report["units"]) == _FIXTURE_UNIT_COUNT
    assert ("rust_educational", "named_exception", "ryu_js") in categories
    assert ("rust_educational", "qualified_category", "configuration") in categories


def _family_fixture(tmp_path: Path) -> tuple[Path, Path, Path]:
    root = _fixture(tmp_path)
    family = root / "src/python/shared/src/kamerton_python_shared"
    family.mkdir(parents=True)
    (family / "__init__.py").write_text("", encoding="utf-8")
    leaf = family / "initialization.py"
    leaf.write_text("import math\n\ndef selected(): return math.pi\n", encoding="utf-8")
    layout_path = root / "spec/python-package-layout.json"
    layout = json.loads(layout_path.read_text())
    layout["shared_numeric_family_designation"] = {
        "import_package": "kamerton_python_shared",
        "shared_root": family.relative_to(root).as_posix(),
        "consumers": ["python_triton", "python_jax"],
        "consumer_packages": [
            {
                "import_package": "kamerton_triton",
                "production_root": "src/python/triton/src/kamerton_triton",
            },
            {
                "import_package": "kamerton_jax",
                "production_root": "src/python/jax/src/kamerton_jax",
            },
        ],
        "designated_modules": [
            "kamerton_python_shared",
            "kamerton_python_shared.initialization",
        ],
        "designated_symbols": [
            {"module": "kamerton_python_shared.initialization", "symbols": ["selected"]}
        ],
        "facade_paths": [
            {"path": leaf.relative_to(root).as_posix(), "facade_id": "random_number_generation"}
        ],
    }
    layout_path.write_text(json.dumps(layout), encoding="utf-8")
    consumer = root / "src/python/triton/src/kamerton_triton/runner/probe.py"
    consumer.write_text(
        "from kamerton_python_shared.initialization import selected\n", encoding="utf-8"
    )
    return root, leaf, consumer


def test_should_classify_selected_family_source_when_consumer_imports_are_audited(
    tmp_path: Path,
) -> None:
    # Given: actual source imports and a fixture-only family selection.
    root, _leaf, _consumer = _family_fixture(tmp_path)
    # When: the normal registry-derived scanner, classifier and matrix all run.
    result = check_architecture_edges(root)
    # Then: the extra owner and consumer are checked, not preclassified as a mock edge.
    assert result.status == "passed"
    assert len(result.units) == _FIXTURE_UNIT_COUNT + 1


@pytest.mark.parametrize(
    ("mutation", "rule"),
    (
        pytest.param("backend", "ARCH_EDGE_UNCLASSIFIED", id="jax-backend"),
        pytest.param("numpy_backend", "ARCH_EDGE_UNCLASSIFIED", id="initializer-numpy"),
        pytest.param("engine", "ARCH_EDGE_ENGINE_IMPORT", id="engine-import"),
        pytest.param("third_consumer", "ARCH_EDGE_EXCEPTION_SCOPE", id="third-consumer"),
        pytest.param("private_symbol", "ARCH_EDGE_UNCLASSIFIED", id="private-symbol"),
        pytest.param("private_attribute", "ARCH_EDGE_UNCLASSIFIED", id="private-attribute"),
        pytest.param("wildcard", "ARCH_EDGE_UNCLASSIFIED", id="wildcard"),
    ),
)
def test_should_refuse_actual_unselected_family_imports_when_source_is_audited(
    tmp_path: Path, mutation: str, rule: str
) -> None:
    # Given: a selected family with actual source mutated at one import boundary.
    root, leaf, consumer = _family_fixture(tmp_path)
    if mutation in ("backend", "numpy_backend", "engine"):
        leaf.write_text(
            {
                "backend": "import jax\n",
                "numpy_backend": "import numpy\n",
                "engine": "import kamerton_jax\n",
            }[mutation],
            encoding="utf-8",
        )
    elif mutation == "third_consumer":
        for name, key in (("python-package-layout.json", "engines"), ("engines.json", "engines")):
            path = root / "spec" / name
            document = json.loads(path.read_text())
            for row in document[key]:
                if row["engine_id"] == "python_triton":
                    row["engine_id"] = "python_third"
            path.write_text(json.dumps(document), encoding="utf-8")
    else:
        source = {
            "private_symbol": "from kamerton_python_shared.initialization import _private\n",
            "private_attribute": (
                "import kamerton_python_shared.initialization as family\nfamily._private()\n"
            ),
            "wildcard": "from kamerton_python_shared.initialization import *\n",
        }[mutation]
        consumer.write_text(source, encoding="utf-8")
    # When: source scanning and the real import classifier feed the existing matrix.
    findings = check_architecture_edges(root).findings
    # Then: the category boundary really fires; no manually preclassified edge is supplied.
    assert any(item.rule_id == rule for item in findings)


@pytest.mark.parametrize(
    ("source", "refused"),
    (
        pytest.param("import numpy\n", False, id="host-diagnostic-numpy"),
        pytest.param("import rfc8785\n", False, id="diagnostic-canonical-json"),
        pytest.param("import jax\n", True, id="no-device-backend"),
        pytest.param("import torch\n", True, id="no-torch-backend"),
    ),
)
def test_should_limit_external_imports_to_selected_diagnostic_responsibility_when_source_is_audited(
    tmp_path: Path, source: str, refused: bool
) -> None:
    # Given: a real diagnostic source file with only its two named host dependencies selected.
    root, leaf, _consumer = _family_fixture(tmp_path)
    layout_path = root / "spec/python-package-layout.json"
    layout = json.loads(layout_path.read_text())
    numeric = layout["shared_numeric_family_designation"]
    numeric["facade_paths"][0]["facade_id"] = "diagnostics"
    numeric["external_import_names_by_facade"] = {"diagnostics": ["numpy", "rfc8785"]}
    layout_path.write_text(json.dumps(layout), encoding="utf-8")
    leaf.write_text(source, encoding="utf-8")
    # When: the existing scanner classifies the actual source imports.
    findings = check_architecture_edges(root).findings
    # Then: host dependencies do not open the boundary to a vendor/device backend.
    assert any(item.rule_id == "ARCH_EDGE_UNCLASSIFIED" for item in findings) is refused


@pytest.mark.parametrize(
    "source",
    (
        pytest.param(
            "from kamerton_canonical.configuration import _private\n", id="pure-unselected"
        ),
        pytest.param(
            "import kamerton_canonical.configuration as protocol\nprotocol._private()\n",
            id="pure-unselected-attribute",
        ),
        pytest.param("from kamerton_canonical.kernels import evaluate\n", id="canonical-math"),
    ),
)
def test_should_refuse_actual_canonical_import_outside_selected_surface_when_source_is_audited(
    tmp_path: Path, source: str
) -> None:
    # Given: real consumer source and an exact protocol symbol roster, not a preclassified edge.
    root, _leaf, consumer = _family_fixture(tmp_path)
    layout_path = root / "spec/python-package-layout.json"
    layout = json.loads(layout_path.read_text())
    layout["shared_python_designation"]["designated_symbols"] = [
        {"module": "kamerton_canonical.configuration", "symbols": ["selected"]}
    ]
    layout_path.write_text(json.dumps(layout), encoding="utf-8")
    consumer.write_text(source, encoding="utf-8")
    # When: source classification and the normal ARCH matrix execute.
    findings = check_architecture_edges(root).findings
    # Then: unselected pure symbols and canonical numerical modules both fail closed.
    assert any(
        item.rule_id in {"ARCH_EDGE_UNCLASSIFIED", "ARCH_EDGE_EXCEPTION_SCOPE"} for item in findings
    )


@pytest.mark.parametrize(
    "placement",
    ("family-doorway", "other-family-leaf", "engine-direct", "engine-root-binding"),
    ids=("family-doorway", "other-family-leaf", "engine-direct", "engine-root-binding"),
)
def test_should_admit_only_family_rng_doorway_when_reference_rng_import_is_planted(
    tmp_path: Path, placement: str
) -> None:
    # Given: the one selected RNG doorway and an actual import planted at one ownership boundary.
    root, family_leaf, consumer = _family_fixture(tmp_path)
    canonical = root / "canonical-reference/src/kamerton_canonical/random_number_generation"
    canonical.mkdir(exist_ok=True)
    (canonical / "__init__.py").write_text("def philox4x32_10(): pass\n", encoding="utf-8")
    doorway = family_leaf.with_name("random_number_generation.py")
    doorway.write_text("", encoding="utf-8")
    layout_path = root / "spec/python-package-layout.json"
    layout = json.loads(layout_path.read_text())
    numeric = layout["shared_numeric_family_designation"]
    numeric["facade_paths"].append(
        {"path": doorway.relative_to(root).as_posix(), "facade_id": "random_number_generation"}
    )
    numeric["permitted_canonical_modules"] = ["kamerton_canonical.random_number_generation"]
    numeric["permitted_canonical_symbols"] = [
        {"module": "kamerton_canonical.random_number_generation", "symbols": ["philox4x32_10"]}
    ]
    layout_path.write_text(json.dumps(layout), encoding="utf-8")
    target = (
        doorway
        if placement == "family-doorway"
        else (family_leaf if placement == "other-family-leaf" else consumer)
    )
    source = (
        "from kamerton_canonical import random_number_generation\n"
        if placement == "engine-root-binding"
        else "from kamerton_canonical.random_number_generation import philox4x32_10\n"
    )
    target.write_text(source, encoding="utf-8")
    # When: the existing actual-source scanner, import classifier and ARCH matrix run.
    result = check_architecture_edges(root)
    # Then: only the selected family leaf imports reference RNG; no engine or sibling escape passes.
    assert (result.status == "passed") == (placement == "family-doorway")
    assert placement == "family-doorway" or any(
        item.path == target.relative_to(root).as_posix()
        and item.rule_id in {"ARCH_EDGE_UNCLASSIFIED", "ARCH_EDGE_EXCEPTION_SCOPE"}
        for item in result.findings
    )
