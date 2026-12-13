"""Focused source/version controls, without an engine build or runtime import."""

from __future__ import annotations

import json
from collections.abc import Sequence
from copy import deepcopy
from pathlib import Path
from typing import cast

import jsonschema
import pytest
from kamerton_benchmark.jsonio import BenchmarkError, JsonObject
from kamerton_benchmark.measurement.measurement_report import RAW_SCHEMA, REPORT_SCHEMA
from kamerton_benchmark.runtime import source_binding
from kamerton_quality.development import development_selection as selection
from kamerton_quality.gate_registry import QualityComponent, SourceBudgets
from kamerton_smoke.input_ownership import InputComponent
from kamerton_smoke.source_inputs import verified_input_tree, verify_input_tree_object

from sources.test_source_input_tree import _git, source_repository

__all__ = ["source_repository"]

_ENGINE = "julia"
_PROGRAM = "src/julia/Kamerton/program.jl"
_LAYOUT = "spec/julia-package-layout.json"
_VERSION_PATH = "spec/assets/consumed-versions.json"
_INPUTS = (_VERSION_PATH, _LAYOUT, "spec/quality-gates.json", _PROGRAM)
_VERSION_KEYS: JsonObject = {
    "spec_versions": ["numerics", "optimizer_state"],
    "file_format_versions": ["tensorpack"],
    "protocol_versions": ["request"],
}
_VERSIONS: JsonObject = {
    "spec_versions": {"numerics": "fixture_numerics_v1", "optimizer_state": "fixture_q8_v2"},
    "file_format_versions": {"tensorpack": "fixture_tensorpack_v1"},
    "protocol_versions": {"request": "fixture_request_v1"},
}


@pytest.fixture
def declared_repository(source_repository: Path) -> Path:
    root = source_repository
    (root / "spec").mkdir()
    (root / "spec/assets").mkdir()
    (root / _VERSION_PATH).write_text(json.dumps(_VERSIONS, sort_keys=True, separators=(",", ":")))
    (root / _PROGRAM).parent.mkdir(parents=True)
    (root / _PROGRAM).write_text("value = 1\n")
    (root / "spec/quality-gates.json").write_text(
        json.dumps(
            {
                "components": [
                    {"component_id": _ENGINE, "path": "src/julia/Kamerton"},
                    {"component_id": "quality_tools", "path": "tools/quality"},
                ]
            }
        )
    )
    (root / _LAYOUT).write_text(
        json.dumps(
            {
                "consumed_inputs": {
                    _ENGINE: {
                        "paths": list(_INPUTS),
                        "versions_path": _VERSION_PATH,
                        "version_keys": _VERSION_KEYS,
                    }
                },
            }
        )
    )
    _git(root, "add", ".")
    _git(root, "commit", "-m", "fixture owned build declaration")
    return root


def test_should_share_the_owner_function_when_selection_and_source_binding_resolve_inputs(
    declared_repository: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: quality and harness use the same imported function, not copied ownership maps.
    shared = source_binding.input_consumers
    assert selection.input_consumers is shared
    calls: list[str] = []

    def record(path: str, components: Sequence[InputComponent]) -> frozenset[str]:
        calls.append(path)
        return shared(path, components)

    monkeypatch.setattr(selection, "input_consumers", record)
    monkeypatch.setattr(source_binding, "input_consumers", record)
    components = tuple(
        QualityComponent(
            row.component_id,
            "interpreted",
            row.path,
            {},
            SourceBudgets(450, 80, 300, 10),
        )
        for row in source_binding.source_components(declared_repository)
    )
    # When: both ordinary selection and exact source capture resolve their own input sets.
    selected = selection._consumers("spec/decisions/COV-001.json", components)
    binding = source_binding.capture_source_binding(declared_repository, _ENGINE)
    # Then: one function sees both calls; the rule file is not an engine program dependency.
    assert selected == frozenset({"quality_tools"})
    assert "spec/decisions/COV-001.json" in calls and _PROGRAM in calls
    assert binding["source_input_paths"] == list(_INPUTS)


def test_should_retain_original_source_objects_when_current_consumed_source_has_changed(
    declared_repository: Path,
) -> None:
    # Given: a captured build whose source is resolved by retained Git objects.
    root = declared_repository
    original = source_binding.capture_source_binding(root, _ENGINE)
    # When: a later source commit changes a consumed input, without relabelling the old build.
    (root / _PROGRAM).write_text("value = 2\n")
    _git(root, "add", ".")
    _git(root, "commit", "-m", "fixture source successor")
    changed = source_binding.capture_source_binding(root, _ENGINE)
    source_binding.verify_source_binding(root, root, _ENGINE, original)
    # Then: the old result still resolves its own source tree, not the current tree.
    assert original["source_tree"] != changed["source_tree"]
    assert original["source_commit"] is None
    assert changed["source_commit"] is None


@pytest.mark.parametrize(
    "field",
    [
        pytest.param("spec_versions", id="numerical-state-meaning"),
        pytest.param("file_format_versions", id="persisted-format-meaning"),
        pytest.param("protocol_versions", id="protocol-meaning"),
    ],
)
@pytest.mark.parametrize(
    "fault",
    [
        pytest.param("missing", id="missing-version"),
        pytest.param("unsupported", id="unsupported-version"),
        pytest.param("extra", id="extra-version"),
    ],
)
def test_should_refuse_version_mismatch_when_a_result_changes_its_consumed_meaning(
    declared_repository: Path,
    field: str,
    fault: str,
) -> None:
    # Given: a result bound to the source-owned accepted semantic versions.
    binding = source_binding.capture_source_binding(declared_repository, _ENGINE)
    values = cast(JsonObject, binding[field])
    # When: a consumed spec/format/protocol meaning is missing, different or extended.
    if fault == "missing":
        values.clear()
    elif fault == "unsupported":
        values[next(iter(values))] = "fixture_unsupported_v99"
    else:
        values["unexpected_meaning"] = "fixture_v1"
    with pytest.raises(BenchmarkError) as caught:
        source_binding.verify_source_binding(
            declared_repository, declared_repository, _ENGINE, binding
        )
    # Then: source versions reject it before any runtime, artifact decode or numerical work.
    assert caught.value.code == "BENCH_ENGINE_SOURCE"


def test_should_refuse_undeclared_source_when_the_family_has_not_adopted_exact_inputs(
    declared_repository: Path,
) -> None:
    # Given: an existing family layout with no reviewed exact build-input declaration.
    (declared_repository / _LAYOUT).write_text("{}")
    # When: shared build admission is asked to capture source without an actual read set.
    with pytest.raises(BenchmarkError) as caught:
        source_binding.capture_source_binding(declared_repository, _ENGINE)
    # Then: conservative selection cannot be silently reinterpreted as exact identity.
    assert caught.value.code == "BENCH_ENGINE_SOURCE"


def test_should_resolve_public_commit_when_release_checking_has_actual_matching_source(
    declared_repository: Path,
) -> None:
    # Given: explicit release-context source, never an ambient commit claim.
    root = declared_repository
    commit = _git(root, "rev-parse", "HEAD")
    unpublished = source_binding.capture_source_binding(root, _ENGINE)
    # When: input checking compares an explicit public snapshot with its consumed tree.
    published = source_binding.capture_source_binding(root, _ENGINE, public_commit=commit)
    source_binding.verify_release_source(root, _ENGINE, published)
    with pytest.raises(BenchmarkError) as caught:
        source_binding.verify_release_source(root, _ENGINE, unpublished)
    # Then: only the explicit matching locator is exposed; this grants no publication authority.
    assert published["source_commit"] == commit
    assert unpublished["source_commit"] is None
    assert caught.value.code == "BENCH_ENGINE_SOURCE"


def test_should_refuse_missing_source_objects_when_a_git_id_has_no_resolving_bytes(
    declared_repository: Path,
) -> None:
    # Given: a real source record with an adjacent invented tree ID.
    binding = source_binding.capture_source_binding(declared_repository, _ENGINE)
    binding["source_tree"] = "f" * len(str(binding["source_tree"]))
    # When: result checking resolves Git objects rather than trusting locator syntax.
    with pytest.raises(BenchmarkError) as caught:
        source_binding.verify_source_binding(
            declared_repository, declared_repository, _ENGINE, binding
        )
    # Then: absent bytes do not establish source evidence.
    assert caught.value.code == "BENCH_ENGINE_SOURCE"


def test_should_enforce_source_versions_in_existing_schema_when_the_report_is_current(
    declared_repository: Path,
) -> None:
    # Given: the existing command/report schema family and a source-bound build projection.
    schema_path = (
        Path(__file__).resolve().parents[4] / "benchmarks/schemas/command-envelope.schema.json"
    )
    schema = json.loads(schema_path.read_text())
    validator = jsonschema.Draft202012Validator(
        {
            "$defs": schema["$defs"],
            "$ref": "#/$defs/measurementRouteIdentity",
        }
    )
    source = source_binding.capture_source_binding(declared_repository, _ENGINE)
    record: JsonObject = {
        **source,
        "engine_id": _ENGINE,
        "executable_sha256": "a" * 64,
        "qualification_sha256": None,
        "build_configuration": {
            **source,
            "optimized": True,
            "instrumented_or_debug": False,
            "basis": "retained_actual_registry_build_argv",
            "commands": [["fixture-build"]],
        },
    }
    # When: a clean record and a missing semantic-version neighbor reach the existing schema.
    validator.validate(record)
    missing = deepcopy(record)
    del missing["spec_versions"]
    # Then: the schema requires semantic version maps and refuses records that omit them.
    assert list(validator.iter_errors(missing))
    assert RAW_SCHEMA.endswith("/v1") and REPORT_SCHEMA.endswith("/v1")
    original = verified_input_tree(declared_repository, _INPUTS)
    verify_input_tree_object(declared_repository, original.tree, _INPUTS)
