"""Semantic-identity tests for the strict COV-001 Coverlet adapter."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any, cast

import pytest
from kamerton_quality import cli
from kamerton_quality.coverage_core import coverage_artifacts
from kamerton_quality.coverage_core.coverage_gate import CoverageError
from kamerton_quality.coverage_dotnet import coverage_dotnet_build, coverage_dotnet_mutations
from kamerton_quality.coverage_dotnet.coverage_dotnet import (
    DotnetBranchDataMissingError,
    DotnetNondeterministicPathError,
    semantic_coverlet_report,
)
from kamerton_quality.coverage_execution import coverage_command_policy, coverage_execution
from kamerton_quality.coverage_rust import coverage_rust_input
from kamerton_quality.gate_registry import RegistryError

from tools.quality.tests.coverage_dotnet.coverage_dotnet_gate_support import (
    coverlet_document,
    coverlet_method,
)

_REPOSITORY_ROOT = Path(__file__).resolve().parents[4]


@pytest.mark.parametrize(
    "mutation",
    ("schema", "restore-count", "artifact-order", "artifact-path"),
    ids=("noncurrent-schema", "restore-denominator", "artifact-order", "foreign-project"),
)
def test_should_reject_current_family_receipt_when_authenticated_profile_is_substituted(
    mutation: str,
) -> None:
    # Given: an authored current family receipt that independently passes the real validator.
    artifacts = [
        {"byte_count": 4, "path": path.as_posix(), "sha256": "b" * 64}
        for path in coverage_dotnet_build.consumed_paths(Path())
    ]
    prebuild = "a" * 64
    receipt = dict(
        coverage_dotnet_build.build_receipt_document(
            coverage_dotnet_build.BuildReceiptInputs(
                prebuild,
                ({"argv": ["restore"]}, {"argv": ["build"]}),
                (0, 0),
                artifacts,
                len(coverage_dotnet_build.restore_paths(Path())),
                coverage_dotnet_build.RUNTIME_ATTESTATION_FIXTURE,
                {"byte_count": 1, "path": "/trusted/dotnet", "sha256": "c" * 64},
            )
        )
    )
    coverage_dotnet_build.validate_receipt(receipt, prebuild, artifacts)
    candidate = dict(receipt)
    if mutation == "schema":
        candidate["schema"] = "kamerton.coverage-dotnet-build-receipt/v2"
    elif mutation == "restore-count":
        candidate["restore_generated_file_count"] = (
            len(coverage_dotnet_build.restore_paths(Path())) + 5
        )
    elif mutation == "artifact-order":
        candidate["artifacts"] = list(reversed(artifacts))
    else:
        candidate["artifacts"] = [
            {
                **artifacts[0],
                "path": "build/dotnet/bin/Unregistered/Release/net11.0/Unregistered.dll",
            },
            *artifacts[1:],
        ]
    # When: the strict receipt reader consumes one changed schema or concrete artifact roster.
    # Then: no substituted receipt is admitted, and the independent control stays unchanged.
    with pytest.raises(
        coverage_dotnet_build.DotnetBuildError, match=r"normalized \.NET build receipt differs"
    ):
        coverage_dotnet_build.validate_receipt(candidate, prebuild, artifacts)
    assert receipt["artifacts"] == artifacts


def test_should_canonicalize_complete_coverlet_json_when_roots_and_order_differ(
    tmp_path: Path,
) -> None:
    # Given: the same complete report emitted under two authenticated checkout roots and orders.
    first_root = tmp_path / "first-clone"
    second_root = tmp_path / "second-clone"
    first_root.mkdir()
    second_root.mkdir()
    first_engine = first_root / "src/dotnet/Kamerton.Educational/Engine.cs"
    first_runner = first_root / "src/dotnet/Kamerton.Educational.Runner/Runner.cs"
    second_engine = second_root / "src/dotnet/Kamerton.Educational/Engine.cs"
    second_runner = second_root / "src/dotnet/Kamerton.Educational.Runner/Runner.cs"
    first = json.dumps(
        {
            "module-a": {first_engine.as_posix(): coverlet_document()},
            "module-b": {first_runner.as_posix(): coverlet_document()},
        },
        separators=(",", ":"),
    ).encode()
    reordered = json.dumps(
        {
            "module-b": {second_runner.as_posix(): coverlet_document()},
            "module-a": {second_engine.as_posix(): coverlet_document()},
        },
        separators=(",", ":"),
    ).encode()

    # When: the .NET adapter projects both validated vendor documents.
    first_semantic = semantic_coverlet_report(first_root, first)
    reordered_semantic = semantic_coverlet_report(second_root, reordered)

    # Then: root-bearing raw bytes differ while portable complete semantics agree.
    assert first != reordered
    assert first_semantic == reordered_semantic


def test_should_reject_coverlet_semantics_when_foreign_root_is_present(tmp_path: Path) -> None:
    # Given: a document path outside the authenticated checkout root.
    repository_root = tmp_path / "clone"
    foreign_root = tmp_path / "foreign"
    repository_root.mkdir()
    foreign_root.mkdir()
    raw = json.dumps(
        {
            "module": {
                (foreign_root / "src/dotnet/Kamerton.Educational/Engine.cs").as_posix(): (
                    coverlet_document()
                )
            }
        },
        separators=(",", ":"),
    ).encode()

    # When: portable semantics are requested.
    with pytest.raises(DotnetNondeterministicPathError, match="foreign absolute document"):
        # Then: another checkout cannot be laundered through the current root.
        semantic_coverlet_report(repository_root, raw)


def test_should_reject_coverlet_semantics_when_projected_paths_collide(tmp_path: Path) -> None:
    # Given: absolute and relative spellings that project to one document identity.
    repository_root = tmp_path / "clone"
    repository_root.mkdir()
    relative = "src/dotnet/Kamerton.Educational/Engine.cs"
    absolute = (repository_root / relative).as_posix()
    raw = json.dumps(
        {
            "module-a": {absolute: coverlet_document()},
            "module-b": {relative: coverlet_document()},
        },
        separators=(",", ":"),
    ).encode()

    # When: portable semantics are requested.
    with pytest.raises(DotnetNondeterministicPathError, match="duplicate document path"):
        # Then: normalization cannot silently overwrite a complete vendor subtree.
        semantic_coverlet_report(repository_root, raw)


def test_should_reject_coverlet_semantics_when_complete_value_changes(tmp_path: Path) -> None:
    # Given: two otherwise identical reports with one changed vendor value.
    repository_root = tmp_path / "clone"
    repository_root.mkdir()
    source = (repository_root / "src/dotnet/Kamerton.Educational/Engine.cs").as_posix()
    first = json.dumps(
        {"module": {source: coverlet_document(coverlet_method(lines={"10": 1}))}},
        separators=(",", ":"),
    ).encode()
    changed = json.dumps(
        {"module": {source: coverlet_document(coverlet_method(lines={"10": 0}))}},
        separators=(",", ":"),
    ).encode()

    # When: both complete vendor subtrees are projected.
    first_semantic = semantic_coverlet_report(repository_root, first)
    changed_semantic = semantic_coverlet_report(repository_root, changed)

    # Then: the changed vendor value remains observable in semantic identity.
    assert first_semantic != changed_semantic


def test_should_reject_coverlet_semantics_when_document_subtree_is_invalid(tmp_path: Path) -> None:
    # Given: a portable document path whose method omits the required branch data.
    source = (tmp_path / "src/dotnet/Kamerton.Educational/Engine.cs").as_posix()
    raw = json.dumps(
        {"module": {source: {"Example.Type": {"Execute": {"Lines": {"10": 1}}}}}},
        separators=(",", ":"),
    ).encode()

    # When: semantic identity is requested directly.
    with pytest.raises(DotnetBranchDataMissingError, match="lacks Lines or Branches"):
        # Then: path projection cannot bypass the complete adapter validation.
        semantic_coverlet_report(tmp_path, raw)


def test_should_reject_coverlet_semantics_when_duplicate_member_is_present(
    tmp_path: Path,
) -> None:
    # Given: a Coverlet object whose duplicate member would make projection ambiguous.
    duplicate = b'{"module":{},"module":{}}'

    # When: canonical semantics are requested.
    with pytest.raises(DotnetBranchDataMissingError, match="duplicate JSON member"):
        # Then: duplicate-key rejection precedes canonical comparison.
        semantic_coverlet_report(tmp_path, duplicate)


def _live_decision() -> dict[str, Any]:
    return cast(
        dict[str, Any], json.loads((_REPOSITORY_ROOT / "spec/decisions/COV-001.json").read_bytes())
    )


@pytest.mark.parametrize(
    "engine_ids",
    [
        pytest.param(("dotnet_educational",), id="educational-only"),
        pytest.param(("dotnet_optimized",), id="optimized-only"),
    ],
)
def test_should_surface_coverlet_sequence_rule_when_single_dotnet_engine_runs_or_verifies(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, engine_ids: tuple[str, ...]
) -> None:
    # Given: the live COV-001 decision and a registry containing only one .NET engine
    decision = _live_decision()
    execution = decision["execution"]
    monkeypatch.setattr(coverage_execution, "load_coverage_decision", lambda _paths: decision)
    monkeypatch.setattr(coverage_execution, "load_engine_ids", lambda _path: engine_ids)
    monkeypatch.setattr(coverage_rust_input, "load_component_ids", lambda *_args: ())

    # When: both the run wrapper and the verify wrapper prepare coverage commands
    with pytest.raises(CoverageError) as run_error:
        coverage_execution._prepare_environment(tmp_path, runner_environment={})
    with pytest.raises(CoverageError) as verify_error:
        cli._verify_commands(execution, engine_ids, (), False)

    # Then: both wrappers preserve COV001_DOTNET_COVERLET_SEQUENCE instead of COV001_INVALID_INPUT
    assert run_error.value.rule_id == "COV001_DOTNET_COVERLET_SEQUENCE"
    assert verify_error.value.rule_id == "COV001_DOTNET_COVERLET_SEQUENCE"


def test_should_mutate_exact_cov_sequence_rows_when_coverlet_sequence_control_runs(
    tmp_path: Path,
) -> None:
    # Given: the live COV-001 execution contract and its sequence_control.mutation_cases
    decision = _live_decision()
    execution = cast(dict[str, object], decision["execution"])
    cases = dict(coverage_dotnet_mutations._sequence_mutation_fixtures(execution))

    # When: the Coverlet sequence mutation fixtures and mutation control execute
    missing_ids = [
        cast(dict[str, object], row)["id"]
        for row in coverage_dotnet_mutations._coverlet_merge_commands(cases["missing"])
    ]
    reordered_ids = [
        cast(dict[str, object], row)["id"]
        for row in coverage_dotnet_mutations._coverlet_merge_commands(cases["reordered"])
    ]
    duplicated_rows = [
        cast(dict[str, object], row)
        for row in coverage_dotnet_mutations._coverlet_merge_commands(cases["duplicated_replaced"])
    ]
    invalid_merge_rows = [
        cast(dict[str, object], row)
        for row in coverage_dotnet_mutations._coverlet_merge_commands(cases["invalid_merge_chain"])
    ]
    educational_row = next(
        row for row in invalid_merge_rows if row["id"] == "dotnet_coverlet_educational_json"
    )
    verdict = coverage_dotnet_mutations.execute(
        _REPOSITORY_ROOT, "COV001_DOTNET_COVERLET_SEQUENCE", tmp_path
    )

    # Then: every case mutates the exact row specified in COV-001 and fires the sequence rule
    assert missing_ids == [
        "dotnet_coverlet_data_types_json",
        "dotnet_coverlet_educational_json",
        "dotnet_coverlet_optimized_json",
        "dotnet_coverlet_tensorpack_json",
    ]
    assert reordered_ids == [
        "dotnet_coverlet_data_types_json",
        "dotnet_coverlet_optimized_json",
        "dotnet_coverlet_educational_json",
        "dotnet_coverlet_random_number_generation_json",
        "dotnet_coverlet_tensorpack_json",
    ]
    assert [row["id"] for row in duplicated_rows] == [
        "dotnet_coverlet_data_types_json",
        "dotnet_coverlet_educational_json",
        "dotnet_coverlet_optimized_json",
        "dotnet_coverlet_random_number_generation_json",
        "dotnet_coverlet_optimized_json",
    ]
    assert duplicated_rows[4] == duplicated_rows[2]
    assert coverage_artifacts.DOTNET_MERGE_WITH not in cast(list[object], educational_row["argv"])
    assert verdict == "COV001_DOTNET_COVERLET_SEQUENCE"


@pytest.mark.parametrize(
    "mutation",
    [
        pytest.param("valid", id="live-cov-001"),
        pytest.param("missing-base-id", id="missing-base-id"),
        pytest.param("wrong-pointer", id="wrong-base-pointer"),
        pytest.param("missing-additional", id="missing-additional-id"),
        pytest.param("overlap", id="overlapping-additional-id"),
        pytest.param("missing-clean", id="missing-clean-control"),
    ],
)
def test_should_bind_dotnet_activation_registry_when_decision_denominator_is_checked(
    mutation: str,
) -> None:
    # Given: a copy of COV-001 with at most one mutation to the .NET control registry
    decision = copy.deepcopy(_live_decision())
    controls = decision["negative_controls"]
    activation = decision["denominator"]["csharp_dotnet"]["two_engine_profile"]["coverlet_merge"][
        "sequence_control"
    ]["activation_registry"]
    if mutation == "missing-base-id":
        controls["csharp_dotnet_required_ids"].pop()
    elif mutation == "wrong-pointer":
        activation["base_ids_pointer"] = "/negative_controls/other"
    elif mutation == "missing-additional":
        activation["additional_ids"] = []
    elif mutation == "overlap":
        activation["additional_ids"].append(controls["csharp_dotnet_required_ids"][0])
    elif mutation == "missing-clean":
        controls["csharp_dotnet_clean_environment_control"] = ""

    # When: require_decision_denominator validates the .NET activation_registry rule
    # Then: live COV-001 passes and every mismatch or missing ID refuses
    if mutation == "valid":
        coverage_dotnet_mutations.require_decision_denominator(decision)
    else:
        with pytest.raises(RegistryError, match=r"COV-001 \.NET mutation denominator differs"):
            coverage_dotnet_mutations.require_decision_denominator(decision)


@pytest.mark.parametrize(
    "extra_row",
    [
        pytest.param(
            {
                "activation_engine_id": "dotnet_optimized",
                "argv": ["dotnet", "build"],
                "expected_exit": 0,
                "id": "unexpected_prep",
                "phase": "before_integrity",
            },
            id="foreign-engine-row",
        ),
        pytest.param("not-an-object", id="non-object-row"),
    ],
)
def test_should_refuse_unexpected_preparation_rows_when_dotnet_commands_are_selected(
    extra_row: object,
) -> None:
    # Given: the live COV-001 execution contract with an extra preparation row appended
    execution = copy.deepcopy(_live_decision()["execution"])
    execution["dotnet_preparation_commands"].append(extra_row)

    # When: active_commands resolves the two-engine .NET command sequence
    # Then: unexpected preparation rows are refused rather than silently dropped
    with pytest.raises(coverage_artifacts.CoverageArtifactError):
        coverage_command_policy.active_commands(
            execution, ("dotnet_educational", "dotnet_optimized")
        )
