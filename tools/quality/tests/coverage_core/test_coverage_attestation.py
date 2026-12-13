"""Build receipts reject missing inputs and an unpinned SDK."""

from __future__ import annotations

from pathlib import Path
from typing import cast

import pytest
from kamerton_quality.coverage_dotnet import coverage_dotnet_build, coverage_dotnet_receipt

_REPOSITORY_ROOT = Path(__file__).resolve().parents[4]
_EXPECTED_RESTORE_COUNT = 85
_EXPECTED_ARTIFACT_COUNT = 34


def test_should_reject_preview_sdk_when_receipt_is_validated() -> None:
    # Given: a build receipt reporting an unpinned SDK.
    receipt = _receipt()
    runtime = cast(dict[str, object], receipt["runtime"])
    runtime["dotnet_version"] = "11.0.100-preview.6.26359.118"
    runtime["netcore_sdk_version"] = runtime["dotnet_version"]
    artifacts = cast(list[dict[str, object]], receipt["artifacts"])
    # When: the build receipt validator inspects the runtime fields.
    # Then: the pinned SDK requirement rejects the preview SDK.
    with pytest.raises(coverage_dotnet_build.DotnetBuildError) as caught:
        coverage_dotnet_build.validate_receipt(
            receipt,
            cast(str, receipt["prebuild_input_sha256"]),
            artifacts,
        )
    assert caught.value.rule_id == "COV001_DOTNET_BUILD_SKIPPED"


def _artifacts() -> list[dict[str, object]]:
    return [
        {"byte_count": 1, "path": path.as_posix(), "sha256": f"{ordinal:064x}"}
        for ordinal, path in enumerate(coverage_dotnet_build.consumed_paths(Path()), start=1)
    ]


def test_should_order_consumed_artifacts_when_inventory_is_resolved() -> None:
    # Given: the complete registered .NET build-input inventory
    # When: the registered consumed paths are resolved
    paths = coverage_dotnet_build.consumed_paths(Path())

    # Then: the inventory is ordered by portable path
    assert paths == tuple(sorted(paths, key=lambda path: path.as_posix()))


def _receipt() -> dict[str, object]:
    commands = [
        {"argv": ["dotnet", "restore"]},
        {"argv": ["dotnet", "build"]},
    ]
    return dict(
        coverage_dotnet_receipt.build_v1(
            coverage_dotnet_receipt.BuildReceiptInputs(
                "a" * 64,
                commands,
                (0, 0),
                _artifacts(),
                len(coverage_dotnet_build.project_names()) * 5,
                coverage_dotnet_build.RUNTIME_ATTESTATION_FIXTURE,
                {"byte_count": 4, "path": "/trusted/dotnet", "sha256": "b" * 64},
            )
        )
    )


def test_should_validate_family_receipt_when_all_seventeen_projects_are_bound() -> None:
    # Given: the live OptimizerSupport family with its full forced-restore/build profile.
    receipt = _receipt()
    artifacts = _artifacts()
    # When: validation checks the registered paths, counts and runtime.
    coverage_dotnet_build.validate_receipt(receipt, "a" * 64, artifacts)
    # Then: smaller profile shapes have not reduced the active denominator.
    assert receipt["restore_generated_file_count"] == _EXPECTED_RESTORE_COUNT
    assert len(artifacts) == _EXPECTED_ARTIFACT_COUNT


@pytest.mark.parametrize(
    "mutation",
    ("restore-count", "artifact-count", "artifact-path"),
    ids=("restore-count", "artifact-count", "artifact-path"),
)
def test_should_reject_family_receipt_when_seventeen_project_profile_differs(
    mutation: str,
) -> None:
    # Given: a receipt with exactly one independently altered roster fact.
    receipt = _receipt()
    artifacts = _artifacts()
    if mutation == "restore-count":
        receipt["restore_generated_file_count"] = 80
    elif mutation == "artifact-count":
        receipt["artifacts"] = artifacts[:-2]
    else:
        receipt["artifacts"] = [
            {
                **artifacts[0],
                "path": "build/dotnet/bin/Unregistered/Release/net11.0/Unregistered.dll",
            },
            *artifacts[1:],
        ]
    # When: the receipt validator consumes the altered receipt.
    # Then: a mismatched seventeen-project receipt is rejected.
    with pytest.raises(
        coverage_dotnet_build.DotnetBuildError, match=r"normalized \.NET build receipt differs"
    ):
        coverage_dotnet_build.validate_receipt(receipt, "a" * 64, artifacts)


def test_should_reject_sixteen_project_receipt_when_authenticated_receipt_is_validated() -> None:
    # Given: a receipt built with only sixteen of the seventeen registered .NET projects.
    sixteen_projects = tuple(
        project
        for project in coverage_dotnet_build.project_names()
        if project != "Kamerton.OptimizerSupport"
    )
    artifacts = [
        {
            "byte_count": 1,
            "path": f"build/dotnet/bin/{project}/Release/net11.0/{project}{suffix}",
            "sha256": f"{ordinal:064x}",
        }
        for ordinal, (project, suffix) in enumerate(
            ((project, suffix) for project in sixteen_projects for suffix in (".dll", ".pdb")),
            start=1,
        )
    ]
    receipt = dict(
        coverage_dotnet_receipt.build_v1(
            coverage_dotnet_receipt.BuildReceiptInputs(
                "a" * 64,
                [{"argv": ["dotnet", "restore"]}, {"argv": ["dotnet", "build"]}],
                (0, 0),
                artifacts,
                len(sixteen_projects) * 5,
                coverage_dotnet_build.RUNTIME_ATTESTATION_FIXTURE,
                {"byte_count": 4, "path": "/trusted/dotnet", "sha256": "b" * 64},
            )
        )
    )
    # When: authenticated receipt validation checks the shorter project roster.
    # Then: only the seventeen-project roster is admitted.
    with pytest.raises(
        coverage_dotnet_build.DotnetBuildError, match=r"normalized \.NET build receipt differs"
    ):
        coverage_dotnet_build.validate_authenticated_receipt(
            receipt,
            "a" * 64,
            artifacts,
            coverage_dotnet_build.RUNTIME_REQUIREMENTS,
        )


def test_should_omit_distribution_identity_when_v1_contract_is_loaded() -> None:
    # Given: the coverage decision and a generated V1 receipt
    decision = (_REPOSITORY_ROOT / "spec/decisions/COV-001.json").read_bytes()
    receipt = _receipt()
    runtime = receipt["runtime"]
    assert isinstance(runtime, dict)

    # When: the receipt schema is read
    schema = receipt["schema"]

    # Then: the contract omits distribution-specific identity
    assert schema == coverage_dotnet_receipt.V1_SCHEMA
    assert "ci_image" not in runtime
    assert b"ci_image" not in decision
    assert b"ubuntu" not in decision.lower()


def test_should_project_only_local_member_when_v1_receipt_is_portable() -> None:
    # Given: a valid V1 receipt with canonical content and consumed paths
    receipt = _receipt()
    content = coverage_dotnet_receipt.canonical(receipt)
    paths = [path.as_posix() for path in coverage_dotnet_build.consumed_paths(Path())]

    # When: the receipt is validated and projected for portable and local use
    coverage_dotnet_receipt.validate(
        coverage_dotnet_receipt.ReceiptExpectation(
            receipt,
            "a" * 64,
            _artifacts(),
            paths,
            coverage_dotnet_build.RUNTIME_REQUIREMENTS,
        ),
    )
    portable = coverage_dotnet_receipt.portable(receipt)
    local = coverage_dotnet_receipt.full_local_attestation(receipt, content)

    # Then: only the local attestation retains machine-specific fields
    assert "local" not in portable
    assert portable["schema"] == coverage_dotnet_receipt.V1_SCHEMA
    assert local == {
        "byte_count": len(content),
        "local": receipt["local"],
        "sha256": coverage_dotnet_receipt.sha256(content),
    }


def test_should_reject_four_project_receipt_when_single_engine_profile_is_incomplete() -> None:
    # Given: a single-engine four-project (20 restore files, 8 Release artifacts) build receipt
    four_projects = (
        "Kamerton.Contracts",
        "Kamerton.Educational",
        "Kamerton.Educational.Runner",
        "Kamerton.Educational.Tests",
    )
    paths = sorted(
        f"build/dotnet/bin/Kamerton.Educational.Tests/Release/net11.0/{project}{suffix}"
        for project in four_projects
        for suffix in (".dll", ".pdb")
    )
    artifacts = [
        {"byte_count": 1, "path": path, "sha256": f"{ordinal:064x}"}
        for ordinal, path in enumerate(paths, start=1)
    ]
    receipt = dict(
        coverage_dotnet_receipt.build_v1(
            coverage_dotnet_receipt.BuildReceiptInputs(
                "a" * 64,
                [{"argv": ["dotnet", "restore"]}, {"argv": ["dotnet", "build"]}],
                (0, 0),
                artifacts,
                20,
                coverage_dotnet_build.RUNTIME_ATTESTATION_FIXTURE,
                {"byte_count": 4, "path": "/trusted/dotnet", "sha256": "b" * 64},
            )
        )
    )

    # When: the receipt validator inspects the incomplete single-engine profile
    with pytest.raises(
        coverage_dotnet_receipt.ReceiptError, match=r"normalized \.NET build receipt differs"
    ):
        # Then: only the seventeen-project (85, 34) profile is admitted
        coverage_dotnet_receipt.validate(
            coverage_dotnet_receipt.ReceiptExpectation(
                receipt,
                "a" * 64,
                artifacts,
                paths,
                coverage_dotnet_build.RUNTIME_REQUIREMENTS,
            ),
        )
