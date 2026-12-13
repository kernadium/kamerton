"""Required architecture-conformance binding and receipt controls."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from kamerton_quality.coverage_core import coverage_architecture, coverage_artifacts
from kamerton_quality.coverage_core.coverage_gate import CoverageError
from kamerton_quality.coverage_dotnet import coverage_dotnet_receipt
from kamerton_quality.coverage_evidence import coverage_observations
from kamerton_quality.coverage_execution import coverage_execution

_REPOSITORY_ROOT = Path(__file__).resolve().parents[4]
_ABSENT = object()


def _copy_cov_decision(root: Path) -> None:
    target = root / "spec/decisions/COV-001.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes((_REPOSITORY_ROOT / "spec/decisions/COV-001.json").read_bytes())


def _write_architecture_fixture(
    root: Path,
    designations: object = _ABSENT,
    *,
    revision: int = 2,
) -> bytes:
    _copy_cov_decision(root)
    document = json.loads((_REPOSITORY_ROOT / "spec/decisions/ARCH-001.json").read_bytes())
    document["revision"] = revision
    normative = document["normative_value"]
    assert isinstance(normative, dict)
    if designations is _ABSENT:
        normative.pop("architecture_conformance_artifacts", None)
    else:
        normative["architecture_conformance_artifacts"] = designations
    path = root / "spec/decisions/ARCH-001.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    content = coverage_dotnet_receipt.canonical(document)
    path.write_bytes(content)
    return content


def _execution_fixture(
    root: Path,
) -> tuple[
    Path,
    tuple[dict[str, object], ...],
    bytes,
    bytes,
    coverage_architecture.ArchitectureBinding,
]:
    row = {"path": "spec/layout.json", "projection_id": "csharp_dotnet", "sha256": "c" * 64}
    set_digest = coverage_artifacts.sha256_bytes(coverage_dotnet_receipt.canonical([row]))
    binding = coverage_architecture.ArchitectureBinding("b" * 64, (row,), set_digest)
    python_bytes, dotnet_bytes = b'{"python":true}', b'{"dotnet":true}'
    raw = {
        "dotnet": coverage_artifacts.binding_for_bytes("dotnet", dotnet_bytes),
        "python": coverage_artifacts.binding_for_bytes("python", python_bytes),
    }
    commands: tuple[dict[str, object], ...] = (
        {"argv": ["collect"], "expected_exit": 0, "id": "collect"},
        {"argv": ["verify"], "expected_exit": 0, "id": "verify"},
    )
    receipt = coverage_execution.execution_receipt(
        "a" * 64,
        ({"argv": ["collect"], "id": "collect", "observed_exit": 0},),
        raw,
        coverage_artifacts.DOTNET_LIFECYCLE_VERDICTS,
        binding,
    )
    path = root / "execution.json"
    path.write_bytes(coverage_dotnet_receipt.canonical(receipt))
    return path, commands, python_bytes, dotnet_bytes, binding


@pytest.mark.parametrize(
    ("content", "reason"),
    [
        pytest.param(b"\xff", "active COV-001 is invalid", id="invalid-utf8"),
        pytest.param(b"[]", "active COV-001 is invalid", id="not-an-object"),
        pytest.param(b"{}", "layout_final_path is invalid", id="missing-layout"),
    ],
)
def test_should_refuse_invalid_coverage_layout_when_binding_architecture(
    tmp_path: Path, content: bytes, reason: str
) -> None:
    # Given: the active coverage decision cannot designate a layout.
    _write_architecture_fixture(
        tmp_path, [{"projection_id": "csharp_dotnet", "path": "spec/layout.json"}]
    )
    (tmp_path / "spec/decisions/COV-001.json").write_bytes(content)
    # When: a registered engine requests its architecture binding.
    with pytest.raises(
        coverage_architecture.ArchitectureArtifactSetDriftError, match=reason
    ) as err:
        coverage_architecture.resolve_architecture_binding(tmp_path, ("dotnet_educational",))
    # Then: the refusal names the architecture artifact rule.
    assert err.value.rule_id == "COV001_ARCH_ARTIFACT_SET_DRIFT"


def test_should_reject_optimized_layout_when_optimized_engine_is_absent(tmp_path: Path) -> None:
    # Given: the exact two-engine .NET layout without the optimized engine registration
    _copy_cov_decision(tmp_path)
    decision = _REPOSITORY_ROOT / "spec/decisions/ARCH-001.json"
    layout = _REPOSITORY_ROOT / "spec/dotnet-package-layout.json"
    decision_target = tmp_path / "spec/decisions/ARCH-001.json"
    decision_target.parent.mkdir(parents=True, exist_ok=True)
    decision_target.write_bytes(decision.read_bytes())
    layout_target = tmp_path / "spec/dotnet-package-layout.json"
    layout_target.write_bytes(layout.read_bytes())

    # When: the architecture binding resolves the educational engine alone
    with pytest.raises(coverage_architecture.ArchitectureArtifactSetDriftError) as caught:
        coverage_architecture.resolve_architecture_binding(tmp_path, ("dotnet_educational",))

    # Then: the half-activated layout is rejected under the stable artifact-set rule
    assert caught.value.rule_id == "COV001_ARCH_ARTIFACT_SET_DRIFT"


def test_should_reject_flat_layout_when_optimized_engine_is_registered(tmp_path: Path) -> None:
    # Given: both .NET engines registered against a layout that fails two-engine validation
    _copy_cov_decision(tmp_path)
    decision = _REPOSITORY_ROOT / "spec/decisions/ARCH-001.json"
    decision_target = tmp_path / "spec/decisions/ARCH-001.json"
    decision_target.parent.mkdir(parents=True, exist_ok=True)
    decision_target.write_bytes(decision.read_bytes())
    (tmp_path / "spec/dotnet-package-layout.json").write_bytes(b"flat-layout")

    # When: the architecture binding resolves the registered optimized engine
    with pytest.raises(coverage_architecture.ArchitectureArtifactSetDriftError) as caught:
        coverage_architecture.resolve_architecture_binding(
            tmp_path,
            ("dotnet_educational", "dotnet_optimized"),
        )

    # Then: the other half-activation is rejected under the same stable rule
    assert caught.value.rule_id == "COV001_ARCH_ARTIFACT_SET_DRIFT"


def test_should_reject_absent_designation_when_dotnet_engine_is_active(
    tmp_path: Path,
) -> None:
    # Given: an active ARCH decision with no artifact-designation key and a valid .NET layout
    _write_architecture_fixture(tmp_path, revision=37)
    layout = _REPOSITORY_ROOT / "spec/dotnet-package-layout.json"
    (tmp_path / "spec/dotnet-package-layout.json").write_bytes(layout.read_bytes())

    # When: the architecture binding is resolved for active .NET engines
    with pytest.raises(
        coverage_architecture.ArchitectureDesignationError,
        match="COV001_ARCH_ARTIFACT_DESIGNATION_INVALID",
    ):
        # Then: absent designation hard-fails with no singleton fallback
        coverage_architecture.resolve_architecture_binding(
            tmp_path, ("dotnet_educational", "dotnet_optimized")
        )


def test_should_reject_absent_designation_when_only_non_dotnet_engines_are_active(
    tmp_path: Path,
) -> None:
    # Given: an active ARCH decision with no designation key and no .NET engine
    _write_architecture_fixture(tmp_path)

    # When: a non-.NET active engine set resolves architecture-conformance binding
    with pytest.raises(
        coverage_architecture.ArchitectureDesignationError,
        match="COV001_ARCH_ARTIFACT_DESIGNATION_INVALID",
    ):
        # Then: absent designation hard-fails rather than returning None
        coverage_architecture.resolve_architecture_binding(tmp_path, ("rust_educational",))


def test_should_follow_designated_artifacts_when_nonempty_rows_are_declared(
    tmp_path: Path,
) -> None:
    # Given: both registered projections designated out of canonical order
    arch_bytes = _write_architecture_fixture(
        tmp_path,
        [
            {"path": "spec/rust-layout.json", "projection_id": "rust"},
            {"path": "spec/dotnet-layout.json", "projection_id": "csharp_dotnet"},
        ],
    )
    (tmp_path / "spec/dotnet-layout.json").write_bytes(b"dotnet")
    (tmp_path / "spec/rust-layout.json").write_bytes(b"rust")

    # When: the protected designation rows are resolved
    binding = coverage_architecture.resolve_architecture_binding(
        tmp_path, ("dotnet_educational", "rust_educational")
    )

    # Then: exact regular-file identities are retained in canonical row order
    expected_rows = (
        {
            "path": "spec/dotnet-layout.json",
            "projection_id": "csharp_dotnet",
            "sha256": "91c5d8faaa8d607846ac222dbfb48be6ad3916e2da204717af39273829eb748c",
        },
        {
            "path": "spec/rust-layout.json",
            "projection_id": "rust",
            "sha256": "521fe5c9ece1aa1f8b66228171598263574aefc6fa4ba06a61747ec81ee9f5a3",
        },
    )
    assert binding == coverage_architecture.ArchitectureBinding(
        coverage_artifacts.sha256_bytes(arch_bytes),
        expected_rows,
        "a31d56dff0a41af1183d2ef3bdb89fe509812d845048cc635781fdb814a976bb",
    )


@pytest.mark.parametrize(
    "mutation",
    (
        pytest.param("omitted", id="omitted"),
        pytest.param("reordered", id="reordered"),
        pytest.param("changed", id="changed"),
    ),
)
def test_should_reject_receipt_when_designated_artifact_set_drifts(mutation: str) -> None:
    # Given: a two-artifact binding and a receipt whose protected rows drift
    rows = [
        {"path": "spec/dotnet.json", "projection_id": "csharp_dotnet", "sha256": "a" * 64},
        {"path": "spec/rust.json", "projection_id": "rust", "sha256": "b" * 64},
    ]
    set_digest = coverage_artifacts.sha256_bytes(coverage_dotnet_receipt.canonical(rows))
    binding = coverage_architecture.ArchitectureBinding("c" * 64, tuple(rows), set_digest)
    receipt = dict(binding.receipt_document())
    if mutation == "omitted":
        receipt["artifacts"] = rows[:1]
    elif mutation == "reordered":
        receipt["artifacts"] = list(reversed(rows))
    else:
        receipt["artifacts"] = [{**rows[0], "sha256": "d" * 64}, rows[1]]

    # When: the receipt is compared with its run-start portable binding
    with pytest.raises(
        coverage_architecture.ArchitectureArtifactSetDriftError,
    ) as caught:
        coverage_architecture.validate_receipt_binding(receipt, binding.portable_fields())

    # Then: omitted, reordered, and changed rows have one stable firing identity
    assert caught.value.rule_id == "COV001_ARCH_ARTIFACT_SET_DRIFT"


@pytest.mark.parametrize(
    "designations",
    (
        pytest.param([], id="empty"),
        pytest.param(None, id="null"),
        pytest.param("spec/layout.json", id="scalar"),
        pytest.param({}, id="object"),
        pytest.param([{"projection_id": "csharp_dotnet"}], id="missing-field"),
        pytest.param([{"path": "spec/layout.json", "projection_id": "CSharp"}], id="identifier"),
        pytest.param(
            [{"extra": True, "path": "spec/layout.json", "projection_id": "csharp_dotnet"}],
            id="unknown-field",
        ),
        pytest.param(
            [
                {"path": "spec/layout.json", "projection_id": "csharp_dotnet"},
                {"path": "spec/layout.json", "projection_id": "csharp_dotnet"},
            ],
            id="duplicate",
        ),
        pytest.param(
            [{"path": "../layout.json", "projection_id": "csharp_dotnet"}], id="unsafe-path"
        ),
        pytest.param(
            [{"path": "spec/missing.json", "projection_id": "csharp_dotnet"}],
            id="missing-file",
        ),
    ),
)
def test_should_reject_designation_when_artifact_rows_are_empty_or_malformed(
    tmp_path: Path,
    designations: object,
) -> None:
    # Given: an ARCH decision with one invalid present designation form
    _write_architecture_fixture(tmp_path, designations)

    # When: the active architecture binding is resolved
    with pytest.raises(
        coverage_architecture.ArchitectureDesignationError,
        match="COV001_ARCH_ARTIFACT_DESIGNATION_INVALID",
    ):
        # Then: present invalid data fails instead of falling back or following zero rows
        coverage_architecture.resolve_architecture_binding(tmp_path, ("dotnet_educational",))


def test_should_reject_malformed_designation_when_no_engines_are_active(
    tmp_path: Path,
) -> None:
    # Given: a present empty designation and an empty engine registry
    _write_architecture_fixture(tmp_path, [])

    # When: State C is inspected before any engine-specific early return
    with pytest.raises(
        coverage_architecture.ArchitectureDesignationError,
        match="COV001_ARCH_ARTIFACT_DESIGNATION_INVALID",
    ):
        # Then: malformed protected data cannot hide behind an empty denominator
        coverage_architecture.resolve_architecture_binding(tmp_path, ())


def test_should_reject_designation_when_artifact_path_is_shared_by_projections(
    tmp_path: Path,
) -> None:
    # Given: both active projections designating the same physical path
    _write_architecture_fixture(
        tmp_path,
        [
            {"path": "spec/shared-layout.json", "projection_id": "csharp_dotnet"},
            {"path": "spec/shared-layout.json", "projection_id": "rust"},
        ],
    )

    # When: State B validates global path ownership
    with pytest.raises(
        coverage_architecture.ArchitectureDesignationError,
        match="COV001_ARCH_ARTIFACT_DESIGNATION_INVALID",
    ):
        # Then: one path cannot masquerade as two projection-owned rows
        coverage_architecture.resolve_architecture_binding(
            tmp_path, ("dotnet_educational", "rust_educational")
        )


def test_should_reject_designation_when_projection_has_multiple_artifacts(
    tmp_path: Path,
) -> None:
    # Given: one active projection is assigned two different physical paths
    _write_architecture_fixture(
        tmp_path,
        [
            {"path": "spec/layout-a.json", "projection_id": "csharp_dotnet"},
            {"path": "spec/layout-b.json", "projection_id": "csharp_dotnet"},
        ],
    )

    # When: State B validates projection ownership
    with pytest.raises(
        coverage_architecture.ArchitectureDesignationError,
        match="COV001_ARCH_ARTIFACT_DESIGNATION_INVALID",
    ):
        # Then: set equality cannot collapse a duplicate projection identity
        coverage_architecture.resolve_architecture_binding(tmp_path, ("dotnet_educational",))


def test_should_bind_mojo_projection_when_explicit_descriptor_is_supplied(tmp_path: Path) -> None:
    # Given: synthetic declaration bytes for exactly the prospective Mojo projection
    path = tmp_path / "spec/mojo-package-layout.json"
    path.parent.mkdir(parents=True)
    content = b'{"synthetic":true}'
    path.write_bytes(content)
    arch = _write_architecture_fixture(
        tmp_path,
        [{"path": "spec/mojo-package-layout.json", "projection_id": "mojo"}],
    )

    # When: the existing resolver binds the supplied projection and actual fixture bytes
    binding = coverage_architecture.resolve_architecture_binding(tmp_path, ("mojo",))

    # Then: only this fixture artifact is authenticated, never actual engine registration
    assert binding is not None
    assert binding.active_arch_001_sha256 == coverage_artifacts.sha256_bytes(arch)
    assert binding.artifacts == (
        {
            "path": "spec/mojo-package-layout.json",
            "projection_id": "mojo",
            "sha256": coverage_artifacts.sha256_bytes(content),
        },
    )


@pytest.mark.parametrize(
    "engine_ids",
    [
        pytest.param(("dotnet_educational", "rust_educational"), id="dotnet-omitted"),
        pytest.param(("mojo", "rust_educational"), id="mojo-omitted"),
    ],
)
def test_should_reject_designation_when_active_projection_is_omitted(
    tmp_path: Path, engine_ids: tuple[str, ...]
) -> None:
    # Given: a designation set omitting one active projection
    _write_architecture_fixture(
        tmp_path,
        [{"path": "spec/rust-layout.json", "projection_id": "rust"}],
    )

    # When: State B compares designated and registered projection denominators
    with pytest.raises(
        coverage_architecture.ArchitectureDesignationError,
        match="COV001_ARCH_ARTIFACT_DESIGNATION_INVALID",
    ):
        # Then: a grammatically valid partial projection set is still refused
        coverage_architecture.resolve_architecture_binding(tmp_path, engine_ids)


def _dotnet_digests(binding: coverage_architecture.ArchitectureBinding) -> dict[str, object]:
    return {
        **binding.portable_fields(),
        "dotnet_consumed_artifacts": [
            {"path": f"artifact-{index}.dll"}
            for index in range(coverage_artifacts.DOTNET_ARTIFACT_COUNT)
        ],
    }


def test_should_bind_architecture_and_raw_reports_when_execution_receipt_is_built(
    tmp_path: Path,
) -> None:
    # Given: an execution receipt bound to architecture and raw coverage reports
    path, commands, python_bytes, dotnet_bytes, binding = _execution_fixture(tmp_path)

    # When: the execution observations are loaded against expected evidence
    loaded, observations = coverage_observations.load_execution_observations(
        path,
        "a" * 64,
        commands,
        python_bytes,
        coverage_observations.SupplementalExecutionEvidence(_dotnet_digests(binding), dotnet_bytes),
    )

    # Then: the receipt and its sole completed observation are recovered
    assert loaded["architecture_conformance"] == {
        "active_arch_001_sha256": "b" * 64,
        "artifacts": [
            {
                "path": "spec/layout.json",
                "projection_id": "csharp_dotnet",
                "sha256": "c" * 64,
            }
        ],
        "artifact_set_sha256": ("ca564b84676f4857e4a52f6ba3979671fd4da35f6b99a4c7f1ddac5f7b7b5ed5"),
    }
    assert len(observations) == 1


def test_should_reject_dotnet_observation_when_consumed_artifacts_are_absent(
    tmp_path: Path,
) -> None:
    # Given: a valid .NET execution receipt whose input digests omit dotnet_consumed_artifacts
    path, commands, python_bytes, dotnet_bytes, binding = _execution_fixture(tmp_path)

    # When: observation validation inspects the .NET evidence without consumed artifact bindings
    with pytest.raises(CoverageError, match=r"\.NET artifacts differ") as caught:
        coverage_observations.load_execution_observations(
            path,
            "a" * 64,
            commands,
            python_bytes,
            coverage_observations.SupplementalExecutionEvidence(
                binding.portable_fields(), dotnet_bytes
            ),
        )

    # Then: absent dotnet_consumed_artifacts fails closed instead of skipping the count check
    assert caught.value.rule_id == "COV001_STALE_INTEGRITY_RECEIPT"


def test_should_preserve_artifact_set_rule_when_execution_receipt_drifts(
    tmp_path: Path,
) -> None:
    # Given: a valid execution receipt whose architecture row is then omitted
    path, commands, python_bytes, dotnet_bytes, binding = _execution_fixture(tmp_path)
    receipt = json.loads(path.read_bytes())
    architecture = receipt["architecture_conformance"]
    assert isinstance(architecture, dict)
    architecture["artifacts"] = []
    path.write_bytes(coverage_dotnet_receipt.canonical(receipt))

    # When: retained observation validation reaches the architecture binding
    with pytest.raises(CoverageError) as caught:
        coverage_observations.load_execution_observations(
            path,
            "a" * 64,
            commands,
            python_bytes,
            coverage_observations.SupplementalExecutionEvidence(
                _dotnet_digests(binding), dotnet_bytes
            ),
        )

    # Then: the architecture rule is not laundered into a generic stale-receipt ID
    assert caught.value.rule_id == "COV001_ARCH_ARTIFACT_SET_DRIFT"


def test_should_validate_architecture_receipt_when_only_non_dotnet_engines_are_bound(
    tmp_path: Path,
) -> None:
    # Given: a non-.NET execution receipt bound to ARCH-001 digests for a Rust layout
    row = {"path": "spec/rust-layout.json", "projection_id": "rust", "sha256": "c" * 64}
    set_digest = coverage_artifacts.sha256_bytes(coverage_dotnet_receipt.canonical([row]))
    binding = coverage_architecture.ArchitectureBinding("b" * 64, (row,), set_digest)
    python_bytes = b'{"python":true}'
    commands: tuple[dict[str, object], ...] = (
        {"argv": ["collect"], "expected_exit": 0, "id": "collect"},
        {"argv": ["verify"], "expected_exit": 0, "id": "verify"},
    )
    receipt = coverage_execution.execution_receipt(
        "a" * 64,
        ({"argv": ["collect"], "id": "collect", "observed_exit": 0},),
        coverage_artifacts.binding_for_bytes("python", python_bytes),
        None,
        binding,
    )
    path = tmp_path / "execution.json"
    path.write_bytes(coverage_dotnet_receipt.canonical(receipt))

    # When: execution observations are validated with ARCH digests and no .NET raw report
    loaded, observations = coverage_observations.load_execution_observations(
        path,
        "a" * 64,
        commands,
        python_bytes,
        coverage_observations.SupplementalExecutionEvidence(binding.portable_fields()),
    )

    # Then: architecture conformance is validated and preserved without .NET activation
    assert loaded["architecture_conformance"] == binding.receipt_document()
    assert len(observations) == 1
