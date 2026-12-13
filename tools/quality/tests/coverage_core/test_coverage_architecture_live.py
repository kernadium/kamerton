"""Live architecture receipts bind registered layout bytes, not change-detector pins."""

import hashlib
import json
from pathlib import Path

import pytest
import rfc8785
from kamerton_quality.coverage_core import (
    coverage_architecture,
    coverage_gate,
    coverage_language_inputs,
)
from kamerton_quality.coverage_execution import coverage_execution
from kamerton_quality.coverage_rust import coverage_rust_input
from kamerton_quality.gate_registry import load_engine_ids

_REPOSITORY_ROOT = Path(__file__).resolve().parents[4]


def _write_non_dotnet_arch_repo(root: Path, designations: object) -> None:
    arch = json.loads((_REPOSITORY_ROOT / "spec/decisions/ARCH-001.json").read_bytes())
    normative = arch["normative_value"]
    if designations is None:
        normative.pop("architecture_conformance_artifacts", None)
    else:
        normative["architecture_conformance_artifacts"] = designations
    arch_path = root / "spec/decisions/ARCH-001.json"
    arch_path.parent.mkdir(parents=True, exist_ok=True)
    arch_path.write_bytes(rfc8785.dumps(arch))


def _stub_gate_inputs(monkeypatch: pytest.MonkeyPatch, engine_ids: tuple[str, ...]) -> None:
    decision = json.loads((_REPOSITORY_ROOT / "spec/decisions/COV-001.json").read_bytes())
    monkeypatch.setattr(coverage_gate, "load_coverage_decision", lambda _paths: decision)
    monkeypatch.setattr(coverage_gate, "load_engine_ids", lambda *_args, **_kwargs: engine_ids)
    monkeypatch.setattr(coverage_rust_input, "load_component_ids", lambda *_args: ())
    monkeypatch.setattr(coverage_gate, "build_census", lambda *_args: ((), ()))
    monkeypatch.setattr(coverage_gate, "sha256_file", lambda _path: "a" * 64)
    monkeypatch.setattr(
        coverage_gate,
        "_quality_collection_sha256",
        lambda _path: "a" * 64,
    )
    monkeypatch.setattr(
        coverage_gate,
        "_execution_context_fields",
        lambda *_args: {"test_execution_context_sha256": "a" * 64},
    )
    monkeypatch.setattr(
        coverage_language_inputs,
        "registered_input_fields",
        lambda *_args: {},
    )


def test_should_bind_active_arch_decision_when_registered_artifacts_are_resolved() -> None:
    # Given: The active decision independently names every registered layout projection.
    arch_bytes = (_REPOSITORY_ROOT / "spec/decisions/ARCH-001.json").read_bytes()
    document = json.loads(arch_bytes)
    declared = document["normative_value"]["architecture_conformance_artifacts"]
    assert declared
    expected = tuple(
        {
            "projection_id": row["projection_id"],
            "path": row["path"],
            "sha256": hashlib.sha256((_REPOSITORY_ROOT / row["path"]).read_bytes()).hexdigest(),
        }
        for row in sorted(declared, key=lambda row: (row["projection_id"], row["path"]))
    )
    engines = load_engine_ids(_REPOSITORY_ROOT / "spec/engines.json")
    # When: The actual resolver reads the current registered artifacts.
    binding = coverage_architecture.resolve_architecture_binding(_REPOSITORY_ROOT, engines)
    # Then: Every exact artifact and the complete set have independently derived hashes.
    assert binding == coverage_architecture.ArchitectureBinding(
        hashlib.sha256(arch_bytes).hexdigest(),
        expected,
        hashlib.sha256(rfc8785.dumps(list(expected))).hexdigest(),
    )
    coverage_architecture.validate_receipt_binding(
        binding.receipt_document(), binding.portable_fields()
    )


def test_should_refuse_prior_receipt_when_registered_layout_bytes_change(tmp_path: Path) -> None:
    # Given: An isolated copy of the real active descriptor and every designated artifact.
    arch_relative = Path("spec/decisions/ARCH-001.json")
    arch_bytes = (_REPOSITORY_ROOT / arch_relative).read_bytes()
    declared = json.loads(arch_bytes)["normative_value"]["architecture_conformance_artifacts"]
    for relative in (
        arch_relative,
        Path("spec/decisions/COV-001.json"),
        *(Path(row["path"]) for row in declared),
    ):
        target = tmp_path / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes((_REPOSITORY_ROOT / relative).read_bytes())
    engines = load_engine_ids(_REPOSITORY_ROOT / "spec/engines.json")
    previous = coverage_architecture.resolve_architecture_binding(tmp_path, engines)
    mojo = next(row for row in declared if row["projection_id"] == "mojo")
    layout = tmp_path / mojo["path"]
    layout.write_bytes(layout.read_bytes() + b"\n")
    # When: Bytes change even though the parsed JSON meaning is unchanged.
    current = coverage_architecture.resolve_architecture_binding(tmp_path, engines)
    assert previous is not None and current is not None
    assert previous.artifact_set_sha256 != current.artifact_set_sha256
    # Then: The previous receipt cannot authenticate the newly observed artifact set.
    with pytest.raises(
        coverage_architecture.ArchitectureArtifactSetDriftError,
        match="COV001_ARCH_ARTIFACT_SET_DRIFT",
    ):
        coverage_architecture.validate_receipt_binding(
            previous.receipt_document(), current.portable_fields()
        )


def test_should_read_layout_final_path_from_cov_decision_when_dotnet_is_registered(
    tmp_path: Path,
) -> None:
    # Given: COV-001 pointing layout_final_path to a custom layout file path
    cov = json.loads((_REPOSITORY_ROOT / "spec/decisions/COV-001.json").read_bytes())
    custom_path = "spec/custom-dotnet-layout.json"
    cov["denominator"]["csharp_dotnet"]["two_engine_profile"]["activation"]["layout_final_path"] = (
        custom_path
    )
    (tmp_path / "spec/decisions").mkdir(parents=True)
    (tmp_path / "spec/decisions/COV-001.json").write_bytes(rfc8785.dumps(cov))
    _write_non_dotnet_arch_repo(
        tmp_path,
        [{"path": custom_path, "projection_id": "csharp_dotnet"}],
    )
    layout_bytes = (_REPOSITORY_ROOT / "spec/dotnet-package-layout.json").read_bytes()

    # When: the custom path is absent, then populated with the valid layout document
    with pytest.raises(coverage_architecture.ArchitectureArtifactSetDriftError) as missing:
        coverage_architecture.resolve_architecture_binding(
            tmp_path, ("dotnet_educational", "dotnet_optimized")
        )
    (tmp_path / custom_path).write_bytes(layout_bytes)
    binding = coverage_architecture.resolve_architecture_binding(
        tmp_path, ("dotnet_educational", "dotnet_optimized")
    )

    # Then: COV-001 layout_final_path governs layout validation instead of a hard-coded path
    assert missing.value.rule_id == "COV001_ARCH_ARTIFACT_SET_DRIFT"
    assert binding.artifacts[0]["path"] == custom_path


@pytest.mark.parametrize(
    "designations",
    [
        pytest.param(None, id="absent"),
        pytest.param([], id="empty"),
    ],
)
def test_should_fail_at_gate_and_execution_when_non_dotnet_arch_designation_is_invalid(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, designations: object
) -> None:
    # Given: a non-empty registry with only non-.NET engines and missing/malformed ARCH designation
    _write_non_dotnet_arch_repo(tmp_path, designations)
    _stub_gate_inputs(monkeypatch, ("rust_educational",))
    decision = json.loads((_REPOSITORY_ROOT / "spec/decisions/COV-001.json").read_bytes())
    monkeypatch.setattr(coverage_execution, "load_coverage_decision", lambda _paths: decision)
    monkeypatch.setattr(coverage_execution, "load_engine_ids", lambda _path: ("rust_educational",))
    monkeypatch.setattr(coverage_execution, "_base_environment", lambda _exec: {})

    # When: both coverage_gate.coverage_input and coverage_execution._prepare_environment run
    with pytest.raises(coverage_gate.CoverageError) as gate_error:
        coverage_gate.coverage_input(tmp_path, coverage_execution.default_coverage_paths(tmp_path))
    with pytest.raises(coverage_gate.CoverageError) as exec_error:
        coverage_execution._prepare_environment(tmp_path, runner_environment={})

    # Then: both entry points reject missing/malformed designation without requiring .NET
    assert gate_error.value.rule_id == "COV001_ARCH_ARTIFACT_DESIGNATION_INVALID"
    assert exec_error.value.rule_id == "COV001_ARCH_ARTIFACT_DESIGNATION_INVALID"


def test_should_bind_arch_at_gate_and_execution_when_only_non_dotnet_engines_are_registered(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: a non-empty non-.NET engine registry and valid ARCH designation for Rust
    _write_non_dotnet_arch_repo(
        tmp_path,
        [{"path": "spec/rust-layout.json", "projection_id": "rust"}],
    )
    (tmp_path / "spec/rust-layout.json").write_bytes(b'{"projection":"rust"}')
    _stub_gate_inputs(monkeypatch, ("rust_educational",))
    decision = json.loads((_REPOSITORY_ROOT / "spec/decisions/COV-001.json").read_bytes())
    monkeypatch.setattr(coverage_execution, "load_coverage_decision", lambda _paths: decision)
    monkeypatch.setattr(coverage_execution, "load_engine_ids", lambda _path: ("rust_educational",))
    monkeypatch.setattr(coverage_execution, "_base_environment", lambda _exec: {})

    # When: coverage_input and _prepare_environment resolve the non-.NET engine registry
    _sha, digests, _prod, _tests = coverage_gate.coverage_input(
        tmp_path, coverage_execution.default_coverage_paths(tmp_path)
    )
    state, _commands = coverage_execution._prepare_environment(tmp_path, runner_environment={})

    # Then: ARCH-001 is unconditionally bound at both gate and execution levels
    assert state.architecture_binding is not None
    assert digests["active_arch_001_sha256"] == state.architecture_binding.active_arch_001_sha256
    assert (
        digests["architecture_conformance_artifact_set_sha256"]
        == state.architecture_binding.artifact_set_sha256
    )


@pytest.mark.parametrize(
    "engine_ids",
    [
        pytest.param(("dotnet_educational",), id="educational-only"),
        pytest.param(("dotnet_optimized",), id="optimized-only"),
    ],
)
def test_should_refuse_single_dotnet_engine_when_gate_checks_registry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, engine_ids: tuple[str, ...]
) -> None:
    # Given: a coverage gate invocation whose registry contains only one .NET engine
    _stub_gate_inputs(monkeypatch, engine_ids)

    # When: coverage_input validates the engine registry
    with pytest.raises(coverage_gate.CoverageError) as caught:
        coverage_gate.coverage_input(tmp_path, coverage_execution.default_coverage_paths(tmp_path))

    # Then: the shared .NET pair helper surfaces COV001_DOTNET_COVERLET_SEQUENCE
    assert caught.value.rule_id == "COV001_DOTNET_COVERLET_SEQUENCE"
