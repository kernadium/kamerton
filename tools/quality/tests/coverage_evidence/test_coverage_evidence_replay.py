"""Replay and .NET-retention tests for fail-closed coverage evidence."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
from kamerton_quality.coverage_core import coverage_artifacts, coverage_source
from kamerton_quality.coverage_core.coverage_gate import (
    CoverageError,
    canonical_json_bytes,
    sha256_bytes,
)
from kamerton_quality.coverage_dotnet import coverage_dotnet, coverage_dotnet_build
from kamerton_quality.coverage_evidence import coverage_evidence as evidence
from kamerton_quality.coverage_execution import coverage_execution

from tools.quality.tests.coverage_evidence.retention_fixture import (
    INPUT_SHA256,
    coverage_report,
    raw_coverage,
    retention_request,
    write_retained_evidence,
)
from tools.quality.tests.coverage_evidence.test_coverage_evidence import (
    _component_result,
    _install_component_minimum,
)


def _write_build_evidence(root: Path) -> None:
    build_root = root / coverage_dotnet_build.BUILD_ROOT
    build_root.mkdir(parents=True, exist_ok=True)
    for name in coverage_dotnet_build.BUILD_EVIDENCE_NAMES:
        (build_root / name).write_text(f"fixture {name}\n", encoding="utf-8")


def _write_retained_dotnet_evidence(
    directory: Path, repository_root: Path | None = None
) -> tuple[dict[str, object], bytes]:
    directory.parent.mkdir(parents=True, exist_ok=True)
    semantic_root = repository_root or directory.parent
    artifacts = [
        {"byte_count": 1, "path": path.as_posix(), "sha256": "b" * 64}
        for path in coverage_dotnet_build.consumed_paths(Path())
    ]
    receipt = dict(
        coverage_dotnet_build.build_receipt_document(
            coverage_dotnet_build.BuildReceiptInputs(
                INPUT_SHA256,
                ({"argv": ["restore"]}, {"argv": ["build"]}),
                (0, 0),
                artifacts,
                85,
                coverage_dotnet_build.RUNTIME_ATTESTATION_FIXTURE,
                {"byte_count": 1, "path": "/trusted/dotnet", "sha256": "c" * 64},
            )
        )
    )
    report = {
        **coverage_report(),
        "coverage_input_sha256": INPUT_SHA256,
        "input_digests": {
            "dotnet_build_receipt": coverage_dotnet_build.portable_receipt(receipt),
            "dotnet_consumed_artifacts": artifacts,
            "dotnet_prebuild_input_sha256": INPUT_SHA256,
        },
        "local_attestations": {
            "dotnet_build_receipt": {
                "byte_count": len(canonical_json_bytes(receipt)),
                "local": receipt["local"],
                "sha256": sha256_bytes(canonical_json_bytes(receipt)),
            }
        },
    }
    source = semantic_root / "src/dotnet/Kamerton.Educational/Engine.cs"
    dotnet_document = {
        "Kamerton.Educational.dll": {
            source.as_posix(): {
                "Example.Type": {"System.Void Execute()": {"Branches": [], "Lines": {"10": 1}}}
            }
        }
    }
    dotnet_bytes = json.dumps(dotnet_document, separators=(",", ":")).encode()
    report["raw_reports"] = {
        "dotnet": {
            "adapter_version": coverage_dotnet.DOTNET_COVERAGE_ADAPTER_VERSION,
            "path": coverage_artifacts.DOTNET_RAW_PATH,
            "raw_sha256": sha256_bytes(dotnet_bytes),
            "retained_name": coverage_artifacts.DOTNET_RETAINED_NAME,
            "semantic_sha256": sha256_bytes(
                coverage_dotnet.semantic_coverlet_report(semantic_root, dotnet_bytes)
            ),
            "tool_version": coverage_dotnet.COVERLET_MSBUILD_VERSION,
        }
    }
    payloads = {
        "coverage-report.json": canonical_json_bytes(report),
        "dotnet-build-receipt.json": canonical_json_bytes(receipt),
        "dotnet-coverlet.json": dotnet_bytes,
        "python-coverage.json": canonical_json_bytes(raw_coverage()),
    }
    payloads.update(
        {
            name: f"fixture {name}\n".encode()
            for name in coverage_dotnet_build.BUILD_EVIDENCE_NAMES[1:]
        }
    )
    directory.mkdir(parents=True)
    for name, content in payloads.items():
        (directory / name).write_bytes(content)
    coverage_artifacts.write_sums(directory, tuple(directory.iterdir()))
    return report, dotnet_bytes


def _replay_report(
    retained_report: dict[str, object], replay_root: Path, replay_bytes: bytes
) -> tuple[dict[str, object], dict[str, object]]:
    raw_reports = retained_report.get("raw_reports")
    assert isinstance(raw_reports, dict)
    retained_identity = raw_reports.get("dotnet")
    assert isinstance(retained_identity, dict)
    replay_identity = dict(retained_identity)
    replay_identity["raw_sha256"] = sha256_bytes(replay_bytes)
    replay_identity["semantic_sha256"] = sha256_bytes(
        coverage_dotnet.semantic_coverlet_report(replay_root, replay_bytes)
    )
    return {**retained_report, "raw_reports": {"dotnet": replay_identity}}, replay_identity


def _patch_successful_verification(
    root: Path, monkeypatch: pytest.MonkeyPatch, raw_document: dict[str, object] | None = None
) -> None:
    _install_component_minimum(root)
    document = raw_document or raw_coverage()
    monkeypatch.setattr(evidence, "load_integrity_receipt", lambda *_args, **_kwargs: {})
    monkeypatch.setattr(
        evidence,
        "load_json_object",
        lambda _path: {
            "execution": {"commands": [{"id": "coverage_verify"}]},
            "thresholds": {"protected_source_subfloors": []},
        },
    )
    monkeypatch.setattr(
        evidence, "load_raw_report", lambda _path: (canonical_json_bytes(document), document)
    )
    monkeypatch.setattr(evidence, "load_execution_observations", lambda *_args: ({}, ()))
    monkeypatch.setattr(
        coverage_source,
        "project_dotnet_coverage",
        lambda *_args: coverage_source.CoverageContribution(
            "dotnet", coverage_source.CoverageCounts(0, 0, 0, 0), {}, (), ()
        ),
    )
    monkeypatch.setattr(evidence, "evaluate_raw_report", lambda *_args: _component_result(100))
    monkeypatch.setattr(evidence, "_normalized_document", lambda *_args: coverage_report())


def test_should_use_existing_evidence_when_full_verification_replays(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: fully verified evidence already present at the retained path
    request = retention_request(tmp_path)
    directory = request.output_root / INPUT_SHA256
    write_retained_evidence(directory)
    _patch_successful_verification(tmp_path, monkeypatch)

    # When: evidence verification is replayed
    retained = evidence.verify_and_retain(request)

    # Then: the existing evidence is reused
    assert retained == directory


def test_should_reject_replay_when_retained_receipt_differs_from_report(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: retained evidence whose receipt differs from its report
    request = replace(
        retention_request(tmp_path),
        engine_ids=("dotnet_educational", "dotnet_optimized"),
        dotnet_raw_path=tmp_path / coverage_artifacts.DOTNET_RAW_PATH,
    )
    directory = request.output_root / INPUT_SHA256
    report, dotnet_bytes = _write_retained_dotnet_evidence(directory, tmp_path)
    receipt_path = directory / "dotnet-build-receipt.json"
    receipt = json.loads(receipt_path.read_bytes())
    receipt["restore"]["argv"] = ["forged"]
    receipt_path.write_bytes(canonical_json_bytes(receipt))
    coverage_artifacts.write_sums(directory, coverage_artifacts.retained_payloads(directory, True))
    _patch_successful_verification(tmp_path, monkeypatch)
    monkeypatch.setattr(evidence, "_normalized_document", lambda *_args: report)
    monkeypatch.setattr(
        evidence,
        "_load_dotnet",
        lambda _request: (
            dotnet_bytes,
            SimpleNamespace(adapter_version=1, tool_version="10.0.1"),
        ),
    )

    # When: replay verification authenticates the pair
    with pytest.raises(CoverageError, match="COV001_TAMPERED_RAW"):
        # Then: the mismatched retained receipt is rejected
        evidence.verify_and_retain(request)


def test_should_accept_coverlet_replay_when_clone_root_and_object_order_differ(
    tmp_path: Path,
) -> None:
    # Given: first-run bytes and semantically identical replay bytes from another checkout root.
    directory = tmp_path / INPUT_SHA256
    report, retained_bytes = _write_retained_dotnet_evidence(directory)
    replay_root = tmp_path / "other-clone"
    replay_root.mkdir()
    replay_source = replay_root / "src/dotnet/Kamerton.Educational/Engine.cs"
    replay_bytes = json.dumps(
        {
            "Kamerton.Educational.dll": {
                replay_source.as_posix(): {
                    "Example.Type": {"System.Void Execute()": {"Lines": {"10": 1}, "Branches": []}}
                }
            }
        },
        separators=(",", ":"),
    ).encode()
    replay_report, _replay_identity = _replay_report(report, replay_root, replay_bytes)

    # When: the same semantic projection is replayed from different vendor bytes.
    retained = evidence._verify_existing(
        directory,
        raw_coverage(),
        canonical_json_bytes(replay_report),
        (replay_bytes, None),
    )

    # Then: replay passes while the immutable first-run bytes remain retained.
    assert retained == directory
    assert (retained / coverage_artifacts.DOTNET_RETAINED_NAME).read_bytes() == retained_bytes


def test_should_reject_coverlet_replay_when_complete_semantics_change(tmp_path: Path) -> None:
    # Given: retained Coverlet evidence and a replay with one changed vendor value.
    directory = tmp_path / INPUT_SHA256
    report, _retained_bytes = _write_retained_dotnet_evidence(directory)
    replay_root = tmp_path / "other-clone"
    replay_root.mkdir()
    replay_source = replay_root / "src/dotnet/Kamerton.Educational/Engine.cs"
    replay_bytes = json.dumps(
        {
            "Kamerton.Educational.dll": {
                replay_source.as_posix(): {
                    "Example.Type": {"System.Void Execute()": {"Branches": [], "Lines": {"10": 0}}}
                }
            }
        },
        separators=(",", ":"),
    ).encode()
    replay_report, _replay_identity = _replay_report(report, replay_root, replay_bytes)

    # When: replay compares canonical semantic projections.
    with pytest.raises(CoverageError, match="COV001_TAMPERED_RAW"):
        # Then: a semantic change is rejected even though the JSON remains valid.
        evidence._verify_existing(
            directory,
            raw_coverage(),
            canonical_json_bytes(replay_report),
            (replay_bytes, None),
        )


def test_should_reject_coverlet_replay_identity_when_current_json_has_duplicate_keys(
    tmp_path: Path,
) -> None:
    # Given: valid retained Coverlet evidence and an ambiguous current vendor document.
    directory = tmp_path / INPUT_SHA256
    report, _retained_bytes = _write_retained_dotnet_evidence(directory)
    replay_bytes = b'{"module":{},"module":{}}'

    # When: the current replay identity is derived before retained comparison.
    with pytest.raises(coverage_dotnet.DotnetBranchDataMissingError, match="duplicate JSON member"):
        # Then: duplicate keys cannot be hidden by normalized-report comparison.
        _replay_report(report, tmp_path, replay_bytes)


def test_should_reject_coverlet_replay_when_retained_raw_is_tampered(tmp_path: Path) -> None:
    # Given: a first-run bundle whose retained Coverlet bytes change after SHA256SUMS creation.
    directory = tmp_path / INPUT_SHA256
    report, retained_bytes = _write_retained_dotnet_evidence(directory)
    retained_path = directory / coverage_artifacts.DOTNET_RETAINED_NAME
    retained_path.write_bytes(retained_bytes + b" ")

    # When: replay authenticates the retained bundle.
    with pytest.raises(CoverageError, match="COV001_TAMPERED_RAW"):
        # Then: semantic equivalence cannot excuse retained-byte tampering.
        evidence._verify_existing(
            directory,
            raw_coverage(),
            canonical_json_bytes(report),
            (retained_bytes, None),
        )


def test_should_reject_outer_publication_when_staged_receipt_differs_from_report(
    tmp_path: Path,
) -> None:
    # Given: staged evidence whose receipt differs from its report
    directory = tmp_path / "build/coverage/evidence-pending" / INPUT_SHA256
    _write_retained_dotnet_evidence(directory, tmp_path)
    receipt_path = directory / "dotnet-build-receipt.json"
    receipt = json.loads(receipt_path.read_bytes())
    receipt["build"]["argv"] = ["forged"]
    receipt_path.write_bytes(canonical_json_bytes(receipt))
    coverage_artifacts.write_sums(directory, coverage_artifacts.retained_payloads(directory, True))
    command = {
        "argv": ["python", "verify", coverage_artifacts.DOTNET_CLI_INPUT],
        "expected_exit": 0,
        "id": "coverage_verify",
    }

    # When: outer publication verifies the staged pair
    with pytest.raises(CoverageError, match="COV001_TAMPERED_RAW"):
        # Then: the mismatched staged receipt is rejected
        coverage_execution.finalize_outer_observation(tmp_path, INPUT_SHA256, command, 0)


def test_should_reject_new_retention_when_postwrite_hash_differs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: newly retained evidence that changes after its write
    request = retention_request(tmp_path)
    retained = tmp_path / "build/coverage/evidence-pending" / INPUT_SHA256
    retained.mkdir(parents=True)
    (retained / "python-coverage.json").write_bytes(canonical_json_bytes(raw_coverage()))
    _patch_successful_verification(tmp_path, monkeypatch)
    monkeypatch.setattr(evidence, "_pending_directory", lambda _request: retained)
    monkeypatch.setattr(evidence, "_retain_new", lambda *_args, **_kwargs: retained)
    monkeypatch.setattr(evidence, "sha256_file", lambda _path: "wrong")

    # When: the post-write hash is checked
    with pytest.raises(CoverageError, match="COV001_TAMPERED_RAW"):
        # Then: the changed retained bytes are rejected
        evidence.verify_and_retain(request)


def test_should_retain_exact_coverlet_when_dotnet_evidence_is_active(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: active .NET coverage evidence with an exact Coverlet artifact
    request = replace(
        retention_request(tmp_path),
        engine_ids=("dotnet_educational", "dotnet_optimized"),
        dotnet_raw_path=tmp_path / coverage_artifacts.DOTNET_RAW_PATH,
    )
    dotnet_bytes = b'{"Kamerton.dll":{}}'
    _write_build_evidence(tmp_path)
    _patch_successful_verification(tmp_path, monkeypatch)
    monkeypatch.setattr(
        evidence,
        "_load_dotnet",
        lambda _request: (
            dotnet_bytes,
            SimpleNamespace(adapter_version=1, tool_version="10.0.1"),
        ),
    )

    # When: the evidence bundle is retained
    retained = evidence.verify_and_retain(request)

    # Then: the exact Coverlet artifact remains in the bundle
    assert {path.name for path in retained.iterdir()} == set(
        coverage_artifacts.DOTNET_EVIDENCE_NAMES
    )
    assert (retained / "dotnet-coverlet.json").read_bytes() == dotnet_bytes
    coverage_artifacts.validate_evidence_directory(retained, True)


@pytest.mark.parametrize(
    "engine_ids",
    [
        pytest.param(("dotnet_educational",), id="educational-only"),
        pytest.param(("dotnet_optimized",), id="optimized-only"),
    ],
)
def test_should_refuse_single_dotnet_engine_when_retention_loads_dotnet_artifact(
    tmp_path: Path, engine_ids: tuple[str, ...]
) -> None:
    # Given: a retention request naming only one of the two required .NET engines
    request = replace(
        retention_request(tmp_path),
        engine_ids=engine_ids,
        dotnet_raw_path=tmp_path / coverage_artifacts.DOTNET_RAW_PATH,
    )

    # When: the retention entry point loads the .NET coverage artifact
    with pytest.raises(CoverageError) as caught:
        evidence._load_dotnet(request)

    # Then: single-engine .NET retention refuses under COV001_DOTNET_COVERLET_SEQUENCE
    assert caught.value.rule_id == "COV001_DOTNET_COVERLET_SEQUENCE"
