"""Retained build receipts authenticate current bound payload and SDK inputs."""

from pathlib import Path

import kamerton_quality.coverage_core.coverage_artifacts as artifacts
import kamerton_quality.coverage_core.coverage_gate as subject
import kamerton_quality.coverage_dotnet.coverage_dotnet_build as dotnet_build
import pytest

from tools.quality.tests.coverage_dotnet.coverage_dotnet_gate_support import _build_receipt


@pytest.mark.parametrize(
    "mutation",
    ("clean", "report-binding", "receipt-digests", "retained-bytes"),
    ids=(
        "clean-binding",
        "report-receipt-binding-mismatch",
        "receipt-digest-mismatch",
        "retained-payload-bytes-changed",
    ),
)
def test_should_authenticate_retained_build_receipt_when_binding_is_mutated(
    tmp_path: Path, mutation: str
) -> None:
    # Given: retained evidence with clean or deliberately mismatched receipt bindings
    directory_name = "a" * 64
    consumed = [
        {"byte_count": 1, "path": path.as_posix(), "sha256": "b" * 64}
        for path in dotnet_build.consumed_paths(Path())
    ]
    receipt = _build_receipt("b" * 64, consumed)
    report_receipt = dict(receipt)
    report = {
        "coverage_input_sha256": directory_name,
        "input_digests": {
            "dotnet_build_receipt": dotnet_build.portable_receipt(report_receipt),
            "dotnet_consumed_artifacts": report_receipt["artifacts"],
            "dotnet_prebuild_input_sha256": report_receipt["prebuild_input_sha256"],
        },
        "local_attestations": {
            "dotnet_build_receipt": {
                "byte_count": len(subject.canonical_json_bytes(report_receipt)),
                "local": report_receipt["local"],
                "sha256": artifacts.sha256_bytes(subject.canonical_json_bytes(report_receipt)),
            }
        },
    }
    if mutation == "report-binding":
        digests = report["input_digests"]
        assert isinstance(digests, dict)
        digests["dotnet_prebuild_input_sha256"] = "c" * 64
    if mutation == "receipt-digests":
        receipt["prebuild_input_sha256"] = "d" * 64
    payloads = {
        "coverage-report.json": subject.canonical_json_bytes(report),
        artifacts.DOTNET_RETAINED_NAME: b"{}",
        artifacts.PYTHON_RETAINED_NAME: b"{}",
        **{
            name: subject.canonical_json_bytes(receipt) if name.endswith("receipt.json") else b""
            for name in dotnet_build.BUILD_EVIDENCE_NAMES
        },
    }
    if mutation == "clean":
        payloads[artifacts.RUST_RETAINED_NAME] = b"{}"
    directory = tmp_path / "build/coverage/results" / directory_name
    assert artifacts.retain_new(directory, payloads)
    # When: retained build receipts are authenticated
    # Then: clean evidence loads while either binding mismatch is rejected
    if mutation == "clean":
        assert artifacts.evidence_has_dotnet(directory)
        assert artifacts.validate_retained_build_receipt(directory) == receipt
        bound = artifacts.RetainedBuildEvidence(directory)
        assert bound.receipt == receipt and bound.report == report
        assert bound.receipt_identity == artifacts.sha256_bytes(
            subject.canonical_json_bytes(receipt)
        )
        caller = dict(bound.receipt)
        caller["prebuild_input_sha256"] = "f" * 64
        assert bound.receipt == receipt
        unrelated = directory.parent / "unrelated-result"
        unrelated.mkdir()
        (unrelated / "coverage-report.json").write_bytes(b"not selected current input")
        assert artifacts.RetainedBuildEvidence(directory).receipt == receipt
    elif mutation == "retained-bytes":
        assert artifacts.RetainedBuildEvidence(directory).receipt == receipt
        path = directory / dotnet_build.BUILD_EVIDENCE_NAMES[0]
        path.write_bytes(path.read_bytes() + b" ")
        with pytest.raises(artifacts.CoverageArtifactError):
            artifacts.RetainedBuildEvidence(directory)
    else:
        with pytest.raises(artifacts.CoverageArtifactError, match="bindings differ"):
            artifacts.validate_retained_build_receipt(directory)
