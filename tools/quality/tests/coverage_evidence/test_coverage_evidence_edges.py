"""Branch-focused tests for fail-closed coverage evidence storage."""

from __future__ import annotations

from pathlib import Path

import pytest
from kamerton_quality.coverage_core import coverage_artifacts
from kamerton_quality.coverage_core.coverage_gate import CoverageError, canonical_json_bytes
from kamerton_quality.coverage_evidence import coverage_evidence as evidence

from tools.quality.tests.coverage_evidence.retention_fixture import (
    INPUT_SHA256,
    coverage_report,
    raw_coverage,
    retention_request,
    write_retained_evidence,
)


def test_should_reject_known_rust_evidence_when_entry_is_symlink(tmp_path: Path) -> None:
    # Given: otherwise valid retained evidence with the known Rust name as a symlink
    retained = tmp_path / INPUT_SHA256
    write_retained_evidence(retained)
    target = tmp_path / "outside-rust-coverage.json"
    target.write_text("{}", encoding="utf-8")
    (retained / coverage_artifacts.RUST_RETAINED_NAME).symlink_to(target)
    # When: the known optional evidence is detected
    with pytest.raises(coverage_artifacts.CoverageArtifactError, match="entry is not regular"):
        # Then: detection routes the symlink to the unchanged regular-file rejection
        coverage_artifacts.validate_evidence_directory(
            retained, extras=coverage_artifacts.known_evidence_extras(retained)
        )


def test_should_ignore_raw_identity_only_when_normalized_semantics_match() -> None:
    # Given: two normalized reports with different local raw identities and one semantic variant.
    def normalized(raw_sha256: str, semantic_sha256: str) -> bytes:
        identity = {
            "raw_sha256": raw_sha256,
            "semantic_sha256": semantic_sha256,
        }
        execution_document = {"raw_coverage": {"python": identity}}
        return canonical_json_bytes(
            {
                "execution": {"self_verifying_command": {"observed_exit": 0}},
                "integrity_receipts": {
                    "execution": {
                        "document": execution_document,
                        "sha256": raw_sha256,
                    }
                },
                "local_attestations": {"raw": raw_sha256},
                "raw_reports": {"python": identity},
            }
        )

    retained = normalized("a" * 64, "c" * 64)
    replay = normalized("b" * 64, "c" * 64)
    changed = normalized("b" * 64, "d" * 64)

    # When: replay and cross-role projections are canonicalized.
    retained_projection = coverage_artifacts.normalized_semantic_projection(retained)
    replay_projection = coverage_artifacts.normalized_semantic_projection(replay)

    # Then: both raw bindings are local, while either semantic binding remains governed.
    assert retained_projection == replay_projection
    assert retained_projection != coverage_artifacts.normalized_semantic_projection(changed)


def test_should_reject_unsafe_pending_locations_when_prepared(tmp_path: Path) -> None:
    # Given: pending-evidence roots blocked by a file, symlink, or nondirectory leaf
    observed: list[str] = []
    roots = tuple(tmp_path / name for name in ("root-file", "pending-link", "pending-file"))
    root_file = roots[0] / "build/coverage/evidence-pending"
    root_file.parent.mkdir(parents=True)
    root_file.write_text("unsafe", encoding="utf-8")
    link_target = roots[1] / "outside"
    link_target.mkdir(parents=True)
    pending_link = roots[1] / "build/coverage/evidence-pending" / INPUT_SHA256
    pending_link.parent.mkdir(parents=True)
    pending_link.symlink_to(link_target, target_is_directory=True)
    pending_file = roots[2] / "build/coverage/evidence-pending" / INPUT_SHA256
    pending_file.parent.mkdir(parents=True)
    pending_file.write_text("unsafe", encoding="utf-8")

    # When: the three unsafe roots and one stale safe root are prepared
    for root in roots:
        with pytest.raises(CoverageError) as caught:
            evidence._pending_directory(retention_request(root))
        observed.append(caught.value.rule_id)
    clean_root = tmp_path / "clean"
    stale = clean_root / "build/coverage/evidence-pending" / INPUT_SHA256
    stale.mkdir(parents=True)
    (stale / "stale").write_text("old", encoding="utf-8")
    prepared = evidence._pending_directory(retention_request(clean_root))

    # Then: unsafe roots are rejected and the stale safe directory is cleared
    assert observed == ["COV001_TAMPERED_RAW"] * len(roots)
    assert prepared == stale
    assert not prepared.exists()


def test_should_reject_unsafe_retention_ancestors_when_checked(tmp_path: Path) -> None:
    # Given: retention requests with a wrong root, symlink ancestor, or file ancestor
    observed: list[str] = []
    wrong_root = tmp_path / "wrong"
    symlink_root = tmp_path / "symlink"
    outside = tmp_path / "outside"
    outside.mkdir()
    symlink_root.mkdir(parents=True)
    (symlink_root / "build").symlink_to(outside, target_is_directory=True)
    file_root = tmp_path / "file-root"
    coverage_root = file_root / "build/coverage/results"
    coverage_root.parent.mkdir(parents=True)
    coverage_root.write_text("unsafe", encoding="utf-8")
    requests = (
        retention_request(tmp_path / "invalid", wrong_root),
        retention_request(symlink_root),
        retention_request(file_root),
    )

    # When: the three unsafe requests and one clean request are checked
    for request in requests:
        with pytest.raises(CoverageError) as caught:
            evidence._validate_retention_paths(request)
        observed.append(caught.value.rule_id)
    clean = retention_request(tmp_path / "clean")
    evidence._validate_retention_paths(clean)

    # Then: each unsafe request is rejected and the clean request creates nothing
    assert observed == ["COV001_INVALID_INPUT", "COV001_TAMPERED_RAW", "COV001_TAMPERED_RAW"]
    assert not clean.output_root.exists()


def test_should_reject_corrupted_existing_evidence_when_verified(tmp_path: Path) -> None:
    # Given: retained evidence with five distinct structural or content corruptions
    raw_document = raw_coverage()
    normalized = canonical_json_bytes(coverage_report())
    observed: list[str] = []
    file_path = tmp_path / "file"
    file_path.write_text("not a directory", encoding="utf-8")
    extra_path = tmp_path / "extra"
    write_retained_evidence(extra_path)
    (extra_path / "extra.json").write_text("{}", encoding="utf-8")
    sums_path = tmp_path / "sums"
    write_retained_evidence(sums_path)
    (sums_path / "SHA256SUMS").write_text("wrong\n", encoding="ascii")
    report_path = tmp_path / "report"
    write_retained_evidence(report_path)
    different_report = coverage_report()
    different_report["different"] = True
    (report_path / "coverage-report.json").write_bytes(canonical_json_bytes(different_report))
    evidence._write_sums(
        report_path,
        (report_path / "coverage-report.json", report_path / "python-coverage.json"),
    )

    # When: each retained variant and malformed normalized report are verified
    for directory in (file_path, extra_path, sums_path, report_path):
        with pytest.raises(CoverageError) as caught:
            evidence._verify_existing(directory, raw_document, normalized)
        observed.append(caught.value.rule_id)
    with pytest.raises(CoverageError) as caught:
        evidence._normalized_semantic_projection(b"{")
    observed.append(caught.value.rule_id)

    # Then: every corruption is rejected as tampered raw evidence
    assert observed == ["COV001_TAMPERED_RAW"] * 5


def test_should_accept_atomic_collision_when_existing_bytes_match(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: an atomic-publication collision with byte-identical evidence
    directory = tmp_path / "build/coverage/evidence-pending" / INPUT_SHA256
    raw_document = raw_coverage()
    raw_bytes = canonical_json_bytes(raw_document)
    normalized = canonical_json_bytes(coverage_report())
    original_rename = Path.rename

    def collide(source: Path, target: Path) -> Path:
        if target == directory:
            write_retained_evidence(directory)
            raise FileExistsError
        return original_rename(source, target)

    monkeypatch.setattr(Path, "rename", collide)

    # When: the collision is resolved
    retained = evidence._retain_new(
        retention_request(tmp_path), (raw_bytes, raw_document), normalized
    )

    # Then: the matching existing bytes are accepted
    assert retained == directory
    assert {item.name for item in retained.iterdir()} == evidence._EVIDENCE_NAMES


def test_should_reject_dotnet_evidence_when_build_evidence_files_are_absent(
    tmp_path: Path,
) -> None:
    # Given: a retained directory with Coverlet output but none of the .NET build evidence files.
    directory = tmp_path / INPUT_SHA256
    payloads = {
        "coverage-report.json": canonical_json_bytes(coverage_report()),
        coverage_artifacts.DOTNET_RETAINED_NAME: b"{}",
        coverage_artifacts.PYTHON_RETAINED_NAME: canonical_json_bytes(raw_coverage()),
    }
    assert coverage_artifacts.retain_new(directory, payloads)
    # When: evidence directory validation checks the retained file set.
    with pytest.raises(
        coverage_artifacts.CoverageArtifactError, match="coverage evidence file denominator differs"
    ):
        # Then: a .NET evidence directory missing build logs and receipt is rejected.
        coverage_artifacts.validate_evidence_directory(directory)
