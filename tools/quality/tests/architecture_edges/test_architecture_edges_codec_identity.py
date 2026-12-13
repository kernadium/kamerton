"""Fail-closed ARCH-001 external-codec Cargo.lock and retained shim identity tests (Q10)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, cast

import pytest
from kamerton_quality.architecture_edges.architecture_edges import (
    check_architecture_edges,
    run_gate,
)
from kamerton_quality.architecture_edges.architecture_edges_codec_identity import (
    CARGO_LOCK_PATHS,
    WORKSPACE_MANIFEST_PATH,
    audit_external_codec_identities,
)
from kamerton_quality.architecture_edges.architecture_edges_fixtures import (
    write_known_good_fixture,
    write_known_good_gate_fixture,
)
from kamerton_quality.architecture_edges.architecture_edges_model import (
    RULE_EXCEPTION_SCOPE,
    ArchitectureEdgeError,
)
from kamerton_quality.architecture_edges.architecture_edges_mutations import (
    SEEDED_CASES,
    seeded_rule_ids,
)

_REPOSITORY_ROOT = Path(__file__).resolve().parents[4]
_SHIM_MANIFEST = "src/rust/ryu-js-ffi/Cargo.toml"
_SHIM_SOURCE = "src/rust/ryu-js-ffi/src/lib.rs"
_DRIFT_SHA256 = "f" * 64


def _fixture(tmp_path: Path) -> Path:
    return write_known_good_fixture(_REPOSITORY_ROOT, tmp_path / "fixture")


def _load_decision(root: Path) -> dict[str, Any]:
    return cast(dict[str, Any], json.loads((root / "spec/decisions/ARCH-001.json").read_text()))


def _write_decision(root: Path, decision: dict[str, Any]) -> None:
    (root / "spec/decisions/ARCH-001.json").write_text(json.dumps(decision), encoding="utf-8")


def test_should_pass_codec_lock_checks_when_fixture_matches_arch_001(tmp_path: Path) -> None:
    # Given: a known-good fixture whose Cargo.lock files and retained shim identity match ARCH-001.
    root = _fixture(tmp_path)
    # When: the codec identity check and full edge audit both run.
    codec_findings = tuple(audit_external_codec_identities(root, _load_decision(root)))
    result = check_architecture_edges(root)
    # Then: neither reports any codec or retained shim identity finding.
    assert codec_findings == ()
    assert result.status == "passed"
    assert result.findings == ()


@pytest.mark.parametrize(
    "drop_version",
    (
        pytest.param(True, id="version-omitted-no-hashes"),
        pytest.param(False, id="version-retained-no-hashes"),
    ),
)
def test_should_pass_when_bridge_size_and_checksum_are_removed_and_shim_files_change(
    tmp_path: Path, drop_version: bool
) -> None:
    # Given: a Q10 ARCH-001 document with bridge byte_count/sha256 removed and edited shim bytes.
    root = _fixture(tmp_path)
    decision = _load_decision(root)
    shim = decision["normative_value"]["allowed_external_codecs"][0]["mojo_ffi_shim"]
    for entry in shim["source_identity"].values():
        entry.pop("byte_count", None)
        entry.pop("sha256", None)
    if drop_version:
        shim["package_identity"].pop("version", None)
    _write_decision(root, decision)
    rust_source = root / _SHIM_SOURCE
    rust_source.write_text(rust_source.read_text(encoding="utf-8") + "// comment\n", "utf-8")
    # When: the codec identity check and full edge audit run.
    codec_findings = tuple(audit_external_codec_identities(root, _load_decision(root)))
    result = check_architecture_edges(root)
    # Then: removed bridge byte_count/sha256 entries pass while retained identity checks stay green.
    assert codec_findings == ()
    assert result.status == "passed"


@pytest.mark.parametrize(
    "lock_relative",
    CARGO_LOCK_PATHS,
    ids=("rust-workspace-lock", "rust-wasm-lock"),
)
@pytest.mark.parametrize(
    ("mutation", "expected_fragment"),
    (
        pytest.param("version", "version drift", id="version-drift"),
        pytest.param("checksum", "checksum drift", id="checksum-drift"),
        pytest.param("source", "source drift", id="registry-source-drift"),
        pytest.param("missing-file", "is missing", id="missing-lockfile"),
        pytest.param("missing-package", "appears 0 time(s)", id="missing-package"),
        pytest.param("duplicate-package", "appears 2 time(s)", id="duplicate-package"),
        pytest.param("invalid-toml", "not valid Cargo.lock TOML", id="invalid-toml"),
        pytest.param("symlink", "missing or not a regular file", id="symlink-lockfile"),
    ),
)
def test_should_fail_closed_when_either_cargo_lock_drifts_from_arch_001(
    tmp_path: Path, lock_relative: Path, mutation: str, expected_fragment: str
) -> None:
    # Given: a known-good fixture with one planted drift in one Cargo.lock file.
    root = _fixture(tmp_path)
    lock_path = root / lock_relative
    original = lock_path.read_text(encoding="utf-8")
    if mutation == "version":
        updated = original.replace('version = "1.', 'version = "9.')
        lock_path.write_text(updated, encoding="utf-8")
    elif mutation == "checksum":
        lines = [
            f'checksum = "{_DRIFT_SHA256}"' if line.startswith("checksum = ") else line
            for line in original.splitlines()
        ]
        lock_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    elif mutation == "source":
        lock_path.write_text(
            original.replace("crates.io-index", "example.invalid/index"), encoding="utf-8"
        )
    elif mutation == "missing-file":
        lock_path.unlink()
    elif mutation == "missing-package":
        lock_path.write_text('version = 4\n\n[[package]]\nname = "other"\n', encoding="utf-8")
    elif mutation == "duplicate-package":
        lock_path.write_text(
            original + '\n[[package]]\nname = "ryu-js"\nversion = "9.9.9"\n', encoding="utf-8"
        )
    elif mutation == "invalid-toml":
        lock_path.write_text("[[package\n", encoding="utf-8")
    else:
        target = tmp_path / "external.lock"
        target.write_text(original, encoding="utf-8")
        lock_path.unlink()
        lock_path.symlink_to(target)
    # When: the full architecture-edges audit runs.
    result = check_architecture_edges(root)
    # Then: the audit fails closed and names the exact drifted lockfile and reason.
    assert result.status == "failed"
    matching = [row for row in result.findings if row.path == lock_relative.as_posix()]
    assert len(matching) == 1
    assert matching[0].rule_id == RULE_EXCEPTION_SCOPE
    assert expected_fragment in matching[0].message


@pytest.mark.parametrize(
    ("declaration", "expected_fragment"),
    (
        pytest.param('ryu-js = "=9.9.9"\n', "workspace pin for ryu-js drifted", id="version-pin"),
        pytest.param(
            'ryu-js = { version = "=1.0.3", default-features = true }\n',
            "default-features for ryu-js drifted",
            id="default-features",
        ),
    ),
)
def test_should_fail_closed_when_workspace_manifest_codec_pin_drifts(
    tmp_path: Path, declaration: str, expected_fragment: str
) -> None:
    # Given: a known-good fixture whose workspace Cargo.toml pins a different ryu-js spec.
    root = _fixture(tmp_path)
    decision = _load_decision(root)
    pinned_version = decision["normative_value"]["allowed_external_codecs"][0]["package_identity"][
        "version"
    ]
    manifest = root / WORKSPACE_MANIFEST_PATH
    text = manifest.read_text(encoding="utf-8")
    replacement = declaration.replace("=1.0.3", f"={pinned_version}")
    manifest.write_text(text.replace(f'ryu-js = "={pinned_version}"\n', replacement), "utf-8")
    # When: the full architecture-edges audit runs.
    result = check_architecture_edges(root)
    # Then: the workspace pin drift is rejected at src/rust/Cargo.toml.
    assert result.status == "failed"
    matching = [row for row in result.findings if row.path == WORKSPACE_MANIFEST_PATH.as_posix()]
    assert len(matching) == 1
    assert matching[0].rule_id == RULE_EXCEPTION_SCOPE
    assert expected_fragment in matching[0].message


@pytest.mark.parametrize(
    ("mutation", "expected_path", "expected_fragment"),
    (
        pytest.param("wrong-crate", _SHIM_MANIFEST, "package_identity.name drift", id="wrong-name"),
        pytest.param(
            "publish-true", _SHIM_MANIFEST, "package_identity.publish drift", id="publish-true"
        ),
        pytest.param(
            "wrong-version", _SHIM_MANIFEST, "package_identity.version drift", id="wrong-version"
        ),
        pytest.param("missing-manifest", _SHIM_MANIFEST, "is missing", id="missing-manifest"),
        pytest.param("missing-source", _SHIM_SOURCE, "is missing", id="missing-rust-source"),
        pytest.param(
            "symlink-source", _SHIM_SOURCE, "missing or not a regular file", id="symlink-source"
        ),
    ),
)
def test_should_fail_closed_when_retained_mojo_ffi_shim_identity_drifts(
    tmp_path: Path, mutation: str, expected_path: str, expected_fragment: str
) -> None:
    # Given: a fixture whose retained mojo_ffi_shim name, publish, version, or paths drift.
    root = _fixture(tmp_path)
    manifest = root / _SHIM_MANIFEST
    source = root / _SHIM_SOURCE
    original = manifest.read_text(encoding="utf-8")
    if mutation == "wrong-crate":
        manifest.write_text(
            original.replace('name = "kamerton-ryu-js-ffi"', 'name = "wrong-crate"'), "utf-8"
        )
    elif mutation == "publish-true":
        manifest.write_text(original.replace("publish = false", "publish = true"), "utf-8")
    elif mutation == "wrong-version":
        decision = _load_decision(root)
        decision["normative_value"]["allowed_external_codecs"][0]["mojo_ffi_shim"][
            "package_identity"
        ]["version"] = "9.9.9"
        _write_decision(root, decision)
    elif mutation == "missing-manifest":
        manifest.unlink()
    elif mutation == "missing-source":
        source.unlink()
    else:
        outside = tmp_path / "outside.rs"
        outside.write_text("// outside\n", encoding="utf-8")
        source.unlink()
        source.symlink_to(outside)
    # When: the full architecture-edges audit runs.
    result = check_architecture_edges(root)
    # Then: retained shim identity drift fails closed at the exact affected path.
    assert result.status == "failed"
    matching = [row for row in result.findings if row.path == expected_path]
    assert len(matching) == 1
    assert matching[0].rule_id == RULE_EXCEPTION_SCOPE
    assert expected_fragment in matching[0].message


def test_should_fail_closed_when_arch_001_exception_version_disagrees_with_codec_pin(
    tmp_path: Path,
) -> None:
    # Given: an ARCH-001 document whose configuration exception still names an older codec version.
    root = _fixture(tmp_path)
    decision = _load_decision(root)
    config_row = next(
        row
        for row in decision["normative_value"]["allowed_dependency_edges"]
        if row["owner"] == "configuration"
    )
    config_row["named_projection_scoped_exceptions"][0]["dependency"] = "external_codec:ryu-js:0.0"
    _write_decision(root, decision)
    # When: the full architecture-edges audit runs.
    result = check_architecture_edges(root)
    # Then: the internal ARCH-001 inconsistency fails closed at spec/decisions/ARCH-001.json.
    assert result.status == "failed"
    assert any(
        row.path == "spec/decisions/ARCH-001.json"
        and row.rule_id == RULE_EXCEPTION_SCOPE
        and "external_codec:ryu-js:0.0" in row.message
        for row in result.findings
    )


@pytest.mark.parametrize(
    ("field", "value", "match"),
    (
        pytest.param("cargo_lock_checksum", "not-a-sha256", "not sha256", id="bad-lock-checksum"),
        pytest.param("registry_source", "", "must be a nonempty string", id="empty-registry"),
    ),
)
def test_should_raise_when_arch_001_codec_identity_schema_is_malformed(
    tmp_path: Path, field: str, value: object, match: str
) -> None:
    # Given: an ARCH-001 document whose package_identity carries a malformed required field.
    root = _fixture(tmp_path)
    decision = _load_decision(root)
    decision["normative_value"]["allowed_external_codecs"][0]["package_identity"][field] = value
    _write_decision(root, decision)
    # When: the audit validates ARCH-001.
    # Then: malformed governance metadata raises ArchitectureEdgeError rather than passing.
    with pytest.raises(ArchitectureEdgeError, match=match):
        check_architecture_edges(root)


def test_should_fail_gate_when_planted_cargo_lock_drift_appears_after_baseline(
    tmp_path: Path,
) -> None:
    # Given: a known-good gate fixture with a clean reviewed ratchet baseline.
    root = write_known_good_gate_fixture(_REPOSITORY_ROOT, tmp_path / "gate")
    assert run_gate(root)
    # When: a checksum drift is planted in src/rust/Cargo.lock.
    lock_path = root / "src/rust/Cargo.lock"
    lines = [
        f'checksum = "{_DRIFT_SHA256}"' if line.startswith("checksum = ") else line
        for line in lock_path.read_text(encoding="utf-8").splitlines()
    ]
    lock_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    # Then: run_gate rejects the tree fail-closed.
    assert not run_gate(root)


def test_should_reject_seeded_shim_drift_when_bridge_publish_is_flipped(tmp_path: Path) -> None:
    # Given: the registered rust_shim_publish_drift seeded mutation case for retained shim fields.
    cases = {case.case_id: case for case in SEEDED_CASES[RULE_EXCEPTION_SCOPE]}
    assert "rust_shim_publish_drift" in cases
    # When: the seeded mutation flips publish = false -> publish = true in ryu-js-ffi/Cargo.toml.
    observed = seeded_rule_ids(
        _REPOSITORY_ROOT, cases["rust_shim_publish_drift"], tmp_path / "seeded"
    )
    # Then: the checker rejects the bridge manifest drift under RULE_EXCEPTION_SCOPE.
    assert observed == (RULE_EXCEPTION_SCOPE,)
