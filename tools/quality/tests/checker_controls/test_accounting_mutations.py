"""Containment rejection controls for dependency accounting mutation targets."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from kamerton_quality.checker_controls.accounting_mutations import mutation_operation

_SENTINEL_BYTES = b"unrelated-sentinel-must-stay-intact\n"
_WHEEL_URL = "https://example.invalid/pkg-1.0-py3-none-any.whl"


def _write_obligations(root: Path, member: str) -> Path:
    site_packages = root / ".venv/lib/python3.14/site-packages"
    site_packages.mkdir(parents=True, exist_ok=True)
    spec_path = root / "spec/dependency-obligations.json"
    spec_path.parent.mkdir(parents=True, exist_ok=True)
    document = {
        "packages": [
            {
                "name": "pkg",
                "version": "1.0",
                "artifact": "pkg-1.0-py3-none-any.whl",
                "package_url": _WHEEL_URL,
                "license_evidence": {
                    "metadata": {"locator": f"{_WHEEL_URL}!/{member}"},
                    "license_files": [],
                },
            }
        ]
    }
    spec_path.write_text(json.dumps(document), encoding="utf-8")
    return site_packages


@pytest.mark.parametrize(
    "mutation_id",
    (
        pytest.param("DEP010_EVIDENCE_BYTES", id="evidence-bytes"),
        pytest.param("DEP010_EVIDENCE_MISSING", id="evidence-missing"),
    ),
)
@pytest.mark.parametrize(
    "member",
    (
        pytest.param("../sentinel.txt", id="parent-traversal"),
        pytest.param("pkg-1.0.dist-info/../../sentinel.txt", id="nested-traversal"),
        pytest.param("pkg-1.0.dist-info/../METADATA", id="dotdot-metadata"),
        pytest.param("pkg-1.0.dist-info\\..\\sentinel.txt", id="backslash-traversal"),
    ),
)
def test_should_reject_traversal_metadata_locator_when_evidence_mutation_runs(
    tmp_path: Path, mutation_id: str, member: str
) -> None:
    # Given: a disposable root with an unrelated sentinel file and a traversing metadata locator.
    site_packages = _write_obligations(tmp_path, member)
    sentinel = site_packages.parent / "sentinel.txt"
    sentinel.write_bytes(_SENTINEL_BYTES)
    # When: the dependency evidence mutation is invoked.
    # Then: it refuses before writing or unlinking anything, leaving the sentinel untouched.
    with pytest.raises(ValueError, match="malformed metadata locator"):
        mutation_operation(tmp_path, mutation_id)()
    assert sentinel.is_file()
    assert sentinel.read_bytes() == _SENTINEL_BYTES


@pytest.mark.parametrize(
    "mutation_id",
    (
        pytest.param("DEP010_EVIDENCE_BYTES", id="evidence-bytes"),
        pytest.param("DEP010_EVIDENCE_MISSING", id="evidence-missing"),
    ),
)
def test_should_reject_symlinked_metadata_file_when_evidence_mutation_runs(
    tmp_path: Path, mutation_id: str
) -> None:
    # Given: a copied dist-info directory whose METADATA entry symlinks to an external sentinel.
    site_packages = _write_obligations(tmp_path, "pkg-1.0.dist-info/METADATA")
    sentinel = tmp_path / "sentinel.txt"
    sentinel.write_bytes(_SENTINEL_BYTES)
    dist_dir = site_packages / "pkg-1.0.dist-info"
    dist_dir.mkdir()
    metadata_link = dist_dir / "METADATA"
    metadata_link.symlink_to(sentinel)
    # When: the dependency evidence mutation is invoked.
    # Then: it refuses before write or unlink, preserving both the symlink and sentinel bytes.
    with pytest.raises(ValueError, match="metadata file escapes distribution"):
        mutation_operation(tmp_path, mutation_id)()
    assert metadata_link.is_symlink()
    assert sentinel.is_file()
    assert sentinel.read_bytes() == _SENTINEL_BYTES


@pytest.mark.parametrize(
    "mutation_id",
    (
        pytest.param("DEP010_EVIDENCE_BYTES", id="evidence-bytes"),
        pytest.param("DEP010_EVIDENCE_MISSING", id="evidence-missing"),
    ),
)
def test_should_reject_symlinked_dist_info_dir_when_evidence_mutation_runs(
    tmp_path: Path, mutation_id: str
) -> None:
    # Given: a dist-info entry inside site-packages that symlinks to an external folder.
    site_packages = _write_obligations(tmp_path, "pkg-1.0.dist-info/METADATA")
    external_dir = tmp_path / "external_dist"
    external_dir.mkdir()
    sentinel = external_dir / "METADATA"
    sentinel.write_bytes(_SENTINEL_BYTES)
    dist_link = site_packages / "pkg-1.0.dist-info"
    dist_link.symlink_to(external_dir)
    # When: the dependency evidence mutation is invoked.
    # Then: it refuses before write or unlink, leaving the external METADATA sentinel untouched.
    with pytest.raises(ValueError, match="metadata distribution escapes site-packages"):
        mutation_operation(tmp_path, mutation_id)()
    assert dist_link.is_symlink()
    assert sentinel.is_file()
    assert sentinel.read_bytes() == _SENTINEL_BYTES
