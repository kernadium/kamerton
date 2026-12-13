"""BDD edge controls for retained and installed dependency evidence."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest
from kamerton_quality.dependencies.dependency_evidence import (
    DependencyInventoryError,
    verify_installed_distribution_denominator,
    verify_installed_package_evidence,
    verify_retained_evidence,
)

_TEXT = b"Permission is hereby granted.\n"
_DIGEST = hashlib.sha256(_TEXT).hexdigest()


@pytest.mark.parametrize(
    "record",
    [
        {},
        {"retained_path": "spec/licences/other.txt", "byte_count": 30, "sha256": _DIGEST},
        {"retained_path": f"spec/licences/{_DIGEST}.txt", "byte_count": 31, "sha256": _DIGEST},
        {"retained_path": f"spec/licences/{'0' * 64}.txt", "byte_count": 30, "sha256": "0" * 64},
    ],
    ids=["missing", "path-not-named-by-digest", "byte-count", "absent-file"],
)
def test_should_reject_invalid_retained_bytes_when_evidence_is_verified(
    tmp_path: Path, record: dict[str, object]
) -> None:
    # Given: malformed or incomplete retained license evidence, beside one real retained text
    licences = tmp_path / "spec/licences"
    licences.mkdir(parents=True)
    (licences / f"{_DIGEST}.txt").write_bytes(_TEXT)
    (licences / "other.txt").write_bytes(_TEXT)
    label = "retained-license"

    # When: retained evidence verification is prepared
    def operation() -> None:
        verify_retained_evidence(tmp_path, record, label)

    # Then: verification rejects the invalid retained bytes with DEP010
    with pytest.raises(DependencyInventoryError, match="DEP010"):
        operation()


def test_should_reject_missing_installed_root_when_denominator_is_verified(
    tmp_path: Path,
) -> None:
    # Given: an expected distribution identity under a missing installed root
    identities = (("package", "1.0"),)

    # When: denominator verification is prepared for that root
    def operation() -> None:
        verify_installed_distribution_denominator(tmp_path, identities)

    # Then: verification rejects the missing installed denominator with DEP010
    with pytest.raises(DependencyInventoryError, match="DEP010"):
        operation()


def test_should_reject_unbound_locator_when_installed_evidence_is_verified(
    tmp_path: Path,
) -> None:
    # Given: installed-package evidence with an unbound metadata locator
    record = {"locator": "https://invalid/METADATA", "byte_count": 1, "sha256": "0" * 64}

    # When: installed evidence verification is prepared
    def operation() -> None:
        verify_installed_package_evidence(
            tmp_path,
            ("package", "1.0", "https://example.invalid/package.whl"),
            record,
            (),
        )

    # Then: verification rejects the unbound locator with DEP010
    with pytest.raises(DependencyInventoryError, match="DEP010"):
        operation()
