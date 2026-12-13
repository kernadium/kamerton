"""Behavior tests for closed runtime and bootstrap dependency records."""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

import pytest
from kamerton_quality.dependencies.dependency_evidence import DependencyInventoryError
from kamerton_quality.dependencies.dependency_runtimes import verify_runtime_inventory

_REPOSITORY_ROOT = Path(__file__).resolve().parents[4]
_DELETE = object()


def _fixture(tmp_path: Path) -> tuple[Path, list[object]]:
    root = tmp_path / "repository"
    root.mkdir()
    for relative in (".python-version", "global.json"):
        shutil.copyfile(_REPOSITORY_ROOT / relative, root / relative)
    registry = json.loads(
        (_REPOSITORY_ROOT / "spec/dependency-obligations.json").read_text(encoding="utf-8")
    )
    return root, registry["runtimes"]


def _mutate(records: list[object], path: tuple[str | int, ...], value: object) -> None:
    current: object = records
    for part in path[:-1]:
        if isinstance(part, int):
            assert isinstance(current, list)
            current = current[part]
        else:
            assert isinstance(current, dict)
            current = current[part]
    leaf = path[-1]
    assert isinstance(current, dict)
    if value is _DELETE:
        del current[leaf]
    else:
        current[leaf] = value


@pytest.mark.parametrize(
    ("path", "value"),
    (
        ((0, "direct"), 1),
        ((0, "source_url"), "https://example.invalid/python"),
        ((0, "license_evidence", "locator"), "https://example.invalid/LICENSE"),
        ((2, "scope"), _DELETE),
        ((2, "name"), "other-pip"),
        ((2, "version"), "0"),
        ((2, "spdx"), "Apache-2.0"),
        ((2, "direct"), 1),
        ((2, "redistributed"), True),
        ((2, "review_status"), "unreviewed"),
        ((2, "scope"), "runtime"),
        ((2, "license_evidence"), "packages[name=other].license_evidence"),
        ((2, "obligations"), "packages[name=other].obligations"),
        ((2, "source_url"), "https://example.invalid/pip"),
        ((2, "package_binding"), {}),
    ),
    ids=(
        "runtime-boolean-type",
        "runtime-source-url",
        "runtime-license-url",
        "pip-fields",
        "pip-name",
        "pip-version",
        "pip-spdx",
        "pip-boolean-type",
        "pip-redistribution",
        "pip-review-status",
        "pip-scope",
        "pip-license-alias",
        "pip-obligation-alias",
        "pip-source-url",
        "pip-package-binding",
    ),
)
def test_should_reject_runtime_record_drift_when_registry_is_reapproved(
    tmp_path: Path, path: tuple[str | int, ...], value: object
) -> None:
    # Given: a runtime registry with one closed-field mutation
    root, runtimes = _fixture(tmp_path)
    _mutate(runtimes, path, value)

    # When: the mutated runtime registry is verified
    # Then: runtime validation reports DEP011
    with pytest.raises(DependencyInventoryError, match="DEP011"):
        verify_runtime_inventory(root, runtimes)


@pytest.mark.parametrize(
    ("runtime_index", "relative", "content"),
    (
        (0, ".python-version", b"3.14.5\n"),
        (
            1,
            "global.json",
            b'{"sdk":{"version":"11.0.100","rollForward":"latestPatch","allowPrerelease":false}}',
        ),
    ),
    ids=("python-pin", "dotnet-roll-forward"),
)
def test_should_reject_runtime_pin_drift_when_registry_evidence_is_reapproved(
    tmp_path: Path, runtime_index: int, relative: str, content: bytes
) -> None:
    # Given: reapproved evidence for a runtime pin whose bytes have drifted
    root, runtimes = _fixture(tmp_path)
    pin = root / relative
    pin.write_bytes(content)
    runtime = runtimes[runtime_index]
    assert isinstance(runtime, dict)
    evidence = runtime["pin_evidence"]
    assert isinstance(evidence, dict)
    evidence["byte_count"] = len(content)
    evidence["sha256"] = hashlib.sha256(content).hexdigest()

    # When: the reapproved runtime evidence is verified against the changed pin
    # Then: runtime validation reports DEP011
    with pytest.raises(DependencyInventoryError, match="DEP011"):
        verify_runtime_inventory(root, runtimes)
