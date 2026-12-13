"""Refusal controls for ARCH-001 optimizer-device required_source_mutations bindings."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, cast

import pytest
import rfc8785
from kamerton_quality.manual_core import manual_core_mutations
from kamerton_quality.manual_core._manual_core_scopes_native import (
    _arch_engine_id,
    required_optimizer_device_mutations,
)

from tools.quality.tests.manual_core.manual_core_optimizer_device_test_support import _fixture

_MUTATION_ID = "MCORE_OPTIMIZER_DEVICE_HOST_IMPORT"


def _load_arch(root: Path) -> dict[str, Any]:
    return cast(dict[str, Any], json.loads((root / "spec/decisions/ARCH-001.json").read_bytes()))


def _save_arch(root: Path, document: dict[str, Any]) -> None:
    (root / "spec/decisions/ARCH-001.json").write_bytes(rfc8785.dumps(document))


@pytest.mark.parametrize(
    "mutation",
    [
        pytest.param("absent", id="absent"),
        pytest.param("empty", id="empty-list"),
        pytest.param("scalar", id="non-list"),
        pytest.param("non-string", id="non-string-item"),
        pytest.param("duplicate", id="duplicate-id"),
        pytest.param("unknown", id="unknown-mutation-id"),
    ],
)
def test_should_refuse_absent_or_malformed_required_source_mutations_when_arch_is_loaded(
    tmp_path: Path, mutation: str
) -> None:
    # Given: a repository whose first ARCH-001 row has invalid required_source_mutations
    root = _fixture(tmp_path / "repo")
    arch = _load_arch(root)
    row = arch["normative_value"]["optimizer_device_ports"]["enforcement"]["consumer_path_roles"][0]
    if mutation == "absent":
        row.pop("required_source_mutations", None)
    elif mutation == "empty":
        row["required_source_mutations"] = []
    elif mutation == "scalar":
        row["required_source_mutations"] = _MUTATION_ID
    elif mutation == "non-string":
        row["required_source_mutations"] = [1]
    elif mutation == "duplicate":
        row["required_source_mutations"] = [_MUTATION_ID, _MUTATION_ID]
    else:
        row["required_source_mutations"] = ["MCORE_OPTIMIZER_DEVICE_UNKNOWN"]
    _save_arch(root, arch)

    # When: the required optimizer-device mutations map is loaded from ARCH-001
    # Then: absent or malformed required_source_mutations raises ValueError
    with pytest.raises(ValueError, match="ARCH optimizer-device required_source_mutations differs"):
        required_optimizer_device_mutations(root)


def test_should_return_not_rejected_when_scope_role_is_missing_from_arch_rows(
    tmp_path: Path,
) -> None:
    # Given: an ARCH-001 decision omitting the python_triton row from consumer_path_roles
    root = _fixture(tmp_path / "repo")
    arch = _load_arch(root)
    enforcement = arch["normative_value"]["optimizer_device_ports"]["enforcement"]
    enforcement["consumer_path_roles"] = [
        row for row in enforcement["consumer_path_roles"] if _arch_engine_id(row) != "python_triton"
    ]
    _save_arch(root, arch)
    fixture_root = tmp_path / "mutation-fixture"
    fixture_root.mkdir()

    # When: manual_core_mutations runs an optimizer-device mutation against the mutated ARCH-001
    verdict = manual_core_mutations.run_mutation(root, _MUTATION_ID, fixture_root)

    # Then: a scope role missing from the ARCH rows fails closed as NOT_REJECTED
    assert verdict == "NOT_REJECTED"
    assert (fixture_root / "python_jax").is_dir()
    assert not (fixture_root / "python_triton").exists()


def test_should_return_not_rejected_when_no_role_requires_the_mutation_id(
    tmp_path: Path,
) -> None:
    # Given: an ARCH-001 decision where no consumer row requires the selected mutation ID
    root = _fixture(tmp_path / "repo")
    engines_path = root / "spec/engines.json"
    engines = json.loads(engines_path.read_bytes())
    engines["engines"] = [
        row for row in engines["engines"] if row["engine_id"] not in {"python_iree", "python_jax"}
    ]
    engines_path.write_bytes(rfc8785.dumps(engines))
    arch = _load_arch(root)
    rows = arch["normative_value"]["optimizer_device_ports"]["enforcement"]["consumer_path_roles"]
    for row in rows:
        row["required_source_mutations"] = [
            item for item in row["required_source_mutations"] if item != _MUTATION_ID
        ]
    _save_arch(root, arch)
    scope_path = root / "spec/manual-core-scopes.json"
    scope = json.loads(scope_path.read_bytes())
    scope["optimizer_device_roles"] = [
        row
        for row in scope["optimizer_device_roles"]
        if row["engine_id"] not in {"python_iree", "python_jax"}
    ]
    scope_path.write_bytes(rfc8785.dumps(scope))
    fixture_root = tmp_path / "mutation-fixture"
    fixture_root.mkdir()

    # When: manual_core_mutations runs the unrequired mutation ID against the mutated ARCH-001
    verdict = manual_core_mutations.run_mutation(root, _MUTATION_ID, fixture_root)

    # Then: a mutation ID that no role requires fails closed as NOT_REJECTED
    assert verdict == "NOT_REJECTED"
    assert not any(fixture_root.iterdir())
