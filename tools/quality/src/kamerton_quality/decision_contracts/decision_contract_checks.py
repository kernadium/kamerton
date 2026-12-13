"""Common decision schemas and the real native .NET layout mutation."""

from __future__ import annotations

import json
import shutil
from collections.abc import Mapping
from pathlib import Path
from typing import Any, cast

import rfc8785

from .decision_contracts import (
    DecisionContractError,
    FileIdentity,
    load_canonical_object,
    require_evidence_files,
    validate_bound_repository,
    validate_common_schema,
)
from .dotnet_design import CONTROL_ID as DOTNET_LAYOUT_CONTROL_ID
from .dotnet_design import MUTATION_ID as DOTNET_LAYOUT_MUTATION_ID
from .dotnet_design import validate_dotnet_package_layout

CONTROL_ID = "DECISION_CONTRACT_CONTROL"
SUPPLEMENTAL_DECISION_IDS = ("PRNG-001",)
MUTATION_IDS = frozenset({DOTNET_LAYOUT_MUTATION_ID})


def validate_supplemental_document(document: Mapping[str, object], decision_id: str) -> None:
    """Apply the common schema without duplicating PRNG laws or numerical KATs."""

    if decision_id not in SUPPLEMENTAL_DECISION_IDS:
        raise DecisionContractError("SUPPLEMENTAL_DECISION_SET", decision_id)
    validate_common_schema(document, decision_id)


def validate_supplemental_decision(
    repository_root: Path, decision_id: str
) -> tuple[str, FileIdentity]:
    if decision_id not in SUPPLEMENTAL_DECISION_IDS:
        raise DecisionContractError("SUPPLEMENTAL_DECISION_SET", decision_id)
    document, identity = load_canonical_object(
        repository_root / f"spec/decisions/{decision_id}.json"
    )
    validate_supplemental_document(document, decision_id)
    require_evidence_files(repository_root, document, decision_id)
    return decision_id, identity


def validate_supplemental_decisions(repository_root: Path) -> Mapping[str, FileIdentity]:
    return dict(
        validate_supplemental_decision(repository_root, decision_id)
        for decision_id in SUPPLEMENTAL_DECISION_IDS
    )


def run_control_observations(repository_root: Path) -> tuple[str, ...]:
    """Check common schemas and the layout against actual native project paths."""

    validate_bound_repository(repository_root)
    validate_supplemental_decisions(repository_root)
    validate_dotnet_package_layout(repository_root)
    return ("DECISION_COMMON_SCHEMA_CONTROL", DOTNET_LAYOUT_CONTROL_ID)


def run_control(repository_root: Path) -> str:
    run_control_observations(repository_root)
    return CONTROL_ID


def _run_dotnet_layout_mutation(copied_root: Path) -> str:
    path = copied_root / "spec/dotnet-package-layout.json"
    document = cast(dict[str, object], json.loads(path.read_bytes()))
    engines = cast(list[dict[str, object]], document["engines"])
    facade_paths = cast(list[object], engines[-1]["facade_paths"])
    facade_paths.pop()
    path.write_bytes(rfc8785.dumps(cast(Any, document)))
    try:
        validate_dotnet_package_layout(copied_root)
    except DecisionContractError as error:
        return error.rule_id
    return "NOT_REJECTED"


def run_mutation(repository_root: Path, mutation_id: str, fixture_root: Path) -> str:
    """Mutate the package layout and check the actual native-project inventory."""

    if mutation_id not in MUTATION_IDS:
        raise ValueError(f"unknown decision mutation: {mutation_id}")
    copied_root = fixture_root / "final"
    shutil.copytree(
        repository_root,
        copied_root,
        ignore=shutil.ignore_patterns(
            ".git",
            ".mypy_cache",
            ".pytest_cache",
            ".ruff_cache",
            ".venv",
            "build",
            "__pycache__",
        ),
    )
    return _run_dotnet_layout_mutation(copied_root)


__all__ = [
    "CONTROL_ID",
    "MUTATION_IDS",
    "SUPPLEMENTAL_DECISION_IDS",
    "run_control",
    "run_control_observations",
    "run_mutation",
    "validate_supplemental_decision",
    "validate_supplemental_decisions",
    "validate_supplemental_document",
]
