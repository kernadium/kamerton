"""Authenticated development tooling policy, outside engine-bound decision inventories."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import cast

import rfc8785
from kamerton_build.strict_json import loads_unique_json

from .coverage_raw_bindings import CoverageArtifactError

_FOLDED_REVISION = 1
_SOURCE_NAMES = frozenset({"KAMERTON_SOURCE_COMMIT", "KAMERTON_SOURCE_TREE"})
_REUSE_FIELDS = frozenset(
    {
        "composition",
        "eligibility",
        "failure_disposition",
        "inputs",
        "release_reuses_parts",
        "scope",
        "selection",
        "source_identity",
        "validation",
    }
)
_REPORT_FIELDS = frozenset({"fresh_full_path", "required_fields", "schema", "verification"})


def _document(content: bytes) -> Mapping[str, object]:
    value = loads_unique_json(content.decode("utf-8"))
    if not isinstance(value, dict) or rfc8785.dumps(value) != content:
        raise CoverageArtifactError("coverage parts annex is not canonical")
    if (
        set(value)
        != {"schema", "revision", "part_reuse", "part_projection_report", "rust_source_environment"}
        or value.get("schema") != "kamerton.coverage-parts-annex/v1"
        or type(value.get("revision")) is not int
        or value["revision"] < 1
    ):
        raise CoverageArtifactError("coverage parts annex fields differ")
    reuse, report, source = (
        value["part_reuse"],
        value["part_projection_report"],
        value["rust_source_environment"],
    )
    if (
        not isinstance(reuse, dict)
        or set(reuse) != _REUSE_FIELDS
        or reuse.get("scope") != "development"
        or reuse.get("release_reuses_parts") is not False
    ):
        raise CoverageArtifactError("coverage parts annex cannot carry release coverage")
    if any(
        not isinstance(reuse[key], str) or not reuse[key]
        for key in _REUSE_FIELDS - {"release_reuses_parts"}
    ):
        raise CoverageArtifactError("coverage parts annex policy values differ")
    if (
        not isinstance(report, dict)
        or set(report) != _REPORT_FIELDS
        or report.get("schema") != "kamerton.coverage-part-report/v1"
        or report.get("fresh_full_path") != "unchanged"
        or report.get("required_fields") != ["schema", "status", "result", "parts", "refusals"]
        or not isinstance(report.get("verification"), str)
        or not report["verification"]
    ):
        raise CoverageArtifactError("coverage parts annex report policy differs")
    if (
        not isinstance(source, dict)
        or set(source) != _SOURCE_NAMES
        or any(not isinstance(item, str) or not item for item in source.values())
    ):
        raise CoverageArtifactError("coverage parts annex source environment differs")
    return cast(Mapping[str, object], value)


def load_parts_annex(root: Path) -> Mapping[str, object]:
    """Read the coverage policy from COV-001; an annex cannot authorize a result."""
    folded = _folded_policy(root)
    if folded is not None:
        return folded
    raise CoverageArtifactError(
        "Current coverage policy is missing. Read the policy from COV-001; "
        "an annex cannot authorize a result."
    )


def _folded_policy(root: Path) -> Mapping[str, object] | None:
    path = root / "spec/decisions/COV-001.json"
    if not path.exists() and not path.is_symlink():
        return None
    if path.is_symlink() or not path.is_file():
        raise CoverageArtifactError("coverage decision is not a regular file")
    value = loads_unique_json(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise CoverageArtifactError("coverage decision is not an object")
    revision = value.get("revision")
    if type(revision) is not int or revision < 1:
        raise CoverageArtifactError("coverage decision revision is invalid")
    if revision != _FOLDED_REVISION:
        return None
    if rfc8785.dumps(value) != path.read_bytes():
        raise CoverageArtifactError("coverage decision is not canonical")
    return _folded_document(value)


def _folded_document(value: Mapping[str, object]) -> Mapping[str, object]:
    execution = value.get("execution")
    evidence = value.get("evidence")
    try:
        if not isinstance(execution, dict) or not isinstance(evidence, dict):
            raise TypeError
        environment = execution["environment"]
        if not isinstance(environment, dict):
            raise TypeError
        rust = environment["rust_coverage_child"]
        if not isinstance(rust, dict):
            raise TypeError
        source = rust["authenticated_local_values"]
        if not isinstance(source, dict):
            raise TypeError
        folded = {
            "schema": "kamerton.coverage-parts-annex/v1",
            "revision": 1,
            "part_reuse": execution["part_reuse"],
            "part_projection_report": evidence["part_projection_report"],
            "rust_source_environment": {name: source[name] for name in _SOURCE_NAMES},
        }
    except (TypeError, KeyError) as error:
        raise CoverageArtifactError("folded coverage policy is incomplete") from error
    return _document(rfc8785.dumps(folded))


def refuse_full_run_annex(root: Path) -> None:
    """Require current policy rather than a retained development-only predecessor."""
    load_parts_annex(root)
