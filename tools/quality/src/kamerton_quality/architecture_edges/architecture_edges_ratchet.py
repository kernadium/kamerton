"""Explicit, reviewed per-family architecture allowances; never update them during a check.

Identities count the existing scanner's occurrences before report deduplication. Line movement
is immaterial; replacing a dependency with an identical one elsewhere in the same file is not
distinguishable. Report-only C++ findings remain separate; the new diagnostic
unit has no allowance. Exact counts are required in both directions, so a repair must remove
its stale allowance in the same reviewed change.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass
from pathlib import Path, PurePosixPath
from typing import cast

from kamerton_build.strict_json import StrictJsonError, load_unique_json

from ..source_ownership.source_ownership_roots import HARDWARE_LIMITS_COMPONENT_ID
from .architecture_edges_model import RULE_IDS, ArchitectureEdgeError, EdgeFinding

BASELINE_PATH = Path("spec/architecture-baseline.json")
_SCHEMA = "kamerton-architecture-baseline-v1"
_PROJECTIONS = frozenset({"csharp_dotnet", "julia", "mojo", "python", "registry", "rust"})
_IDENTITY_FIELDS = frozenset(
    {
        "unit_id",
        "projection_id",
        "rule_id",
        "path",
        "source_role",
        "target_kind",
        "target_name",
        "target_role",
    }
)


@dataclass(frozen=True, order=True, slots=True)
class FindingIdentity:
    unit_id: str
    projection_id: str
    rule_id: str
    path: str
    source_role: str
    target_kind: str
    target_name: str
    target_role: str


def finding_identity(unit_id: str, projection_id: str, finding: EdgeFinding) -> FindingIdentity:
    """Expose typed scanner data, without parsing a diagnostic or using its line number."""

    target = finding.target
    return FindingIdentity(
        unit_id,
        projection_id,
        finding.rule_id,
        finding.path,
        finding.source_role or "unclassified",
        target.kind if target is not None else "source_classification",
        target.name if target is not None else finding.path,
        target.role if target is not None else "",
    )


def _counts(identities: Iterable[FindingIdentity]) -> Counter[FindingIdentity]:
    # The new diagnostic requires its strict gate; the C++ report-only
    # profile is unchanged. No C++ allowance row is admitted by the existing schema.
    return Counter(
        identity
        for identity in identities
        if identity.projection_id != "cpp"
        or identity.unit_id == f"cpp_shared:{HARDWARE_LIMITS_COMPONENT_ID}"
    )


def baseline_document(
    identities: Iterable[FindingIdentity], source_tree: str
) -> Mapping[str, object]:
    """Render for an explicit reviewed baseline generation, not for gate-time writes."""

    return {
        "schema": _SCHEMA,
        "source_tree": source_tree,
        "findings": [
            {**asdict(identity), "count": count}
            for identity, count in sorted(_counts(identities).items())
        ],
    }


def _object(value: object, fields: frozenset[str], label: str) -> Mapping[str, object]:
    if not isinstance(value, dict) or value.keys() != fields:
        raise ArchitectureEdgeError(f"architecture baseline {label} fields differ")
    return cast(Mapping[str, object], value)


def _identity(row: Mapping[str, object]) -> FindingIdentity:
    values: dict[str, str] = {}
    for field in _IDENTITY_FIELDS:
        value = row[field]
        if (
            not isinstance(value, str)
            or (not value and field != "target_role")
            or value.strip() != value
        ):
            raise ArchitectureEdgeError(f"architecture baseline {field} is invalid")
        values[field] = value
    _validate_path(values["path"])
    if values["projection_id"] not in _PROJECTIONS or values["rule_id"] not in RULE_IDS:
        raise ArchitectureEdgeError("architecture baseline projection or rule is incompatible")
    return FindingIdentity(**values)


def _validate_path(path: str) -> None:
    if (
        path == "."
        or "\\" in path
        or PurePosixPath(path).is_absolute()
        or ".." in PurePosixPath(path).parts
        or PurePosixPath(path).as_posix() != path
    ):
        raise ArchitectureEdgeError(
            "architecture baseline path is not normalized repository-relative"
        )


def load_baseline(path: Path) -> Counter[FindingIdentity]:
    """Reject missing, malformed and incompatible allowances, including duplicated rows."""

    try:
        document = load_unique_json(path)
    except StrictJsonError as error:
        raise ArchitectureEdgeError(f"architecture baseline: {error}") from error
    rows = _rows(document)
    counts: Counter[FindingIdentity] = Counter()
    for value in rows:
        row = _object(value, _IDENTITY_FIELDS | {"count"}, "finding")
        identity = _identity(row)
        count = row["count"]
        if type(count) is not int or count <= 0:
            raise ArchitectureEdgeError("architecture baseline count is not a positive integer")
        if identity in counts:
            raise ArchitectureEdgeError("architecture baseline repeats a finding identity")
        counts[identity] = count
    return counts


def _rows(document: object) -> list[object]:
    header = _object(document, frozenset({"schema", "source_tree", "findings"}), "header")
    if header["schema"] != _SCHEMA:
        raise ArchitectureEdgeError("architecture baseline schema is incompatible")
    tree = header["source_tree"]
    if not isinstance(tree, str) or re.fullmatch(r"[0-9a-f]{40}", tree) is None:
        raise ArchitectureEdgeError("architecture baseline source_tree is invalid")
    rows = header["findings"]
    if not isinstance(rows, list):
        raise ArchitectureEdgeError("architecture baseline findings is not a list")
    return rows


def compare_baseline(
    identities: Iterable[FindingIdentity], known: Mapping[FindingIdentity, int]
) -> tuple[str, ...]:
    """Refuse new/increased findings and stale allowances; never refresh the known list."""

    actual = _counts(identities)
    differences: list[str] = []
    for identity in sorted(actual.keys() | known.keys()):
        observed, expected = actual[identity], known.get(identity, 0)
        if observed == expected:
            continue
        category = "new/increased" if observed > expected else "stale"
        differences.append(
            f"architecture {category}: {identity.projection_id}/{identity.unit_id} "
            f"{identity.rule_id} {identity.path} {identity.source_role} -> "
            f"{identity.target_kind}:{identity.target_name}:{identity.target_role}; "
            f"observed={observed}, known={expected}"
        )
    return tuple(differences)


__all__ = [
    "BASELINE_PATH",
    "FindingIdentity",
    "baseline_document",
    "compare_baseline",
    "finding_identity",
    "load_baseline",
]
