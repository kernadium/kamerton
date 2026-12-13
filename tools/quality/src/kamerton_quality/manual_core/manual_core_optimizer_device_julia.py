"""Enforce Julia optimizer-device source roles approved by ARCH-001."""

from __future__ import annotations

import posixpath
import re
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

from ._manual_core_scopes import OptimizerDeviceRole, OptimizerDeviceRoleKind
from .manual_core_optimizer_device_julia_lexical import (
    DYNAMIC_SOURCE,
    IMPORT,
    POLICY_ROOTS,
    QUALIFIED_REFERENCE,
    STATIC_INCLUDE,
    JuliaImportTarget,
    blank,
    lex_julia,
    line_number,
    normalize_reference,
    parse_import_targets,
    reference_is_permitted,
    reference_root,
    reference_uses_adapter,
    reference_uses_policy,
    reserved_adapter,
    reserved_device_program,
    resolve_reference,
)

_DEVICE_IMPORT_ROOTS = frozenset({"Base", "Core", "Kamerton"})


@dataclass(frozen=True, order=True, slots=True)
class JuliaOptimizerDeviceSourceFinding:
    """One deterministic Julia optimizer-device source-boundary failure."""

    rule_id: str
    subject: str
    message: str


@dataclass(frozen=True, slots=True)
class _RoleAssignment:
    roles: tuple[OptimizerDeviceRole, ...]
    kind: OptimizerDeviceRoleKind
    ambiguous: bool


@dataclass(slots=True)
class _ScanContext:
    assignment: _RoleAssignment
    relative: str
    findings: set[JuliaOptimizerDeviceSourceFinding]


def _assignment(
    path: PurePosixPath, roles: tuple[OptimizerDeviceRole, ...]
) -> _RoleAssignment | None:
    matches = [(role, kind) for role in roles if (kind := role.source_kind(path)) is not None]
    if not matches:
        return None
    kinds = {kind for _, kind in matches}
    kind = matches[0][1]
    ambiguous = len(kinds) != 1 or (kind != "host_optimizer" and len(matches) != 1)
    return _RoleAssignment(tuple(role for role, _ in matches), kind, ambiguous)


def _record(
    findings: set[JuliaOptimizerDeviceSourceFinding],
    rule_id: str,
    relative: str,
    line: int,
    message: str,
) -> None:
    findings.add(JuliaOptimizerDeviceSourceFinding(rule_id, f"{relative}:{line}", message))


def _inspect_import(
    target: JuliaImportTarget,
    assignment: _RoleAssignment,
    relative: str,
    line: int,
    findings: set[JuliaOptimizerDeviceSourceFinding],
) -> None:
    if assignment.kind == "host_optimizer":
        if reference_uses_adapter(target.path) or reserved_device_program(
            PurePosixPath(target.path)
        ):
            _record(
                findings,
                "MCORE_OPTIMIZER_DEVICE_HOST_IMPORT",
                relative,
                line,
                "host optimizer imports or re-exports its device program or backend adapter",
            )
        elif any(
            reference_root(target.path) in role.host_forbidden_namespaces
            for role in assignment.roles
        ):
            _record(
                findings,
                "MCORE_OPTIMIZER_DEVICE_HOST_IMPORT",
                relative,
                line,
                "host optimizer references a forbidden runtime or compiler namespace",
            )
        return
    if reference_uses_policy(target.path):
        _record(
            findings,
            "MCORE_OPTIMIZER_DEVICE_POLICY_LEAK",
            relative,
            line,
            "device program or adapter references vendor optimizer policy",
        )
        return
    if assignment.kind == "adapter":
        return
    role = assignment.roles[0]
    if reference_uses_adapter(target.path):
        _record(
            findings,
            "MCORE_OPTIMIZER_DEVICE_PROGRAM_CYCLE",
            relative,
            line,
            "optimizer device program imports its backend adapter",
        )
    elif reference_root(target.path) not in _DEVICE_IMPORT_ROOTS and not reference_is_permitted(
        target.path, role.device_permitted_compiler_namespaces
    ):
        _record(
            findings,
            "MCORE_OPTIMIZER_DEVICE_SCOPE",
            relative,
            line,
            "optimizer device program exceeds its compiler namespace allowlist",
        )


def _inspect_reference(
    reference: str,
    assignment: _RoleAssignment,
    relative: str,
    line: int,
    findings: set[JuliaOptimizerDeviceSourceFinding],
) -> None:
    if assignment.kind == "host_optimizer":
        if reference_uses_adapter(reference) or reserved_device_program(PurePosixPath(reference)):
            _record(
                findings,
                "MCORE_OPTIMIZER_DEVICE_HOST_IMPORT",
                relative,
                line,
                "host optimizer imports or re-exports its device program or backend adapter",
            )
        elif any(
            reference_root(reference) in role.host_forbidden_namespaces for role in assignment.roles
        ):
            _record(
                findings,
                "MCORE_OPTIMIZER_DEVICE_HOST_IMPORT",
                relative,
                line,
                "host optimizer references a forbidden runtime or compiler namespace",
            )
        return
    if reference_uses_policy(reference):
        _record(
            findings,
            "MCORE_OPTIMIZER_DEVICE_POLICY_LEAK",
            relative,
            line,
            "device program or adapter references vendor optimizer policy",
        )
        return
    if assignment.kind == "adapter":
        return
    if reference_uses_adapter(reference):
        _record(
            findings,
            "MCORE_OPTIMIZER_DEVICE_PROGRAM_CYCLE",
            relative,
            line,
            "optimizer device program imports its backend adapter",
        )
        return
    role = assignment.roles[0]
    if reference_root(reference) in role.host_forbidden_namespaces and not reference_is_permitted(
        reference, role.device_permitted_compiler_namespaces
    ):
        _record(
            findings,
            "MCORE_OPTIMIZER_DEVICE_SCOPE",
            relative,
            line,
            "optimizer device program exceeds its compiler namespace allowlist",
        )


def _scan_static_includes(
    code: str,
    commentless: str,
    source_path: PurePosixPath,
    reference_source: list[str],
    context: _ScanContext,
) -> None:
    for matched in STATIC_INCLUDE.finditer(commentless):
        if not code.startswith("include", matched.start()):
            continue
        line = line_number(commentless, matched.start())
        included = PurePosixPath(
            posixpath.normpath((source_path.parent / matched.group("path")).as_posix())
        )
        included_assignment = _assignment(included, context.assignment.roles)
        if (
            included_assignment is None
            or included_assignment.ambiguous
            or included_assignment.kind != context.assignment.kind
        ):
            rule_id = (
                "MCORE_OPTIMIZER_DEVICE_PROGRAM_CYCLE"
                if context.assignment.kind == "device_program" and reserved_adapter(included)
                else "MCORE_OPTIMIZER_DEVICE_HOST_IMPORT"
                if context.assignment.kind == "host_optimizer"
                else "MCORE_OPTIMIZER_DEVICE_SCOPE"
            )
            _record(
                context.findings,
                rule_id,
                context.relative,
                line,
                "Julia include crosses its authenticated optimizer-device source role",
            )
        blank(reference_source, matched.start(), matched.end())


def _scan_imports(
    code: str,
    reference_source: list[str],
    context: _ScanContext,
) -> dict[str, str]:
    aliases: dict[str, str] = {}
    for matched in IMPORT.finditer(code):
        targets = parse_import_targets(matched.group(2))
        line = line_number(code, matched.start())
        if targets is None:
            rule_id = (
                "MCORE_OPTIMIZER_DEVICE_HOST_IMPORT"
                if context.assignment.kind == "host_optimizer"
                else "MCORE_OPTIMIZER_DEVICE_SCOPE"
            )
            _record(
                context.findings,
                rule_id,
                context.relative,
                line,
                "Julia import is not statically classifiable",
            )
        else:
            for target in targets:
                aliases[target.alias] = target.path
                _inspect_import(
                    target,
                    context.assignment,
                    context.relative,
                    line,
                    context.findings,
                )
        blank(reference_source, matched.start(), matched.end())
    return aliases


def _scan_references(
    code: str,
    reference_source: list[str],
    aliases: dict[str, str],
    context: _ScanContext,
) -> None:
    joined_source = "".join(reference_source)
    masked_references = list(joined_source)
    for matched in QUALIFIED_REFERENCE.finditer(joined_source):
        reference = resolve_reference(normalize_reference(matched.group()), aliases)
        _inspect_reference(
            reference,
            context.assignment,
            context.relative,
            line_number(code, matched.start()),
            context.findings,
        )
        blank(masked_references, matched.start(), matched.end())
    remaining = "".join(masked_references)
    watched_roots = set().union(
        *(set(role.host_forbidden_namespaces) for role in context.assignment.roles)
    )
    if context.assignment.kind != "host_optimizer":
        watched_roots.update(POLICY_ROOTS)
    for root in sorted(watched_roots):
        for matched in re.finditer(rf"\b{re.escape(root)}\b", remaining):
            _inspect_reference(
                root,
                context.assignment,
                context.relative,
                line_number(code, matched.start()),
                context.findings,
            )


def _scan_assigned_source(
    source: str,
    source_path: PurePosixPath,
    assignment: _RoleAssignment,
    relative: str,
) -> tuple[JuliaOptimizerDeviceSourceFinding, ...]:
    findings: set[JuliaOptimizerDeviceSourceFinding] = set()
    context = _ScanContext(assignment, relative, findings)
    code, commentless, valid, interpolation_offset = lex_julia(source)
    if not valid:
        rule_id = (
            "MCORE_OPTIMIZER_DEVICE_HOST_IMPORT"
            if assignment.kind == "host_optimizer"
            else "MCORE_OPTIMIZER_DEVICE_SCOPE"
        )
        _record(findings, rule_id, relative, 1, "Julia source is not lexically closed")
        return tuple(sorted(findings))
    if interpolation_offset is not None:
        rule_id = (
            "MCORE_OPTIMIZER_DEVICE_HOST_IMPORT"
            if assignment.kind == "host_optimizer"
            else "MCORE_OPTIMIZER_DEVICE_SCOPE"
        )
        _record(
            findings,
            rule_id,
            relative,
            line_number(source, interpolation_offset),
            "parenthesized Julia string interpolation is not statically classifiable",
        )
        return tuple(sorted(findings))
    reference_source = list(code)
    _scan_static_includes(
        code,
        commentless,
        source_path,
        reference_source,
        context,
    )
    aliases = _scan_imports(code, reference_source, context)
    _scan_references(code, reference_source, aliases, context)
    for matched in DYNAMIC_SOURCE.finditer("".join(reference_source)):
        rule_id = (
            "MCORE_OPTIMIZER_DEVICE_HOST_IMPORT"
            if assignment.kind == "host_optimizer"
            else "MCORE_OPTIMIZER_DEVICE_SCOPE"
        )
        _record(
            findings,
            rule_id,
            relative,
            line_number(code, matched.start()),
            "optimizer device roles forbid dynamic source or module loading",
        )
    return tuple(sorted(findings))


def registered_julia_optimizer_findings(
    repository_root: Path, source_paths: tuple[Path, ...], roles: tuple[OptimizerDeviceRole, ...]
) -> tuple[JuliaOptimizerDeviceSourceFinding, ...]:
    """Check the complete source inventory as well as the contents of each selected file."""
    observed = {PurePosixPath(path.relative_to(repository_root)) for path in source_paths}
    required = {
        path
        for role in roles
        if role.projection_id == "julia"
        for path in role.explicit_source_files
    }
    missing = (
        JuliaOptimizerDeviceSourceFinding(
            "MCORE_OPTIMIZER_DEVICE_SCOPE",
            path.as_posix(),
            "registered Julia optimizer source is missing",
        )
        for path in required - observed
    )
    return tuple(
        sorted((*missing, *optimizer_device_julia_findings(repository_root, source_paths, roles)))
    )


def optimizer_device_julia_findings(
    repository_root: Path,
    source_paths: tuple[Path, ...],
    roles: tuple[OptimizerDeviceRole, ...],
) -> tuple[JuliaOptimizerDeviceSourceFinding, ...]:
    """Return Julia optimizer-device role violations without executing source."""

    julia_roles = tuple(role for role in roles if role.projection_id == "julia")
    findings: set[JuliaOptimizerDeviceSourceFinding] = set()
    for path in source_paths:
        relative_path = PurePosixPath(path.relative_to(repository_root).as_posix())
        relative = relative_path.as_posix()
        assignment = _assignment(relative_path, julia_roles)
        if assignment is None:
            if reserved_device_program(relative_path) or reserved_adapter(relative_path):
                findings.add(
                    JuliaOptimizerDeviceSourceFinding(
                        "MCORE_OPTIMIZER_DEVICE_SCOPE",
                        relative,
                        "optimizer device source has no registered consumer role",
                    )
                )
            continue
        if assignment.ambiguous or len({role.projection_id for role in assignment.roles}) != 1:
            findings.add(
                JuliaOptimizerDeviceSourceFinding(
                    "MCORE_OPTIMIZER_DEVICE_SCOPE",
                    relative,
                    "optimizer device source has ambiguous registered roles",
                )
            )
            continue
        if path.is_symlink() or not path.is_file():
            findings.add(
                JuliaOptimizerDeviceSourceFinding(
                    "MCORE_OPTIMIZER_DEVICE_SCOPE",
                    relative,
                    "optimizer device source is not a regular unaliased file",
                )
            )
            continue
        try:
            source = path.read_text(encoding="utf-8", errors="strict")
        except OSError, UnicodeError:
            findings.add(
                JuliaOptimizerDeviceSourceFinding(
                    "MCORE_OPTIMIZER_DEVICE_SCOPE",
                    relative,
                    "optimizer device source is not authenticated UTF-8 Julia source",
                )
            )
            continue
        source_findings = _scan_assigned_source(source, relative_path, assignment, relative)
        if (
            assignment.kind == "device_program"
            and not source_findings
            and relative not in assignment.roles[0].static_program_bindings
        ):
            findings.add(
                JuliaOptimizerDeviceSourceFinding(
                    "MCORE_OPTIMIZER_DEVICE_SCOPE",
                    relative,
                    "optimizer device program has no exact static registry binding",
                )
            )
        else:
            findings.update(source_findings)
    return tuple(sorted(findings))


__all__: list[str] = []
