"""Enforce C++ optimizer-device source roles approved by ARCH-001."""

from __future__ import annotations

import re
from pathlib import Path, PurePosixPath

from ..source_ownership.source_ownership_roots import CPP_SOURCE_SUFFIXES
from ._manual_core_scopes import OptimizerDeviceRole, OptimizerDeviceRoleKind
from .manual_core_optimizer_device import OptimizerDeviceSourceFinding
from .manual_core_optimizer_device_hip import (
    HIP_ADAPTER_POLICY_REFERENCE,
    hip_entry_findings,
    hip_launch_findings,
    hip_program_findings,
    is_hip_role,
    without_own_engine_namespace,
)

_INCLUDE = re.compile(r'^\s*#\s*include\s*([<"])([^>"]+)[>"]\s*(?://.*)?$')
_MACRO_INCLUDE = re.compile(r"^\s*#\s*include\b")
_HOST_RUNTIME_REFERENCE = re.compile(r"\b(?:Kokkos\b|hip[A-Za-z0-9_]*\b)", flags=re.ASCII)
_COMPILER_NAMESPACE_ALIAS = re.compile(
    r"\bnamespace\s+[A-Za-z_]\w*\s*=\s*Kokkos\s*;|"
    r"\busing\s+namespace\s+Kokkos\s*;",
    flags=re.ASCII,
)
_DEVICE_RUNTIME_REFERENCE = re.compile(
    r"\bKokkos\s*::\s*(?:ScopeGuard|View|create_mirror_view(?:_and_copy)?|"
    r"deep_copy|fence|finalize|initialize|parallel_for|parallel_reduce|"
    r"parallel_scan|view_alloc)\b"
)
_POLICY_REFERENCE = re.compile(
    r"\b(?:AdamW|OptimizerConfiguration|OptimizerState|OptimizerVariant|"
    r"hybrid_blockwise_adamw8bit|optax|q8_eligible|rocblas|hipblas)\b",
    flags=re.IGNORECASE,
)
_DYNAMIC_PROGRAM_REFERENCE = re.compile(
    r"\b(?:dlopen|dlsym|std\s*::\s*function)\b|"
    r"\(\s*\*\s*[A-Za-z_]\w*\s*\)\s*\("
)
_NON_CODE = re.compile(
    r"(?P<number>\b[0-9](?:[eEpP][+-]|[a-zA-Z_0-9.]|'[a-zA-Z_0-9])*)|"
    r"//[^\n]*|/\*.*?\*/|\"(?:\\.|[^\"\\])*\"|'(?:\\.|[^'\\])*'",
    flags=re.DOTALL,
)


def _reserved_device_program(path: PurePosixPath) -> bool:
    parts = path.parts
    return any(
        parts[index : index + 2] in {("optim", "device_program"), ("optimizer", "device_program")}
        for index in range(len(parts) - 1)
    )


def _source_role(
    path: PurePosixPath, roles: tuple[OptimizerDeviceRole, ...]
) -> tuple[OptimizerDeviceRole, OptimizerDeviceRoleKind] | None:
    matches = [
        (role, kind)
        for role in roles
        if role.projection_id == "cpp" and (kind := role.source_kind(path)) is not None
    ]
    return matches[0] if len(matches) == 1 else None


def _blank(match: re.Match[str]) -> str:
    if match.group("number") is not None:  # Numeric digit separators are code, not quotes.
        return match.group()
    return "".join("\n" if value == "\n" else " " for value in match.group())


def _without_comments_and_literals(source: str) -> str:
    return _NON_CODE.sub(_blank, source)


def _line_number(source: str, offset: int) -> int:
    return source.count("\n", 0, offset) + 1


def _matching_findings(
    rule_id: str,
    relative: str,
    source: str,
    pattern: re.Pattern[str],
    message: str,
) -> tuple[OptimizerDeviceSourceFinding, ...]:
    return tuple(
        OptimizerDeviceSourceFinding(
            rule_id, f"{relative}:{_line_number(source, match.start())}", message
        )
        for match in pattern.finditer(source)
    )


def _bindings_for(role: OptimizerDeviceRole, relative: PurePosixPath) -> tuple[str, ...]:
    prefix = relative.as_posix() + "#"
    return tuple(
        binding[len(prefix) :]
        for binding in role.static_program_bindings
        if binding.startswith(prefix)
    )


def _inspect_includes(
    role: OptimizerDeviceRole,
    kind: OptimizerDeviceRoleKind,
    relative: PurePosixPath,
    source: str,
    findings: set[OptimizerDeviceSourceFinding],
) -> None:
    for line_number, line in enumerate(source.splitlines(), 1):
        if _MACRO_INCLUDE.match(line) is None:
            continue
        match = _INCLUDE.fullmatch(line)
        if match is None:
            findings.add(
                OptimizerDeviceSourceFinding(
                    "MCORE_OPTIMIZER_DEVICE_SCOPE",
                    f"{relative.as_posix()}:{line_number}",
                    "optimizer device roles forbid computed or malformed includes",
                )
            )
            continue
        header = match.group(2)
        compiler_header = header.startswith("Kokkos")
        hip_header = header == "hip" or header.startswith("hip/")
        backend_header = "backend" in PurePosixPath(header).parts
        program_header = "device_program" in PurePosixPath(header).parts
        if kind == "host_optimizer" and (
            compiler_header or hip_header or backend_header or program_header
        ):
            findings.add(
                OptimizerDeviceSourceFinding(
                    "MCORE_OPTIMIZER_DEVICE_HOST_IMPORT",
                    f"{relative.as_posix()}:{line_number}",
                    "host optimizer includes its compiler runtime, device program, or adapter",
                )
            )
        elif kind == "device_program":
            # ARCH-001 HIP lists hip/hip_runtime.h itself; every other hip/ header stays a cycle.
            permitted = header in role.device_permitted_compiler_namespaces
            if backend_header or (hip_header and not permitted):
                findings.add(
                    OptimizerDeviceSourceFinding(
                        "MCORE_OPTIMIZER_DEVICE_PROGRAM_CYCLE",
                        f"{relative.as_posix()}:{line_number}",
                        "optimizer device program includes its backend adapter or vendor runtime",
                    )
                )
            elif compiler_header and not permitted:
                findings.add(
                    OptimizerDeviceSourceFinding(
                        "MCORE_OPTIMIZER_DEVICE_SCOPE",
                        f"{relative.as_posix()}:{line_number}",
                        "optimizer device program exceeds its compiler-header allowlist",
                    )
                )


def _host_findings(
    role: OptimizerDeviceRole, relative_text: str, code: str
) -> tuple[OptimizerDeviceSourceFinding, ...]:
    return _matching_findings(
        "MCORE_OPTIMIZER_DEVICE_HOST_IMPORT",
        relative_text,
        without_own_engine_namespace(role, code),
        _HOST_RUNTIME_REFERENCE,
        "host optimizer references a forbidden compiler or vendor runtime",
    )


def _program_boundary_findings(
    relative_text: str, code: str
) -> tuple[OptimizerDeviceSourceFinding, ...]:
    return (
        *_matching_findings(
            "MCORE_OPTIMIZER_DEVICE_SCOPE",
            relative_text,
            code,
            _COMPILER_NAMESPACE_ALIAS,
            "optimizer device program aliases its compiler namespace",
        ),
        *_matching_findings(
            "MCORE_OPTIMIZER_DEVICE_SCOPE",
            relative_text,
            code,
            _DEVICE_RUNTIME_REFERENCE,
            "optimizer device program performs adapter-owned runtime work",
        ),
        *_matching_findings(
            "MCORE_OPTIMIZER_DEVICE_POLICY_LEAK",
            relative_text,
            code,
            _POLICY_REFERENCE,
            "optimizer device program calls or names vendor/policy optimizer machinery",
        ),
        *_matching_findings(
            "MCORE_OPTIMIZER_DEVICE_PROGRAM_CYCLE",
            relative_text,
            code,
            _DYNAMIC_PROGRAM_REFERENCE,
            "optimizer device program is dynamically selected or calls its adapter",
        ),
    )


def _unbound_program(relative_text: str) -> OptimizerDeviceSourceFinding:
    return OptimizerDeviceSourceFinding(
        "MCORE_OPTIMIZER_DEVICE_SCOPE",
        relative_text,
        "optimizer device program has no exact static registry binding",
    )


def _type_binding_findings(
    bindings: tuple[str, ...], relative_text: str, code: str
) -> tuple[OptimizerDeviceSourceFinding, ...]:
    findings: list[OptimizerDeviceSourceFinding] = []
    if not bindings:
        findings.append(_unbound_program(relative_text))
    for binding in bindings:
        symbol = binding.rsplit("::", 1)[-1]
        declaration = re.compile(rf"\b(?:class|struct)\s+{re.escape(symbol)}\b")
        if declaration.search(code) is None:
            findings.append(
                OptimizerDeviceSourceFinding(
                    "MCORE_OPTIMIZER_DEVICE_SCOPE",
                    relative_text,
                    f"registered optimizer device symbol {binding} is absent",
                )
            )
    return tuple(findings)


def _program_findings(
    role: OptimizerDeviceRole,
    relative: PurePosixPath,
    code: str,
    findings: set[OptimizerDeviceSourceFinding],
) -> None:
    relative_text = relative.as_posix()
    bindings = _bindings_for(role, relative)
    findings.update(_program_boundary_findings(relative_text, code))
    if not is_hip_role(role):
        findings.update(_type_binding_findings(bindings, relative_text, code))
        return
    findings.update(hip_program_findings(relative_text, code))
    # As in the Python scan, a concrete boundary violation supersedes the generic
    # binding checks, so every registered HIP mutation isolates its own rule identifier.
    if findings:
        return
    if not bindings and relative not in role.data_only_program_files:
        findings.add(_unbound_program(relative_text))
        return
    findings.update(hip_entry_findings(relative_text, code, bindings))


def _adapter_findings(
    role: OptimizerDeviceRole, relative_text: str, code: str
) -> tuple[OptimizerDeviceSourceFinding, ...]:
    policy = HIP_ADAPTER_POLICY_REFERENCE if is_hip_role(role) else _POLICY_REFERENCE
    return (
        *_matching_findings(
            "MCORE_OPTIMIZER_DEVICE_POLICY_LEAK",
            relative_text,
            code,
            policy,
            "backend adapter imports optimizer policy or vendor optimizer machinery",
        ),
        *_matching_findings(
            "MCORE_OPTIMIZER_DEVICE_PROGRAM_CYCLE",
            relative_text,
            code,
            _DYNAMIC_PROGRAM_REFERENCE,
            "backend adapter accepts dynamic optimizer program selection",
        ),
    )


def _inspect_source(
    role: OptimizerDeviceRole,
    kind: OptimizerDeviceRoleKind,
    relative: PurePosixPath,
    source: str,
) -> tuple[OptimizerDeviceSourceFinding, ...]:
    findings: set[OptimizerDeviceSourceFinding] = set()
    relative_text = relative.as_posix()
    _inspect_includes(role, kind, relative, source, findings)
    code = _without_comments_and_literals(source)
    if kind == "host_optimizer":
        findings.update(_host_findings(role, relative_text, code))
    elif kind == "device_program":
        _program_findings(role, relative, code, findings)
    else:
        findings.update(_adapter_findings(role, relative_text, code))
    return tuple(sorted(findings))


def _inspect_path(
    repository_root: Path,
    path: Path,
    roles: tuple[OptimizerDeviceRole, ...],
) -> tuple[
    tuple[OptimizerDeviceSourceFinding, ...],
    OptimizerDeviceRole | None,
    OptimizerDeviceRoleKind | None,
    str | None,
    str | None,
]:
    relative = PurePosixPath(path.relative_to(repository_root).as_posix())
    assigned = _source_role(relative, roles)
    if assigned is None:
        finding = (
            OptimizerDeviceSourceFinding(
                "MCORE_OPTIMIZER_DEVICE_SCOPE",
                relative.as_posix(),
                "optimizer device program source has no registered consumer role",
            ),
        )
        return (finding if _reserved_device_program(relative) else ()), None, None, None, None
    role, kind = assigned
    if path.is_symlink() or not path.is_file():
        return (
            (
                OptimizerDeviceSourceFinding(
                    "MCORE_OPTIMIZER_DEVICE_SCOPE",
                    relative.as_posix(),
                    "optimizer device source is not a regular unaliased file",
                ),
            ),
            role,
            kind,
            relative.as_posix(),
            None,
        )
    try:
        source = path.read_text(encoding="utf-8", errors="strict")
    except OSError, UnicodeError:
        return (
            (
                OptimizerDeviceSourceFinding(
                    "MCORE_OPTIMIZER_DEVICE_SCOPE",
                    relative.as_posix(),
                    "optimizer device source is not authenticated UTF-8 C++ text",
                ),
            ),
            role,
            kind,
            relative.as_posix(),
            None,
        )
    return _inspect_source(role, kind, relative, source), role, kind, relative.as_posix(), source


def _static_binding_findings(
    role: OptimizerDeviceRole,
    adapter_sources: tuple[str, ...],
    present_program_paths: frozenset[str],
) -> tuple[OptimizerDeviceSourceFinding, ...]:
    adapter_code = _without_comments_and_literals("\n".join(adapter_sources))
    findings: list[OptimizerDeviceSourceFinding] = []
    for binding in role.static_program_bindings:
        logical_path, separator, qualified_symbol = binding.partition("#")
        if not separator or logical_path not in present_program_paths:
            continue
        symbol = qualified_symbol.rsplit("::", 1)[-1]
        pattern = re.compile(rf"\bdevice_program\s*::\s*{re.escape(symbol)}\b")
        if pattern.search(adapter_code) is None:
            findings.append(
                OptimizerDeviceSourceFinding(
                    "MCORE_OPTIMIZER_DEVICE_SCOPE",
                    logical_path,
                    "registered optimizer device symbol "
                    f"{qualified_symbol} has no static adapter binding",
                )
            )
    return tuple(findings)


def _role_source_findings(
    role: OptimizerDeviceRole,
    adapters: tuple[tuple[str, str], ...],
    programs: tuple[tuple[str, str], ...],
    present_program_paths: frozenset[str],
) -> tuple[OptimizerDeviceSourceFinding, ...]:
    findings: tuple[OptimizerDeviceSourceFinding, ...] = ()
    if adapters:
        sources = tuple(source for _, source in adapters)
        findings = _static_binding_findings(role, sources, present_program_paths)
    if not is_hip_role(role):
        return findings
    return (
        *findings,
        *hip_launch_findings(
            role.static_program_bindings,
            tuple((path, _without_comments_and_literals(text)) for path, text in programs),
            tuple((path, _without_comments_and_literals(text)) for path, text in adapters),
        ),
    )


def optimizer_device_cpp_findings(
    repository_root: Path,
    source_paths: tuple[Path, ...],
    roles: tuple[OptimizerDeviceRole, ...],
) -> tuple[OptimizerDeviceSourceFinding, ...]:
    """Return exact C++ optimizer-device role violations without compiling source."""

    findings: set[OptimizerDeviceSourceFinding] = set()
    role_files: dict[tuple[str, OptimizerDeviceRoleKind], list[tuple[str, str]]] = {}
    for path in source_paths:
        if path.suffix not in CPP_SOURCE_SUFFIXES:
            continue
        inspected, role, kind, relative, source = _inspect_path(repository_root, path, roles)
        findings.update(inspected)
        if role is None or kind is None or relative is None or source is None:
            continue
        role_files.setdefault((role.engine_id, kind), []).append((relative, source))

    present_program_paths = frozenset(
        relative
        for (_, kind), files in role_files.items()
        if kind == "device_program"
        for relative, _ in files
    )
    for role in roles:
        if role.projection_id == "cpp":
            family = role.engine_id
            findings.update(
                _role_source_findings(
                    role,
                    tuple(role_files.get((family, "adapter"), ())),
                    tuple(role_files.get((family, "device_program"), ())),
                    present_program_paths,
                )
            )
    return tuple(sorted(findings))


__all__: list[str] = []
