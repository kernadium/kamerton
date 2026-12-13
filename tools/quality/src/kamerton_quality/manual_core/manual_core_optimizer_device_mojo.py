# cohesive Mojo role checker; owner=quality tools
"""Enforce Mojo optimizer-device source roles approved by ARCH-001."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

from ._manual_core_scopes import OptimizerDeviceRole, OptimizerDeviceRoleKind
from .manual_core_optimizer_device import has_reserved_device_program_folder

_IDENTIFIER = r"[A-Za-z_][A-Za-z0-9_]*"
_MODULE = rf"{_IDENTIFIER}(?:\.{_IDENTIFIER})*"
_TOP_LEVEL_DEF = re.compile(rf"(?m)^def\s+(?P<name>{_IDENTIFIER})\s*\(")
_RUNTIME_REFERENCE = re.compile(
    r"\b(?:DeviceBuffer|DeviceContext|HostBuffer|enqueue_copy|enqueue_create_buffer|"
    r"enqueue_create_host_buffer|enqueue_function|synchronize)\b"
)
_STATIC_LAUNCH = re.compile(rf"\benqueue_function\s*\[\s*(?P<name>{_IDENTIFIER})\s*\]")
_VENDOR_ROOTS = frozenset({"burn", "flux", "jax", "max", "optimisers", "optax", "torch", "triton"})
_POLICY_SEGMENTS = frozenset(
    {"adam", "adamw", "adamw32", "autodiff", "autograd", "optim", "optimizer", "optimizers"}
)


@dataclass(frozen=True, order=True, slots=True)
class MojoOptimizerDeviceSourceFinding:
    """One deterministic Mojo optimizer-device source-boundary failure."""

    rule_id: str
    subject: str
    message: str


@dataclass(frozen=True, slots=True)
class _Assignment:
    role: OptimizerDeviceRole
    kind: OptimizerDeviceRoleKind


@dataclass(frozen=True, slots=True)
class _ImportReference:
    reference: str
    line: int


def _string_end(source: str, start: int) -> int:
    quote = source[start]
    delimiter = quote * 3 if source.startswith(quote * 3, start) else quote
    cursor = start + len(delimiter)
    escaped = False
    while cursor < len(source):
        if delimiter == quote and not escaped and source[cursor] == quote:
            return cursor + 1
        if delimiter != quote and source.startswith(delimiter, cursor):
            return cursor + len(delimiter)
        escaped = delimiter == quote and source[cursor] == "\\" and not escaped
        cursor += 1
    return cursor


def _blank_non_code(source: str) -> str:
    """Blank comments and string contents while preserving offsets and newlines."""

    result = list(source)
    index = 0
    while index < len(source):
        if source[index] == "#":
            end = source.find("\n", index)
            end = len(source) if end < 0 else end
        elif source[index] in {"'", '"'}:
            end = _string_end(source, index)
        else:
            index += 1
            continue
        for offset in range(index, end):
            if result[offset] != "\n":
                result[offset] = " "
        index = end
    return "".join(result)


def _line_number(source: str, offset: int) -> int:
    return source.count("\n", 0, offset) + 1


def _module_matches(reference: str, namespace: str) -> bool:
    return reference == namespace or reference.startswith(f"{namespace}.")


def _uses_policy(reference: str) -> bool:
    segments = tuple(part.lower() for part in reference.split(".") if part)
    return (
        bool(segments)
        and segments[0] in _VENDOR_ROOTS
        and any(segment in _POLICY_SEGMENTS or segment.startswith("adamw") for segment in segments)
    )


def _uses_adapter(reference: str) -> bool:
    segments = tuple(part for part in reference.split(".") if part)
    return "_internal" in segments or (
        "engine" in segments and any(part.endswith("adapter") for part in segments)
    )


def _assignment(path: PurePosixPath, roles: tuple[OptimizerDeviceRole, ...]) -> _Assignment | None:
    matches = [
        _Assignment(role, kind)
        for role in roles
        if role.projection_id == "mojo" and (kind := role.source_kind(path)) is not None
    ]
    return matches[0] if len(matches) == 1 else None


def _import_statements(code: str) -> tuple[tuple[str, int], ...]:
    statements: list[tuple[str, int]] = []
    lines = code.splitlines(keepends=True)
    offset = 0
    index = 0
    while index < len(lines):
        stripped = lines[index].lstrip()
        if not stripped.startswith(("from ", "import ")):
            offset += len(lines[index])
            index += 1
            continue
        start = offset + len(lines[index]) - len(stripped)
        pieces = [stripped]
        balance = stripped.count("(") - stripped.count(")")
        offset += len(lines[index])
        index += 1
        while index < len(lines) and (balance > 0 or pieces[-1].rstrip().endswith("\\")):
            pieces.append(lines[index])
            balance += lines[index].count("(") - lines[index].count(")")
            offset += len(lines[index])
            index += 1
        statements.append(("".join(pieces).strip(), _line_number(code, start)))
    return tuple(statements)


def _imports(code: str) -> tuple[tuple[_ImportReference, ...], bool]:
    references: list[_ImportReference] = []
    malformed = False
    for statement, line in _import_statements(code):
        compact = " ".join(statement.replace("\\\n", " ").split())
        from_match = re.fullmatch(
            rf"from\s+(?P<module>{_MODULE})\s+import\s+(?P<names>.+)", compact
        )
        if from_match is not None:
            module = from_match.group("module")
            names = from_match.group("names").strip().removeprefix("(").removesuffix(")")
            if not names or "*" in names:
                malformed = True
                continue
            for raw_name in names.split(","):
                if not raw_name.strip():
                    continue
                name = raw_name.strip().split()[0]
                if re.fullmatch(_IDENTIFIER, name) is None:
                    malformed = True
                    continue
                references.append(_ImportReference(f"{module}.{name}", line))
            continue
        import_match = re.fullmatch(r"import\s+(?P<modules>.+)", compact)
        if import_match is None:
            malformed = True
            continue
        for raw_module in import_match.group("modules").split(","):
            module = raw_module.strip().split()[0] if raw_module.strip() else ""
            if re.fullmatch(_MODULE, module) is None:
                malformed = True
                continue
            references.append(_ImportReference(module, line))
    return tuple(references), malformed


def _record(
    findings: set[MojoOptimizerDeviceSourceFinding],
    rule_id: str,
    relative: str,
    line: int,
    message: str,
) -> None:
    findings.add(MojoOptimizerDeviceSourceFinding(rule_id, f"{relative}:{line}", message))


def _inspect_reference(
    reference: _ImportReference,
    assignment: _Assignment,
    relative: str,
    findings: set[MojoOptimizerDeviceSourceFinding],
) -> None:
    role = assignment.role
    if assignment.kind == "host_optimizer":
        if _uses_adapter(reference.reference) or ".device_program." in reference.reference:
            _record(
                findings,
                "MCORE_OPTIMIZER_DEVICE_HOST_IMPORT",
                relative,
                reference.line,
                "host optimizer imports its device program or MAX adapter",
            )
        elif any(
            _module_matches(reference.reference, namespace)
            for namespace in role.host_forbidden_namespaces
        ):
            _record(
                findings,
                "MCORE_OPTIMIZER_DEVICE_HOST_IMPORT",
                relative,
                reference.line,
                "host optimizer imports a forbidden compiler or runtime namespace",
            )
        return
    if _uses_policy(reference.reference):
        _record(
            findings,
            "MCORE_OPTIMIZER_DEVICE_POLICY_LEAK",
            relative,
            reference.line,
            "device program or adapter imports vendor optimizer policy",
        )
        return
    if assignment.kind == "adapter":
        return
    if _uses_adapter(reference.reference):
        _record(
            findings,
            "MCORE_OPTIMIZER_DEVICE_PROGRAM_CYCLE",
            relative,
            reference.line,
            "optimizer device program imports its engine adapter",
        )
        return
    if reference.reference.startswith("max.") and reference.reference not in (
        role.device_permitted_compiler_namespaces
    ):
        _record(
            findings,
            "MCORE_OPTIMIZER_DEVICE_SCOPE",
            relative,
            reference.line,
            "optimizer device program imports adapter-owned MAX runtime APIs",
        )
        return
    if reference.reference.startswith("std.gpu"):
        _record(
            findings,
            "MCORE_OPTIMIZER_DEVICE_SCOPE",
            relative,
            reference.line,
            "optimizer device program exceeds its compiler namespace allowlist",
        )


def _bindings_for(role: OptimizerDeviceRole, relative: str) -> tuple[str, ...]:
    prefix = f"{relative}#"
    return tuple(
        binding.removeprefix(prefix)
        for binding in role.static_program_bindings
        if binding.startswith(prefix)
    )


def _inspect_source(
    assignment: _Assignment, relative: str, source: str
) -> tuple[MojoOptimizerDeviceSourceFinding, ...]:
    findings: set[MojoOptimizerDeviceSourceFinding] = set()
    code = _blank_non_code(source)
    references, malformed_import = _imports(code)
    if malformed_import:
        rule_id = (
            "MCORE_OPTIMIZER_DEVICE_HOST_IMPORT"
            if assignment.kind == "host_optimizer"
            else "MCORE_OPTIMIZER_DEVICE_SCOPE"
        )
        _record(
            findings, rule_id, relative, 1, "optimizer device roles require static Mojo imports"
        )
    for reference in references:
        _inspect_reference(reference, assignment, relative, findings)
    if assignment.kind in {"host_optimizer", "device_program"}:
        for matched in _RUNTIME_REFERENCE.finditer(code):
            _record(
                findings,
                "MCORE_OPTIMIZER_DEVICE_HOST_IMPORT"
                if assignment.kind == "host_optimizer"
                else "MCORE_OPTIMIZER_DEVICE_SCOPE",
                relative,
                _line_number(code, matched.start()),
                "MAX host allocation, transfer, launch, or synchronization escapes the adapter",
            )
    for matched in re.finditer(rf"\b(?P<reference>{_MODULE})\b", code):
        qualified_reference = matched.group("reference")
        if assignment.kind in {"adapter", "device_program"} and _uses_policy(qualified_reference):
            _record(
                findings,
                "MCORE_OPTIMIZER_DEVICE_POLICY_LEAK",
                relative,
                _line_number(code, matched.start()),
                "device program or adapter names vendor optimizer policy",
            )
        if assignment.kind == "device_program" and (
            _uses_adapter(qualified_reference) or qualified_reference.startswith("enqueue_max_gpu_")
        ):
            _record(
                findings,
                "MCORE_OPTIMIZER_DEVICE_PROGRAM_CYCLE",
                relative,
                _line_number(code, matched.start()),
                "optimizer device program calls or names its engine adapter",
            )
    if findings or assignment.kind != "device_program":
        return tuple(sorted(findings))
    public_definitions = tuple(
        matched.group("name")
        for matched in _TOP_LEVEL_DEF.finditer(code)
        if not matched.group("name").startswith("_")
    )
    bindings = _bindings_for(assignment.role, relative)
    if public_definitions != bindings:
        findings.add(
            MojoOptimizerDeviceSourceFinding(
                "MCORE_OPTIMIZER_DEVICE_SCOPE",
                relative,
                "public optimizer device definitions differ from exact static bindings",
            )
        )
    return tuple(sorted(findings))


def _static_adapter_findings(
    role: OptimizerDeviceRole,
    present_program_paths: frozenset[str],
    adapter_sources: tuple[str, ...],
) -> tuple[MojoOptimizerDeviceSourceFinding, ...]:
    if not adapter_sources:
        return ()
    adapter_code = _blank_non_code(
        "\n".join(source for source in adapter_sources if _optimizer_adapter_source(role, source))
    )
    launched = frozenset(matched.group("name") for matched in _STATIC_LAUNCH.finditer(adapter_code))
    registered = frozenset(binding.partition("#")[2] for binding in role.static_program_bindings)
    findings: set[MojoOptimizerDeviceSourceFinding] = set()
    for binding in role.static_program_bindings:
        logical_path, separator, symbol = binding.partition("#")
        if not separator or logical_path not in present_program_paths:
            continue
        if symbol not in launched:
            findings.add(
                MojoOptimizerDeviceSourceFinding(
                    "MCORE_OPTIMIZER_DEVICE_SCOPE",
                    logical_path,
                    f"registered optimizer device symbol {symbol} has no static adapter launch",
                )
            )
    for matched in re.finditer(r"\benqueue_function\s*\[\s*([^\]]+)\]", adapter_code):
        expression = matched.group(1).strip()
        if re.fullmatch(_IDENTIFIER, expression) is None or expression not in registered:
            findings.add(
                MojoOptimizerDeviceSourceFinding(
                    "MCORE_OPTIMIZER_DEVICE_PROGRAM_CYCLE",
                    f"adapter:{_line_number(adapter_code, matched.start())}",
                    "MAX adapter launch must select one exact registered device program",
                )
            )
    return tuple(sorted(findings))


def _optimizer_adapter_source(role: OptimizerDeviceRole, source: str) -> bool:
    """Project static launch checks from exact bindings, not all graph adapter files."""
    code = _blank_non_code(source)
    symbols = {binding.partition("#")[2] for binding in role.static_program_bindings}
    modules = {
        binding.partition("#")[0].removeprefix("src/mojo/").removesuffix(".mojo").replace("/", ".")
        for binding in role.static_program_bindings
    }
    references, _ = _imports(code)
    return any(
        _module_matches(reference.reference, module)
        for reference in references
        for module in modules
    ) or bool(symbols.intersection(re.findall(_IDENTIFIER, code)))


def _unbound_adapter_program(
    role: OptimizerDeviceRole, relative: str, source: str
) -> tuple[MojoOptimizerDeviceSourceFinding, ...]:
    code = _blank_non_code(source)
    if re.search(r"(?m)^def\s+[A-Za-z][A-Za-z0-9_]*\s*[\[(]", code) and any(
        reference.reference in role.device_permitted_compiler_namespaces
        for reference in _imports(code)[0]
    ):
        return (
            MojoOptimizerDeviceSourceFinding(
                "MCORE_OPTIMIZER_DEVICE_SCOPE",
                relative,
                "public compiler program is outside its exact optimizer binding selector",
            ),
        )
    return ()


def optimizer_device_mojo_findings(
    repository_root: Path,
    source_paths: tuple[Path, ...],
    roles: tuple[OptimizerDeviceRole, ...],
) -> tuple[MojoOptimizerDeviceSourceFinding, ...]:
    """Return exact Mojo optimizer-device role violations without executing source."""

    findings: set[MojoOptimizerDeviceSourceFinding] = set()
    adapter_sources: dict[str, list[str]] = {}
    present_program_paths: set[str] = set()
    for path in source_paths:
        relative_path = PurePosixPath(path.relative_to(repository_root).as_posix())
        assigned = _assignment(relative_path, roles)
        if assigned is None:
            if has_reserved_device_program_folder(relative_path):
                findings.add(
                    MojoOptimizerDeviceSourceFinding(
                        "MCORE_OPTIMIZER_DEVICE_SCOPE",
                        relative_path.as_posix(),
                        "optimizer device program source has no registered consumer role",
                    )
                )
            continue
        relative = relative_path.as_posix()
        if path.is_symlink() or not path.is_file():
            findings.add(
                MojoOptimizerDeviceSourceFinding(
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
                MojoOptimizerDeviceSourceFinding(
                    "MCORE_OPTIMIZER_DEVICE_SCOPE",
                    relative,
                    "optimizer device source is not authenticated UTF-8 Mojo text",
                )
            )
            continue
        findings.update(_inspect_source(assigned, relative, source))
        if assigned.kind == "adapter":
            # Public compiler programs cannot escape their exact program selector via _internal.
            findings.update(_unbound_adapter_program(assigned.role, relative, source))
            adapter_sources.setdefault(assigned.role.engine_id, []).append(source)
        elif assigned.kind == "device_program":
            present_program_paths.add(relative)
    for role in roles:
        if role.projection_id != "mojo":
            continue
        findings.update(
            _static_adapter_findings(
                role,
                frozenset(present_program_paths),
                tuple(adapter_sources.get(role.engine_id, ())),
            )
        )
    return tuple(sorted(findings))


__all__: list[str] = []
