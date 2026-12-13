"""Narrow Rust optimizer-device scan; rust_cubecl registration is not activated here."""

from __future__ import annotations

import re
from pathlib import Path, PurePosixPath

from ..architecture_edges.architecture_edges_rust import (
    rust_module_files,
    rust_root_aliases,
    test_item_spans,
)
from ..architecture_edges.architecture_edges_rust_metadata import expand_use_tree
from ..source_audit.source_audit_rust_lexical import mask_rust_non_code
from ._manual_core_scopes import OptimizerDeviceRole, OptimizerDeviceRoleKind
from .manual_core_optimizer_device import OptimizerDeviceSourceFinding
from .manual_core_optimizer_device_burn import burn_optimizer_device_findings

_SOURCE_ROOT = PurePosixPath("src/rust/cubecl/src")
_DEVICE_UNITS = tuple(
    _SOURCE_ROOT / "optimizer" / name
    for name in (
        "device_program.rs",
        "device_codec_program.rs",
        "device_reset_program.rs",
        "device_status_program.rs",
    )
)
_USE = re.compile(r"\buse\s+([^;]+);")
_CUBE = re.compile(r"#\s*\[\s*cube\b")
_PROGRAM_REFERENCE = re.compile(
    r"\bdevice_(?:program|codec_program|reset_program|status_program)\s*::"
)
_ADAPTER_REFERENCE = re.compile(r"\bbackend_adapter\b")
_POLICY_REFERENCE = re.compile(
    r"\b(?:OptimizerState|OptimizerMomentState|OptimizerCohortAgeState|"
    r"OptimizerParameterMomentState|OptimizerBlockwiseQ8MomentState|OptimizerVariant|"
    r"OptimizerFreezeSelection|OptimizerResetPlan|OptimizerStepPlan|CohortLayout|"
    r"GraphParameterRole|OptimizerConfiguration)\b"
)
_RUNTIME_REFERENCE = re.compile(
    r"\b(?:Client|ComputeClient|Runtime|Device|TensorHandle|Handle|AllocationMode)\b|"
    r"::\s*launch(?:_unchecked)?\b|"
    r"\.\s*(?:alloc|create|empty|read_one|read_many|flush|sync|execute)\s*\("
)
_OPTIMIZER_WILDCARD = re.compile(r"\boptimizer\s*::\s*\*")
_PROGRAM_IMPORT = re.compile(
    r"\buse\s+[^;]*\bdevice_(?:program|codec_program|reset_program|status_program)\b[^;]*;"
)
_HOST_PROGRAM_PATH = re.compile(
    r"\b(?:super|self|crate\s*::\s*optimizer)\s*::\s*"
    r"(?!(?:device_program|device_codec_program|device_reset_program|device_status_program)\b)"
    r"[A-Za-z_]\w*"
)


def _production_source(path: Path) -> str:
    masked = mask_rust_non_code(path.read_text(encoding="utf-8"))
    for start, end in reversed(test_item_spans(masked)):
        blank = "".join("\n" if value == "\n" else " " for value in masked[start:end])
        masked = masked[:start] + blank + masked[end:]
    return masked


def _matching_findings(
    rule: str,
    relative: PurePosixPath,
    source: str,
    pattern: re.Pattern[str],
    message: str,
) -> tuple[OptimizerDeviceSourceFinding, ...]:
    findings: list[OptimizerDeviceSourceFinding] = []
    for match in pattern.finditer(source):
        line = source.count("\n", 0, match.start()) + 1
        findings.append(OptimizerDeviceSourceFinding(rule, f"{relative}:{line}", message))
    return tuple(findings)


def _compiler_imports(
    findings: set[OptimizerDeviceSourceFinding],
    role: OptimizerDeviceRole,
    relative: PurePosixPath,
    source: str,
) -> None:
    permitted = role.device_permitted_compiler_namespaces
    for match in _USE.finditer(source):
        for imported in expand_use_tree(match.group(1)):
            path = imported.split(" as ", 1)[0].strip().lstrip(":")
            if path.partition("::")[0] != "cubecl":
                parts = path.split("::")
                if parts[0] in {"crate", "super", "self"} and not any(
                    part in {unit.stem for unit in _DEVICE_UNITS} for part in parts
                ):
                    line = source.count("\n", 0, match.start()) + 1
                    findings.add(
                        OptimizerDeviceSourceFinding(
                            "MCORE_OPTIMIZER_DEVICE_PROGRAM_CYCLE",
                            f"{relative}:{line}",
                            "device program imports non-program host implementation",
                        )
                    )
                continue
            if not any(path == prefix or path.startswith(prefix + "::") for prefix in permitted):
                line = source.count("\n", 0, match.start()) + 1
                findings.add(
                    OptimizerDeviceSourceFinding(
                        "MCORE_OPTIMIZER_DEVICE_SCOPE",
                        f"{relative}:{line}",
                        "device program imports outside its exact compiler namespace",
                    )
                )
    qualified = re.compile(r"\bcubecl\s*::\s*(?!prelude\b)[A-Za-z_]\w*")
    findings.update(
        _matching_findings(
            "MCORE_OPTIMIZER_DEVICE_SCOPE",
            relative,
            source,
            qualified,
            "device program references compiler facilities outside its permitted prelude",
        )
    )


def _external_root(target: str, aliases: dict[str, str], visited: frozenset[str]) -> str:
    parts = target.removeprefix("crate::").split("::")
    root = parts[0]
    if root in visited:
        return ""
    if root in aliases:
        return _external_root(aliases[root], aliases, visited | {root})
    return root


def _forbidden_aliases(role: OptimizerDeviceRole, aliases: dict[str, str]) -> set[str]:
    return {
        alias
        for alias, target in aliases.items()
        if _external_root(target, aliases, frozenset()) in role.host_forbidden_namespaces
    }


def _role_findings(
    role: OptimizerDeviceRole,
    kind: OptimizerDeviceRoleKind,
    relative: PurePosixPath,
    source: str,
    aliases: dict[str, str],
) -> set[OptimizerDeviceSourceFinding]:
    findings: set[OptimizerDeviceSourceFinding] = set()
    if kind == "host_optimizer":
        roots = set(role.host_forbidden_namespaces) | _forbidden_aliases(role, aliases)
        host_runtime = re.compile(r"\b(?:" + "|".join(re.escape(root) for root in roots) + r")\b")
        for pattern in (host_runtime, _PROGRAM_REFERENCE, _PROGRAM_IMPORT, _ADAPTER_REFERENCE):
            findings.update(
                _matching_findings(
                    "MCORE_OPTIMIZER_DEVICE_HOST_IMPORT",
                    relative,
                    source,
                    pattern,
                    "host optimizer references a runtime, device formula, or adapter",
                )
            )
        findings.update(
            _matching_findings(
                "MCORE_OPTIMIZER_DEVICE_SCOPE",
                relative,
                source,
                _CUBE,
                "compiler-bearing optimizer code is outside the exact device selector",
            )
        )
    elif kind == "device_program":
        _compiler_imports(findings, role, relative, source)
        forbidden = (set(role.host_forbidden_namespaces) - {"cubecl"}) | _forbidden_aliases(
            role, aliases
        )
        runtime_roots = re.compile(
            r"\b(?:" + "|".join(re.escape(root) for root in forbidden) + r")\b"
        )
        for pattern in (_ADAPTER_REFERENCE, _RUNTIME_REFERENCE, runtime_roots, _HOST_PROGRAM_PATH):
            findings.update(
                _matching_findings(
                    "MCORE_OPTIMIZER_DEVICE_PROGRAM_CYCLE",
                    relative,
                    source,
                    pattern,
                    "device program references adapter or host runtime execution",
                )
            )
        findings.update(
            _matching_findings(
                "MCORE_OPTIMIZER_DEVICE_POLICY_LEAK",
                relative,
                source,
                _POLICY_REFERENCE,
                "device program carries optimizer host policy or whole-state construction",
            )
        )
    else:
        for pattern in (_POLICY_REFERENCE, _OPTIMIZER_WILDCARD):
            findings.update(
                _matching_findings(
                    "MCORE_OPTIMIZER_DEVICE_POLICY_LEAK",
                    relative,
                    source,
                    pattern,
                    "adapter carries optimizer policy or whole-state construction",
                )
            )
        findings.update(
            _matching_findings(
                "MCORE_OPTIMIZER_DEVICE_SCOPE",
                relative,
                source,
                _CUBE,
                "adapter contains optimizer device arithmetic instead of static bindings",
            )
        )
    return findings


def _cubecl_findings(
    repository_root: Path,
    source_paths: tuple[Path, ...],
    roles: tuple[OptimizerDeviceRole, ...],
) -> tuple[OptimizerDeviceSourceFinding, ...]:
    """Scan an explicitly supplied rust_cubecl role; the active registry is not changed."""

    rust_roles = tuple(role for role in roles if role.projection_id == "rust")
    if not rust_roles:
        return ()
    findings: set[OptimizerDeviceSourceFinding] = set()
    if len(rust_roles) != 1 or rust_roles[0].engine_id != "rust_cubecl":
        return (
            OptimizerDeviceSourceFinding(
                "MCORE_OPTIMIZER_DEVICE_SCOPE",
                str(_SOURCE_ROOT),
                "Rust scan requires one exact rust_cubecl role",
            ),
        )
    role = rust_roles[0]
    if role.device_program_selector.files != _DEVICE_UNITS or role.device_program_selector.roots:
        return (
            OptimizerDeviceSourceFinding(
                "MCORE_OPTIMIZER_DEVICE_SCOPE",
                str(_SOURCE_ROOT),
                "rust_cubecl device selector must be the exact proposed four-file allowlist",
            ),
        )
    module_files = {item.path: item for item in rust_module_files(repository_root / _SOURCE_ROOT)}
    aliases = rust_root_aliases(repository_root / _SOURCE_ROOT)
    present: set[PurePosixPath] = set()
    for path in source_paths:
        relative = PurePosixPath(path.relative_to(repository_root).as_posix())
        kind = role.source_kind(relative)
        if path.suffix != ".rs" or kind is None:
            continue
        module = module_files.get(path)
        if module is None or module.unclassified_reason is not None:
            findings.add(
                OptimizerDeviceSourceFinding(
                    "MCORE_OPTIMIZER_DEVICE_SCOPE",
                    str(relative),
                    "optimizer source is not a classified module",
                )
            )
        elif module.test_only:
            continue
        present.add(relative)
        findings.update(_role_findings(role, kind, relative, _production_source(path), aliases))
    for selected in role.device_program_selector.files:
        if selected not in present:
            findings.add(
                OptimizerDeviceSourceFinding(
                    "MCORE_OPTIMIZER_DEVICE_SCOPE",
                    str(selected),
                    "selected device unit is absent from production",
                )
            )
    return tuple(sorted(findings))


def optimizer_device_rust_findings(
    repository_root: Path, source_paths: tuple[Path, ...], roles: tuple[OptimizerDeviceRole, ...]
) -> tuple[OptimizerDeviceSourceFinding, ...]:
    """Dispatch only exact recorded Rust consumer roles; registration remains external."""

    rust = tuple(role for role in roles if role.projection_id == "rust")
    if len({role.engine_id for role in rust}) != len(rust) or any(
        role.engine_id not in {"rust_cubecl", "rust_burn"} for role in rust
    ):
        return (
            OptimizerDeviceSourceFinding(
                "MCORE_OPTIMIZER_DEVICE_SCOPE", "rust", "Rust scan has an unknown or duplicate role"
            ),
        )
    cubecl = tuple(role for role in rust if role.engine_id == "rust_cubecl")
    burn = tuple(role for role in rust if role.engine_id == "rust_burn")
    return tuple(
        sorted(
            (
                *_cubecl_findings(repository_root, source_paths, cubecl),
                *burn_optimizer_device_findings(repository_root, source_paths, burn),
            )
        )
    )


__all__: list[str] = []
