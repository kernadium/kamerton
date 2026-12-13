"""Burn tensor expressions within the existing Rust optimizer-device role reader.

The program consumes fixed scalar/shape inputs and resident tensors only. Runtime construction,
device choice, upload/readback and framework differentiation are never program primitives.
"""

from __future__ import annotations

import re
from pathlib import Path, PurePosixPath

from ..architecture_edges.architecture_edges_rust import rust_module_files, test_item_spans
from ..architecture_edges.architecture_edges_rust_metadata import expand_use_tree
from ..source_audit.source_audit_rust_lexical import mask_rust_non_code
from ._manual_core_scopes import OptimizerDeviceRole
from .manual_core_optimizer_device import OptimizerDeviceSourceFinding

_ROOT = PurePosixPath("src/rust/burn/src")
_PROGRAM = _ROOT / "optimizer/device_program.rs"
_PROGRAM_ROOT = _ROOT / "optimizer/device_program"
_PRIMITIVES = tuple(
    f"burn::tensor::{name}" for name in ("Bool", "FloatDType", "Int", "IntDType", "Tensor")
)
_VALUE_INPUTS = frozenset(
    {"OptimizerCohortBroadcast", "OptimizerCohortSlice", "OptimizerStepScalars"}
)
_VALUE_INPUT_PATH_LENGTH = 2
_USE = re.compile(r"\buse\s+([^;]+);")
_RUNTIME = re.compile(
    r"\b(?:Device|TensorData|Transaction|Autodiff|Gradients|Client|ComputeClient|Runtime)\b|"
    r"\b(?:from_data|from_floats|from_ints|from_bools|to_device|device|into_data|try_into_data|"
    r"register_readback|sync|try_execute|backward|grad|require_grad)\s*\("
)
_HOST_VENDOR = re.compile(r"\b(?:burn|burn_cubecl|burn_fusion|cubecl|hip|wgpu)\b")
_WHOLE_STATE = re.compile(
    r"\b(?:OptimizerState|BurnOptimizerState|OptimizerStepPlan|OptimizerResetPlan)\b"
)


def _source(path: Path) -> str:
    masked = mask_rust_non_code(path.read_text(encoding="utf-8"))
    for start, end in reversed(test_item_spans(masked)):
        masked = (
            masked[:start]
            + "".join("\n" if character == "\n" else " " for character in masked[start:end])
            + masked[end:]
        )
    return masked


def _find(
    rule: str, path: PurePosixPath, source: str, pattern: re.Pattern[str], reason: str
) -> tuple[OptimizerDeviceSourceFinding, ...]:
    return tuple(
        OptimizerDeviceSourceFinding(
            rule, f"{path}:{source.count(chr(10), 0, match.start()) + 1}", reason
        )
        for match in pattern.finditer(source)
    )


def _internal(parts: list[str], scope: tuple[str, ...]) -> tuple[str, ...]:
    module = list(scope)
    if parts[0] == "crate":
        return tuple(parts[1:])
    while parts and parts[0] == "super":
        module, parts = module[:-1], parts[1:]
    if parts and parts[0] == "self":
        parts = parts[1:]
    return (*module, *parts)


def _imports(
    role: OptimizerDeviceRole, path: PurePosixPath, source: str, scope: tuple[str, ...]
) -> tuple[OptimizerDeviceSourceFinding, ...]:
    findings: list[OptimizerDeviceSourceFinding] = []
    children = frozenset(re.findall(r"\bmod\s+([A-Za-z_]\w*)\s*;", source))
    for match in _USE.finditer(source):
        for leaf in expand_use_tree(match[1]):
            imported = leaf.partition(" as ")[0].removeprefix("::")
            parts = imported.split("::")
            if parts[0] in {"super", "self", "crate"}:
                target = _internal(parts, scope)
                allowed = target[:2] == ("optimizer", "device_program") or (
                    len(target) == _VALUE_INPUT_PATH_LENGTH
                    and target[0] == "optimizer"
                    and target[1] in _VALUE_INPUTS
                )
            else:
                allowed = (
                    parts[0] in {"std", "core"}
                    or parts[0] in children
                    or imported in role.device_permitted_compiler_namespaces
                )
            if not allowed:
                findings.append(
                    OptimizerDeviceSourceFinding(
                        "MCORE_OPTIMIZER_DEVICE_SCOPE",
                        f"{path}:{source.count(chr(10), 0, match.start()) + 1}",
                        "Burn device program imports outside tensor primitives "
                        "and fixed value inputs",
                    )
                )
    return tuple(findings)


def _role_findings(
    role: OptimizerDeviceRole, relative: PurePosixPath, source: str, scope: tuple[str, ...]
) -> tuple[OptimizerDeviceSourceFinding, ...]:
    findings: list[OptimizerDeviceSourceFinding] = []
    if role.device_program_selector.contains(relative):
        findings.extend(_imports(role, relative, source, scope))
        findings.extend(
            _find(
                "MCORE_OPTIMIZER_DEVICE_PROGRAM_CYCLE",
                relative,
                source,
                _RUNTIME,
                "Burn device program owns runtime, transfer or differentiation work",
            )
        )
        findings.extend(
            _find(
                "MCORE_OPTIMIZER_DEVICE_POLICY_LEAK",
                relative,
                source,
                _WHOLE_STATE,
                "device program receives whole optimizer state or selection policy",
            )
        )
    elif role.host_optimizer_selector.contains(relative):
        findings.extend(
            _find(
                "MCORE_OPTIMIZER_DEVICE_HOST_IMPORT",
                relative,
                source,
                _HOST_VENDOR,
                "host optimizer imports a vendor runtime",
            )
        )
        findings.extend(
            _find(
                "MCORE_OPTIMIZER_DEVICE_HOST_IMPORT",
                relative,
                source,
                re.compile(r"\b(?:device_program|backend_adapter)\s*::"),
                "host optimizer calls a device program or adapter",
            )
        )
    else:
        findings.extend(
            _find(
                "MCORE_OPTIMIZER_DEVICE_POLICY_LEAK",
                relative,
                source,
                _WHOLE_STATE,
                "adapter receives whole optimizer state or selection policy instead of raw ports",
            )
        )
    return tuple(findings)


def burn_optimizer_device_findings(
    repository_root: Path, paths: tuple[Path, ...], roles: tuple[OptimizerDeviceRole, ...]
) -> tuple[OptimizerDeviceSourceFinding, ...]:
    if not roles:
        return ()
    role = roles[0]
    if (
        len(roles) != 1
        or role.device_program_selector.files != (_PROGRAM,)
        or role.device_program_selector.roots != (_PROGRAM_ROOT,)
        or role.device_permitted_compiler_namespaces != _PRIMITIVES
    ):
        return (
            OptimizerDeviceSourceFinding(
                "MCORE_OPTIMIZER_DEVICE_SCOPE",
                str(_ROOT),
                "rust_burn requires exact program tree and tensor primitives",
            ),
        )
    modules = {row.path: row for row in rust_module_files(repository_root / _ROOT)}
    findings: list[OptimizerDeviceSourceFinding] = []
    present: set[PurePosixPath] = set()
    for path in paths:
        relative = PurePosixPath(path.relative_to(repository_root).as_posix())
        if not any(
            selector.contains(relative)
            for selector in (
                role.host_optimizer_selector,
                role.device_program_selector,
                role.adapter_selector,
            )
        ):
            continue
        module = modules.get(path)
        if module is None or module.unclassified_reason is not None:
            findings.append(
                OptimizerDeviceSourceFinding(
                    "MCORE_OPTIMIZER_DEVICE_SCOPE",
                    str(relative),
                    "optimizer source is not a classified module",
                )
            )
            continue
        if module.test_only:
            continue
        present.add(relative)
        source = _source(path)
        findings.extend(_role_findings(role, relative, source, module.module_path))
    if _PROGRAM not in present or not any(path.is_relative_to(_PROGRAM_ROOT) for path in present):
        findings.append(
            OptimizerDeviceSourceFinding(
                "MCORE_OPTIMIZER_DEVICE_SCOPE",
                str(_PROGRAM),
                "selected Burn device program tree is empty or absent",
            )
        )
    return tuple(sorted(set(findings)))
