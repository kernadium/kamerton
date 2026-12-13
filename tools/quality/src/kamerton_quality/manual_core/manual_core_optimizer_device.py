"""Enforce Python optimizer-device source roles approved by ARCH-001."""

import ast
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

from ._manual_core_scopes import OptimizerDeviceRole, OptimizerDeviceRoleKind

_POLICY_SEGMENTS = frozenset({"autograd", "optim", "optimizer"})
_DYNAMIC_IMPORTS = frozenset({"__import__", "importlib.import_module"})


@dataclass(frozen=True, order=True, slots=True)
class OptimizerDeviceSourceFinding:
    """One deterministic optimizer-device source-boundary failure."""

    rule_id: str
    subject: str
    message: str


def _attribute_name(node: ast.expr) -> str:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        prefix = _attribute_name(node.value)
        return f"{prefix}.{node.attr}" if prefix else node.attr
    return ""


def _resolve(name: str, aliases: dict[str, str]) -> str:
    root, separator, remainder = name.partition(".")
    resolved_root = aliases.get(root, root)
    return f"{resolved_root}.{remainder}" if separator else resolved_root


def _segments(name: str) -> tuple[str, ...]:
    return tuple(segment for segment in name.lstrip(".").split(".") if segment)


def _uses_policy_api(name: str) -> bool:
    parts = _segments(name)
    return (
        bool(parts)
        and parts[0]
        in {
            "iree",
            "jax",
            "optax",
            "torch",
            "triton",
        }
        and (parts[0] == "optax" or bool(_POLICY_SEGMENTS.intersection(parts)))
    )


def _uses_device_program(name: str) -> bool:
    parts = _segments(name)
    return "device_program" in parts


def _uses_backend_adapter(name: str) -> bool:
    return "_internal" in _segments(name)


class _OptimizerDeviceVisitor(ast.NodeVisitor):
    def __init__(
        self, role: OptimizerDeviceRole, kind: OptimizerDeviceRoleKind, relative: str
    ) -> None:
        self.role = role
        self.compiler_roots = frozenset(
            namespace.partition(".")[0] for namespace in role.device_permitted_compiler_namespaces
        )
        self.kind = kind
        self.relative = relative
        self.aliases: dict[str, str] = {}
        self.findings: set[OptimizerDeviceSourceFinding] = set()

    def _record(self, rule_id: str, line: int, message: str) -> None:
        self.findings.add(OptimizerDeviceSourceFinding(rule_id, f"{self.relative}:{line}", message))

    def _inspect_reference(self, name: str, line: int) -> None:
        resolved = _resolve(name, self.aliases)
        parts = _segments(resolved)
        if self.kind == "host_optimizer":
            if _uses_device_program(resolved) or _uses_backend_adapter(resolved):
                self._record(
                    "MCORE_OPTIMIZER_DEVICE_HOST_IMPORT",
                    line,
                    "host optimizer imports or re-exports its device program or backend adapter",
                )
            elif parts and parts[0] in self.role.host_forbidden_namespaces:
                self._record(
                    "MCORE_OPTIMIZER_DEVICE_HOST_IMPORT",
                    line,
                    "host optimizer references a forbidden runtime or compiler namespace",
                )
            return
        if _uses_policy_api(resolved):
            self._record(
                "MCORE_OPTIMIZER_DEVICE_POLICY_LEAK",
                line,
                "device program or adapter references vendor optimizer policy",
            )
            return
        if self.kind == "adapter":
            return
        if _uses_backend_adapter(resolved):
            self._record(
                "MCORE_OPTIMIZER_DEVICE_PROGRAM_CYCLE",
                line,
                "optimizer device program imports its backend adapter",
            )
            return
        if (
            parts
            and parts[0] in self.role.host_forbidden_namespaces
            and parts[0] not in self.compiler_roots
        ):
            self._record(
                "MCORE_OPTIMIZER_DEVICE_SCOPE",
                line,
                "optimizer device program imports an unapproved runtime namespace",
            )
            return
        if not parts or parts[0] not in self.compiler_roots:
            return
        allowed = resolved in self.compiler_roots or any(
            resolved == namespace or resolved.startswith(f"{namespace}.")
            for namespace in self.role.device_permitted_compiler_namespaces
        )
        if not allowed:
            self._record(
                "MCORE_OPTIMIZER_DEVICE_SCOPE",
                line,
                "optimizer device program exceeds its compiler namespace allowlist",
            )

    def visit_Import(self, node: ast.Import) -> None:
        for imported in node.names:
            local = imported.asname or imported.name.partition(".")[0]
            self.aliases[local] = imported.name if imported.asname else local
            self._inspect_reference(imported.name, node.lineno)
        self.generic_visit(node)

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        module = f"{'.' * node.level}{node.module or ''}"
        for imported in node.names:
            complete = f"{module}.{imported.name}" if module else imported.name
            if imported.name == "*":
                self._record(
                    "MCORE_OPTIMIZER_DEVICE_SCOPE",
                    node.lineno,
                    "optimizer device roles forbid wildcard re-exports",
                )
                continue
            self.aliases[imported.asname or imported.name] = complete
            self._inspect_reference(complete, node.lineno)
        self.generic_visit(node)

    def visit_Attribute(self, node: ast.Attribute) -> None:
        self._inspect_reference(_attribute_name(node), node.lineno)
        self.generic_visit(node)

    def visit_Call(self, node: ast.Call) -> None:
        name = _resolve(_attribute_name(node.func), self.aliases)
        if name in _DYNAMIC_IMPORTS:
            rule_id = (
                "MCORE_OPTIMIZER_DEVICE_HOST_IMPORT"
                if self.kind == "host_optimizer"
                else "MCORE_OPTIMIZER_DEVICE_SCOPE"
            )
            self._record(rule_id, node.lineno, "optimizer device roles forbid dynamic imports")
        elif name == "getattr" and node.args:
            target = _resolve(_attribute_name(node.args[0]), self.aliases)
            if target in self.compiler_roots:
                self._record(
                    "MCORE_OPTIMIZER_DEVICE_SCOPE",
                    node.lineno,
                    "compiler namespace access must remain statically inspectable",
                )
        self.generic_visit(node)


def has_reserved_device_program_folder(path: PurePosixPath) -> bool:
    """Return whether the path lies under an ``optimizer/device_program`` folder."""

    parts = path.parts
    return any(
        parts[index : index + 2] == ("optimizer", "device_program")
        for index in range(len(parts) - 1)
    )


def _source_role(
    path: PurePosixPath, roles: tuple[OptimizerDeviceRole, ...]
) -> tuple[OptimizerDeviceRole, OptimizerDeviceRoleKind] | None:
    matches = [(role, kind) for role in roles if (kind := role.source_kind(path)) is not None]
    return matches[0] if len(matches) == 1 else None


def optimizer_device_python_findings(
    repository_root: Path,
    source_paths: tuple[Path, ...],
    roles: tuple[OptimizerDeviceRole, ...],
) -> tuple[OptimizerDeviceSourceFinding, ...]:
    """Return exact Python optimizer-device role violations without executing source."""

    findings: set[OptimizerDeviceSourceFinding] = set()
    for path in source_paths:
        relative = PurePosixPath(path.relative_to(repository_root).as_posix())
        assigned = _source_role(relative, roles)
        if assigned is None:
            if has_reserved_device_program_folder(relative):
                findings.add(
                    OptimizerDeviceSourceFinding(
                        "MCORE_OPTIMIZER_DEVICE_SCOPE",
                        relative.as_posix(),
                        "optimizer device program source has no registered consumer role",
                    )
                )
            continue
        if path.is_symlink() or not path.is_file():
            findings.add(
                OptimizerDeviceSourceFinding(
                    "MCORE_OPTIMIZER_DEVICE_SCOPE",
                    relative.as_posix(),
                    "optimizer device source is not a regular unaliased file",
                )
            )
            continue
        try:
            tree = ast.parse(path.read_bytes(), filename=relative.as_posix())
        except OSError, SyntaxError, UnicodeError:
            findings.add(
                OptimizerDeviceSourceFinding(
                    "MCORE_OPTIMIZER_DEVICE_SCOPE",
                    relative.as_posix(),
                    "optimizer device source is not authenticated UTF-8 Python syntax",
                )
            )
            continue
        role, kind = assigned
        visitor = _OptimizerDeviceVisitor(role, kind, relative.as_posix())
        visitor.visit(tree)
        if (
            kind == "device_program"
            and not visitor.findings
            and relative.as_posix() not in role.static_program_bindings
        ):
            findings.add(
                OptimizerDeviceSourceFinding(
                    "MCORE_OPTIMIZER_DEVICE_SCOPE",
                    relative.as_posix(),
                    "optimizer device program has no exact static registry binding",
                )
            )
        else:
            findings.update(visitor.findings)
    return tuple(sorted(findings))


__all__: list[str] = []
