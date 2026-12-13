"""Enforce the closed manual-core autodiff exceptions and Triton firewall."""

from __future__ import annotations

import ast
import re
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Literal

from ._manual_core_scopes import (
    ManualCoreScope,
    ScopeRegistry,
    ScopeRegistryError,
    load_scope_registry,
)
from .manual_core_burn_references import exact_burn_backend_lines
from .manual_core_optimizer_device_dispatch import optimizer_device_source_findings

ManualCoreStatus = Literal["failed", "blocked", "passed"]

_TRITON_ROOT = PurePosixPath("src/python/triton/src")
_TORCH_ADAPTERS = frozenset(
    {
        PurePosixPath("src/python/triton/src/kamerton_triton/_internal/capability_runtime.py"),
        PurePosixPath("src/python/triton/src/kamerton_triton/_internal/torch_backend.py"),
    }
)
_ALLOWED_TORCH_CALLS = frozenset(
    {
        "cuda.current_stream",
        "cuda.get_device_properties",
        "cuda.is_available",
        "cuda.synchronize",
        "device",
        "empty",
        "empty_like",
        "frombuffer",
        "full",
        "ones",
        "tensor",
        "zeros",
    }
)
_FORBIDDEN_TENSOR_METHODS = frozenset(
    {
        "backward",
        "bmm",
        "exp",
        "jvp",
        "log_softmax",
        "logsumexp",
        "matmul",
        "mean",
        "mm",
        "prod",
        "requires_grad_",
        "rsqrt",
        "sigmoid",
        "softmax",
        "sqrt",
        "sum",
        "vjp",
    }
)
_JAX_FRAMEWORK_ROOTS = frozenset({"equinox", "flax", "haiku", "optax"})
_JAX_FORBIDDEN_ENTRYPOINTS = frozenset({"jacfwd", "jacrev", "jvp", "linearize", "value_and_grad"})
_BURN_REFERENCE = re.compile(r"\bburn\s*(?:::|\bas\b)")
_BURN_NON_TENSOR = re.compile(r"\bburn\s*(?:as\b|::\s*(?!tensor\b))")
_BURN_CRATE_IMPORT = re.compile(r"\bextern\s+crate\s+burn\b")


@dataclass(frozen=True, order=True, slots=True)
class ManualCoreFinding:
    """One deterministic failure or blocker selected by the manual-core gate."""

    rule_id: str
    subject: str
    message: str


@dataclass(frozen=True, slots=True)
class ManualCoreResult:
    """Immutable outcome plus the identity of the authenticated scope registry."""

    status: ManualCoreStatus
    findings: tuple[ManualCoreFinding, ...]
    family_ids: tuple[str, ...]
    scope_registry_byte_count: int | None
    scope_registry_sha256: str | None


def _subject(repository_root: Path, path: Path, line_number: int) -> str:
    return f"{path.relative_to(repository_root).as_posix()}:{line_number}"


def _source_paths(repository_root: Path, root: PurePosixPath, suffix: str) -> tuple[Path, ...]:
    directory = repository_root.joinpath(*root.parts)
    if not directory.exists() and not directory.is_symlink():
        return ()
    if directory.is_symlink() or not directory.is_dir():
        return (directory,)
    return tuple(
        sorted(
            path
            for path in directory.rglob("*")
            if path.is_symlink() or (path.is_file() and path.suffix == suffix)
        )
    )


def _scope(registry_scopes: tuple[ManualCoreScope, ...], family_id: str) -> ManualCoreScope:
    return next(scope for scope in registry_scopes if scope.family_id == family_id)


def _burn_findings(
    repository_root: Path, registry_scopes: tuple[ManualCoreScope, ...], native_burn: bool = False
) -> tuple[ManualCoreFinding, ...]:
    allowed_root = _scope(registry_scopes, "rust_burn").source_root
    findings: set[ManualCoreFinding] = set()
    for path in _source_paths(repository_root, PurePosixPath("src/rust"), ".rs"):
        relative = PurePosixPath(path.relative_to(repository_root).as_posix())
        if path.is_symlink() or not path.is_file():
            findings.add(
                ManualCoreFinding(
                    "MCORE_RUST_BURN_BYPASS",
                    relative.as_posix(),
                    "Rust source path is not a regular unaliased file",
                )
            )
            continue
        try:
            lines = path.read_text(encoding="utf-8", errors="strict").splitlines()
        except OSError, UnicodeError:
            findings.add(
                ManualCoreFinding(
                    "MCORE_RUST_BURN_BYPASS",
                    relative.as_posix(),
                    "Rust source cannot be authenticated as strict UTF-8",
                )
            )
            continue
        inside_exception = relative.is_relative_to(allowed_root)
        backend_lines = (
            exact_burn_backend_lines(relative, "\n".join(lines)) if native_burn else frozenset()
        )
        for line_number, line in enumerate(lines, 1):
            has_reference = _BURN_REFERENCE.search(line) is not None
            broad_import = _BURN_CRATE_IMPORT.search(line) is not None
            non_tensor = _BURN_NON_TENSOR.search(line) is not None
            if line_number in backend_lines:
                non_tensor = False
            if has_reference and (not inside_exception or broad_import or non_tensor):
                findings.add(
                    ManualCoreFinding(
                        "MCORE_RUST_BURN_BYPASS",
                        _subject(repository_root, path, line_number),
                        "Burn use escapes the exact tensor/autodiff exception scope",
                    )
                )
    return tuple(sorted(findings))


def _attribute_name(node: ast.expr) -> str:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        prefix = _attribute_name(node.value)
        return f"{prefix}.{node.attr}" if prefix else node.attr
    return ""


def _decorator_name(node: ast.expr) -> str:
    return _attribute_name(node.func) if isinstance(node, ast.Call) else _attribute_name(node)


class _JaxVisitor(ast.NodeVisitor):
    def __init__(self, exception_active: bool) -> None:
        self.exception_active = exception_active
        self.jax_aliases = {"jax"}
        self.entry_aliases: dict[str, str] = {}
        self.custom_functions: set[str] = set()
        self.custom_lines: dict[str, int] = {}
        self.defvjp_functions: set[str] = set()
        self.grad_targets: list[tuple[int, str]] = []
        self.raw_vjp_lines: set[int] = set()
        self.lines: set[int] = set()

    def visit_Import(self, node: ast.Import) -> None:
        for alias in node.names:
            root = alias.name.partition(".")[0]
            if root == "jax":
                if not self.exception_active or alias.name.startswith("jax.nn"):
                    self.lines.add(node.lineno)
                if alias.name == "jax":
                    self.jax_aliases.add(alias.asname or "jax")
            elif root in _JAX_FRAMEWORK_ROOTS:
                self.lines.add(node.lineno)
        self.generic_visit(node)

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        module = node.module or ""
        root = module.partition(".")[0]
        if root in _JAX_FRAMEWORK_ROOTS or (
            root == "jax" and (module.startswith("jax.nn") or "optim" in module)
        ):
            self.lines.add(node.lineno)
        if root == "jax":
            if not self.exception_active:
                self.lines.add(node.lineno)
            for alias in node.names:
                if module == "jax" and alias.name in {
                    "custom_vjp",
                    "grad",
                    "vjp",
                    *_JAX_FORBIDDEN_ENTRYPOINTS,
                }:
                    self.entry_aliases[alias.asname or alias.name] = alias.name
                    if alias.name in _JAX_FORBIDDEN_ENTRYPOINTS:
                        self.lines.add(node.lineno)
                if alias.name == "nn" or "optim" in alias.name:
                    self.lines.add(node.lineno)
        self.generic_visit(node)

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        decorators = {_decorator_name(decorator) for decorator in node.decorator_list}
        custom_names = {f"{alias}.custom_vjp" for alias in self.jax_aliases}
        custom_names.update(
            alias for alias, entrypoint in self.entry_aliases.items() if entrypoint == "custom_vjp"
        )
        if decorators & custom_names:
            self.custom_functions.add(node.name)
            self.custom_lines[node.name] = node.lineno
        self.generic_visit(node)

    def visit_Attribute(self, node: ast.Attribute) -> None:
        name = _attribute_name(node)
        root, separator, remainder = name.partition(".")
        if separator and root in self.jax_aliases:
            if remainder.startswith("nn.") or "optim" in remainder.split("."):
                self.lines.add(node.lineno)
            if remainder in _JAX_FORBIDDEN_ENTRYPOINTS:
                self.lines.add(node.lineno)
        self.generic_visit(node)

    def visit_Call(self, node: ast.Call) -> None:
        name = _attribute_name(node.func)
        root, separator, remainder = name.partition(".")
        entrypoint = self.entry_aliases.get(name)
        if separator and root in self.jax_aliases:
            entrypoint = remainder
        if entrypoint in _JAX_FORBIDDEN_ENTRYPOINTS:
            self.lines.add(node.lineno)
        elif entrypoint == "vjp":
            self.raw_vjp_lines.add(node.lineno)
        elif entrypoint == "grad" and node.args:
            self.grad_targets.append((node.lineno, _attribute_name(node.args[0])))
        if name.endswith(".defvjp"):
            self.defvjp_functions.add(name.rpartition(".")[0])
        self.generic_visit(node)

    def finish(self) -> set[int]:
        if not self.custom_functions:
            return self.lines
        self.lines.update(self.raw_vjp_lines)
        for function_name, line_number in self.custom_lines.items():
            if function_name not in self.defvjp_functions:
                self.lines.add(line_number)
        for line_number, target in self.grad_targets:
            if target not in self.custom_functions:
                self.lines.add(line_number)
        return self.lines


def _jax_findings(
    repository_root: Path, registry_scopes: tuple[ManualCoreScope, ...]
) -> tuple[ManualCoreFinding, ...]:
    allowed_root = _scope(registry_scopes, "python_jax").source_root
    findings: set[ManualCoreFinding] = set()
    for path in _source_paths(repository_root, PurePosixPath("src/python"), ".py"):
        relative = PurePosixPath(path.relative_to(repository_root).as_posix())
        if path.is_symlink() or not path.is_file():
            findings.add(
                ManualCoreFinding(
                    "MCORE_PYTHON_JAX_BYPASS",
                    relative.as_posix(),
                    "Python source path is not a regular unaliased file",
                )
            )
            continue
        try:
            tree = ast.parse(path.read_bytes(), filename=relative.as_posix())
        except OSError, SyntaxError, UnicodeError:
            findings.add(
                ManualCoreFinding(
                    "MCORE_PYTHON_JAX_BYPASS",
                    relative.as_posix(),
                    "Python source cannot be authenticated as valid UTF-8 syntax",
                )
            )
            continue
        visitor = _JaxVisitor(relative.is_relative_to(allowed_root))
        visitor.visit(tree)
        findings.update(
            ManualCoreFinding(
                "MCORE_PYTHON_JAX_BYPASS",
                _subject(repository_root, path, line_number),
                "JAX autodiff or framework use escapes the exact exception",
            )
            for line_number in visitor.finish()
        )
    return tuple(sorted(findings))


class _TorchVisitor(ast.NodeVisitor):
    def __init__(self, adapter: bool) -> None:
        self.adapter = adapter
        self.aliases = {"torch"}
        self.lines: set[int] = set()

    def visit_Import(self, node: ast.Import) -> None:
        for alias in node.names:
            if alias.name.partition(".")[0] == "torch":
                self.aliases.add(alias.asname or "torch")
                if not self.adapter or alias.name != "torch":
                    self.lines.add(node.lineno)
        self.generic_visit(node)

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        if (node.module or "").partition(".")[0] == "torch":
            self.lines.add(node.lineno)
        self.generic_visit(node)

    def visit_Attribute(self, node: ast.Attribute) -> None:
        name = _attribute_name(node)
        root, separator, remainder = name.partition(".")
        namespace = remainder.partition(".")[0]
        if (
            separator
            and root in self.aliases
            and (
                namespace in {"autograd", "nn", "optim"}
                or remainder.rpartition(".")[2] in _FORBIDDEN_TENSOR_METHODS
            )
        ):
            self.lines.add(node.lineno)
        self.generic_visit(node)

    def visit_Call(self, node: ast.Call) -> None:
        name = _attribute_name(node.func)
        root, separator, remainder = name.partition(".")
        if separator and root in self.aliases and remainder not in _ALLOWED_TORCH_CALLS:
            self.lines.add(node.lineno)
        if (
            isinstance(node.func, ast.Attribute)
            and root not in {"math", "tl", "triton"}
            and node.func.attr in _FORBIDDEN_TENSOR_METHODS
        ):
            self.lines.add(node.lineno)
        self.generic_visit(node)


def _triton_findings(repository_root: Path) -> tuple[ManualCoreFinding, ...]:
    findings: set[ManualCoreFinding] = set()
    for path in _source_paths(repository_root, _TRITON_ROOT, ".py"):
        relative = PurePosixPath(path.relative_to(repository_root).as_posix())
        if path.is_symlink() or not path.is_file():
            findings.add(
                ManualCoreFinding(
                    "MCORE_TRITON_SUBSTITUTION",
                    relative.as_posix(),
                    "Triton source path is not a regular unaliased file",
                )
            )
            continue
        try:
            tree = ast.parse(path.read_bytes(), filename=relative.as_posix())
        except OSError, SyntaxError, UnicodeError:
            findings.add(
                ManualCoreFinding(
                    "MCORE_TRITON_SUBSTITUTION",
                    relative.as_posix(),
                    "Triton source cannot be authenticated as valid UTF-8 syntax",
                )
            )
            continue
        visitor = _TorchVisitor(relative in _TORCH_ADAPTERS)
        visitor.visit(tree)
        findings.update(
            ManualCoreFinding(
                "MCORE_TRITON_SUBSTITUTION",
                _subject(repository_root, path, line_number),
                "PyTorch use exceeds allocation, stream, or device interop",
            )
            for line_number in visitor.lines
        )
    return tuple(sorted(findings))


def _optimizer_device_findings(
    repository_root: Path, registry: ScopeRegistry
) -> tuple[ManualCoreFinding, ...]:
    return tuple(
        ManualCoreFinding(finding.rule_id, finding.subject, finding.message)
        for finding in optimizer_device_source_findings(repository_root, registry, _source_paths)
    )


def check_manual_core(repository_root: Path) -> ManualCoreResult:
    """Check authenticated exceptions and reject framework substitution."""

    try:
        registry = load_scope_registry(repository_root)
    except ScopeRegistryError as error:
        return ManualCoreResult(
            status="failed",
            findings=(ManualCoreFinding(error.rule_id, error.subject, error.message),),
            family_ids=(),
            scope_registry_byte_count=None,
            scope_registry_sha256=None,
        )
    findings = tuple(
        sorted(
            {
                *_burn_findings(
                    repository_root,
                    registry.scopes,
                    any(role.engine_id == "rust_burn" for role in registry.optimizer_device_roles),
                ),
                *_jax_findings(repository_root, registry.scopes),
                *_triton_findings(repository_root),
                *_optimizer_device_findings(repository_root, registry),
            }
        )
    )
    return ManualCoreResult(
        status="blocked" if findings else "passed",
        findings=findings,
        family_ids=registry.family_ids,
        scope_registry_byte_count=registry.byte_count,
        scope_registry_sha256=registry.sha256,
    )


__all__ = ["check_manual_core"]
