"""Collect existing per-language optimizer-device readers over their owned source paths."""

from collections.abc import Callable
from pathlib import Path, PurePosixPath

from ..source_ownership.source_ownership_roots import CPP_SOURCE_SUFFIXES
from ._manual_core_scopes import ScopeRegistry
from .manual_core_optimizer_device import (
    OptimizerDeviceSourceFinding,
    optimizer_device_python_findings,
)
from .manual_core_optimizer_device_cpp import optimizer_device_cpp_findings
from .manual_core_optimizer_device_julia import registered_julia_optimizer_findings
from .manual_core_optimizer_device_mojo import optimizer_device_mojo_findings
from .manual_core_optimizer_device_rust import optimizer_device_rust_findings


def optimizer_device_source_findings(
    repository_root: Path,
    registry: ScopeRegistry,
    source_paths: Callable[[Path, PurePosixPath, str], tuple[Path, ...]],
) -> tuple[OptimizerDeviceSourceFinding, ...]:
    """Preserve language selectors and include the Rust and Mojo consumer roles."""

    roles = registry.optimizer_device_roles
    python_findings = optimizer_device_python_findings(
        repository_root,
        (
            *source_paths(repository_root, PurePosixPath("src/python"), ".py"),
            *source_paths(repository_root, PurePosixPath("src/iree"), ".py"),
        ),
        roles,
    )
    cpp_paths = tuple(
        sorted(
            {
                path
                for suffix in sorted(CPP_SOURCE_SUFFIXES)
                for path in source_paths(repository_root, PurePosixPath("src/cpp"), suffix)
            }
        )
    )
    return (
        *python_findings,
        *optimizer_device_cpp_findings(repository_root, cpp_paths, roles),
        *(
            OptimizerDeviceSourceFinding(finding.rule_id, finding.subject, finding.message)
            for finding in optimizer_device_mojo_findings(
                repository_root,
                source_paths(repository_root, PurePosixPath("src/mojo"), ".mojo"),
                roles,
            )
        ),
        *optimizer_device_rust_findings(
            repository_root, source_paths(repository_root, PurePosixPath("src/rust"), ".rs"), roles
        ),
        *(
            OptimizerDeviceSourceFinding(finding.rule_id, finding.subject, finding.message)
            for finding in registered_julia_optimizer_findings(
                repository_root,
                source_paths(repository_root, PurePosixPath("src/julia"), ".jl"),
                roles,
            )
        ),
    )
