"""Shared complete-policy setup and literal source writes for device-rule fixtures."""

from pathlib import Path

from kamerton_quality.manual_core import manual_core_mutations
from kamerton_quality.manual_core._manual_core_scopes import (
    OptimizerDeviceRole,
    load_scope_registry,
)

_REPOSITORY_ROOT = Path(__file__).resolve().parents[4]


def _fixture(root: Path) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    return manual_core_mutations._copy_policy(_REPOSITORY_ROOT, root)


def _write_source(root: Path, logical_path: Path, source: str) -> None:
    path = root / logical_path
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(source, encoding="utf-8")


def retain_registered_julia_sources(root: Path) -> None:
    """Keep Julia's exact positive scope while another engine is mutated."""
    roles = load_scope_registry(_REPOSITORY_ROOT).optimizer_device_roles
    for role in roles:
        if role.projection_id == "julia":
            for path in role.explicit_source_files:
                manual_core_mutations._copy_native_source(
                    _REPOSITORY_ROOT, root, _REPOSITORY_ROOT / path
                )


def assert_optimizer_device_role_roots(
    role: OptimizerDeviceRole,
    *,
    host_root: Path,
    device_root: Path,
    adapter_root: Path,
) -> None:
    assert tuple(path.as_posix() for path in role.host_optimizer_selector.roots) == (
        host_root.as_posix(),
    )
    assert tuple(path.as_posix() for path in role.device_program_selector.roots) == (
        device_root.as_posix(),
    )
    assert tuple(path.as_posix() for path in role.adapter_selector.roots) == (
        adapter_root.as_posix(),
    )
