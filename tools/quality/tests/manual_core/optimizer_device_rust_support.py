"""Registered rust_cubecl selector controls and its four required Rust source mutations."""

from pathlib import Path, PurePosixPath

from kamerton_quality.manual_core._manual_core_scopes import OptimizerDeviceRole, SourceSelector
from kamerton_quality.manual_core.manual_core_optimizer_device_rust import (
    optimizer_device_rust_findings,
)

_REPOSITORY_ROOT = Path(__file__).resolve().parents[4]
_SOURCE_ROOT = PurePosixPath("src/rust/cubecl/src")
_HOST_ROOT = _SOURCE_ROOT / "optimizer"
_ADAPTER_ROOT = _SOURCE_ROOT / "backend_adapter/optimizer"
_DEVICE_FILES = tuple(
    _HOST_ROOT / name
    for name in (
        "device_program.rs",
        "device_codec_program.rs",
        "device_reset_program.rs",
        "device_status_program.rs",
    )
)


def _proposed_role() -> OptimizerDeviceRole:
    return OptimizerDeviceRole(
        "rust_cubecl",
        "rust",
        SourceSelector((_SOURCE_ROOT / "optimizer.rs",), (_HOST_ROOT,)),
        SourceSelector(_DEVICE_FILES, ()),
        SourceSelector((_SOURCE_ROOT / "backend_adapter/optimizer.rs",), (_ADAPTER_ROOT,)),
        ("cubecl::prelude",),
        ("cubecl", "burn", "wgpu", "hip"),
        (),
    )


def _write(root: Path, relative: PurePosixPath, source: str) -> None:
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(source, encoding="utf-8")


def _fixture(root: Path) -> Path:
    _write(root, _SOURCE_ROOT / "lib.rs", "mod optimizer; mod backend_adapter;\n")
    _write(
        root,
        _SOURCE_ROOT / "optimizer.rs",
        (
            "mod device_program; mod device_codec_program; mod device_reset_program;\n"
            "mod device_status_program;\n"
            "mod policy; #[cfg(test)] mod tests;\n"
        ),
    )
    for unit in _DEVICE_FILES:
        _write(
            root,
            unit,
            "use cubecl::prelude::*;\n#[cube] fn identity(value: f32) -> f32 { value }\n",
        )
    _write(root, _HOST_ROOT / "policy.rs", "fn select() -> u32 { 0 }\n")
    _write(
        root, _HOST_ROOT / "tests.rs", "use cubecl::prelude::*; use crate::backend_adapter::*;\n"
    )
    _write(root, _SOURCE_ROOT / "backend_adapter.rs", "mod optimizer;\n")
    _write(root, _SOURCE_ROOT / "backend_adapter/optimizer.rs", "fn bind() {}\n")
    return root


def _findings(root: Path, role: OptimizerDeviceRole | None = None) -> tuple[str, ...]:
    paths = tuple(sorted((root / _SOURCE_ROOT).rglob("*.rs")))
    findings = optimizer_device_rust_findings(root, paths, (role or _proposed_role(),))
    return tuple(finding.rule_id for finding in findings)


_BURN_ROOT = PurePosixPath("src/rust/burn/src")
_BURN_PROGRAM = _BURN_ROOT / "optimizer/device_program.rs"


def _burn_role() -> OptimizerDeviceRole:
    return OptimizerDeviceRole(
        "rust_burn",
        "rust",
        SourceSelector((_BURN_ROOT / "optimizer.rs",), (_BURN_ROOT / "optimizer",)),
        SourceSelector((_BURN_PROGRAM,), (_BURN_ROOT / "optimizer/device_program",)),
        SourceSelector(
            (_BURN_ROOT / "backend_adapter/optimizer.rs",),
            (_BURN_ROOT / "backend_adapter/optimizer",),
        ),
        tuple(
            f"burn::tensor::{name}" for name in ("Bool", "FloatDType", "Int", "IntDType", "Tensor")
        ),
        ("burn", "cubecl", "hip", "wgpu"),
        (),
    )


def _burn_findings(root: Path) -> tuple[str, ...]:
    paths = tuple(sorted((root / _BURN_ROOT).rglob("*.rs")))
    return tuple(
        finding.rule_id for finding in optimizer_device_rust_findings(root, paths, (_burn_role(),))
    )


def _burn_fixture(root: Path) -> Path:
    _write(root, _BURN_ROOT / "lib.rs", "mod optimizer; mod backend_adapter;\n")
    _write(root, _BURN_ROOT / "optimizer.rs", "mod device_program; mod policy;\n")
    _write(root, _BURN_ROOT / "optimizer/policy.rs", "fn policy() {}\n")
    _write(root, _BURN_PROGRAM, "use burn::tensor::Tensor; mod reset;\n")
    _write(root, _BURN_ROOT / "optimizer/device_program/reset.rs", "fn reset() {}\n")
    _write(root, _BURN_ROOT / "backend_adapter.rs", "mod optimizer;\n")
    _write(root, _BURN_ROOT / "backend_adapter/optimizer.rs", "fn adapter() {}\n")
    return root
