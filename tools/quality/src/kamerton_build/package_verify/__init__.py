"""Offline verification gate for Kamerton's published Python and Rust packages."""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import sys
import tempfile
from collections.abc import Sequence
from pathlib import Path

from .. import generate
from ..registry import BuildError, Registry
from .archive import PackageVerifyError, require_full_package_checkout
from .python_packages import verify_python_packages
from .rust_packages import verify_rust_packages

_FALLBACK_TEMP_PARENTS: tuple[Path, ...] = (Path("/tmp"), Path("/var/tmp"))


def _stage_parent_candidates() -> list[Path]:
    candidates: list[Path] = []
    with contextlib.suppress(OSError):
        candidates.append(Path(tempfile.gettempdir()))
    candidates.extend(_FALLBACK_TEMP_PARENTS)
    return candidates


def _open_temporary_stage(resolved_root: Path) -> tempfile.TemporaryDirectory[str]:
    """Create a temporary staging directory outside the checkout before building any package."""
    seen: set[Path] = set()
    for candidate in _stage_parent_candidates():
        try:
            resolved = candidate.resolve(strict=True)
        except OSError:
            continue
        if resolved in seen:
            continue
        seen.add(resolved)
        if (
            not resolved.is_dir()
            or resolved.is_relative_to(resolved_root)
            or not os.access(resolved, os.W_OK | os.X_OK)
        ):
            continue
        try:
            return tempfile.TemporaryDirectory(prefix="kamerton-package-verify-", dir=resolved)
        except OSError:
            continue
    raise PackageVerifyError(
        "No writable temporary staging directory exists outside the repository checkout; "
        "pass --keep-stage with a new path outside the checkout"
    )


def verify_packages(
    root: Path,
    *,
    stage_dir: Path | None = None,
    rust_toolchain: str | None = None,
) -> dict[str, object]:
    """Run generated-asset custody, Python package, and Rust crate offline verification."""
    resolved_root = root.resolve(strict=True)
    version = require_full_package_checkout(resolved_root)
    registry = Registry.load(resolved_root)
    generate.verify(registry)
    if stage_dir is not None:
        if stage_dir.is_symlink() or stage_dir.exists():
            raise PackageVerifyError(
                f"--keep-stage must be a new path that does not already exist: {stage_dir}"
            )
        resolved_stage = stage_dir.parent.resolve(strict=False) / stage_dir.name
        if resolved_stage.is_relative_to(resolved_root):
            raise PackageVerifyError("--keep-stage must be outside the repository checkout")
        resolved_stage.mkdir(parents=True, exist_ok=False)
        return _run_in_stage(resolved_root, resolved_stage, version, rust_toolchain=rust_toolchain)
    with _open_temporary_stage(resolved_root) as temp_name:
        resolved_temp = Path(temp_name).resolve(strict=True)
        return _run_in_stage(resolved_root, resolved_temp, version, rust_toolchain=rust_toolchain)


def _run_in_stage(
    root: Path,
    stage: Path,
    version: str,
    *,
    rust_toolchain: str | None,
) -> dict[str, object]:
    python_report = verify_python_packages(root, stage, version)
    rust_report = verify_rust_packages(root, stage, version, rust_toolchain=rust_toolchain)
    return {
        "schema": "kamerton.package-verify/v1",
        "version": version,
        "python": python_report,
        "rust": rust_report,
    }


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="kamerton_build.package_verify",
        description="Build, audit, and verify Kamerton Python and Rust release packages offline.",
    )
    parser.add_argument(
        "--repository-root",
        type=Path,
        default=Path(),
        help="Path to the Kamerton repository checkout.",
    )
    parser.add_argument(
        "--rust-toolchain",
        default=None,
        help="Optional explicit Rust toolchain version under RUSTUP_HOME (manual pre-tag check).",
    )
    parser.add_argument(
        "--keep-stage",
        type=Path,
        default=None,
        help="Optional outside-checkout directory to retain built archives and staging tree.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print the structured verification report as JSON.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for registered quality_tools.test package verification."""
    arguments = _build_parser().parse_args(argv)
    try:
        report = verify_packages(
            arguments.repository_root,
            stage_dir=arguments.keep_stage,
            rust_toolchain=arguments.rust_toolchain,
        )
    except BuildError as error:
        sys.stderr.write(f"{error}\n")
        return error.code
    if arguments.json:
        print(json.dumps(report, indent=2, sort_keys=True))
    else:
        rust_info = report["rust"]
        assert isinstance(rust_info, dict)
        print(
            f"package_verify OK: version={report['version']} "
            f"rust_channel={rust_info['rust_channel']}"
        )
    return 0
