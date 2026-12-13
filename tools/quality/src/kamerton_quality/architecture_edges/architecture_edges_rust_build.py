"""Exact Cargo-consumed shared host sources for the existing Rust architecture audit."""

from __future__ import annotations

import tomllib
from collections.abc import Mapping
from pathlib import Path

from .architecture_edges_model import ArchitectureEdgeError
from .architecture_edges_rust import RustCrate, rust_declared_modules


def shared_build_sources(consumer: RustCrate, crates: Mapping[str, RustCrate]) -> frozenset[Path]:
    """Resolve only the two designated shared files, never arbitrary external module paths."""

    shared = crates.get("kamerton_runner_support")
    manifest = tomllib.loads(consumer.manifest_path.read_text(encoding="utf-8"))
    build = manifest.get("package", {}).get("build")
    if not isinstance(build, str):
        return frozenset()
    source = consumer.manifest_path.parent / build
    outside = not source.resolve().is_relative_to(consumer.production_root.resolve())
    if outside and (shared is None or shared.owner != "shared"):
        raise ArchitectureEdgeError("Rust shared build entry has no recorded shared owner")
    if shared is None or shared.owner != "shared":
        return frozenset()
    host_root = shared.manifest_path.parent / "build_support"
    allowed = {host_root / "rustc_identity.rs", host_root / "llvm_bundle.rs"}
    candidates = (
        {source}
        if outside
        else {
            source.parent / override
            for _name, _test, override in rust_declared_modules(source)
            if override is not None and override.startswith("../../runner_support/build_support/")
        }
    )
    resolved = set()
    for candidate in candidates:
        path = candidate.resolve()
        if (
            path not in {item.resolve() for item in allowed}
            or not path.is_file()
            or any(
                item.is_symlink() for item in (candidate, path, *candidate.parents, *path.parents)
            )
        ):
            raise ArchitectureEdgeError("Rust build entry is outside the exact shared designation")
        resolved.add(path)
    return frozenset(resolved)


__all__ = ["shared_build_sources"]
