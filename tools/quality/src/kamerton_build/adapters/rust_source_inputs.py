"""Read actual Cargo compiler/build-script inputs; never infer a whole source-folder union."""

from __future__ import annotations

import json
import os
import re
import sys
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

from kamerton_smoke.rust_source_inputs import parse_dep_info
from kamerton_smoke.source_inputs import SourceInputError, tracked_input_paths


def cargo_messages(payload: bytes) -> list[dict[str, Any]]:
    """Decode the current Cargo JSON event stream and require its terminal success."""
    rows = [json.loads(line) for line in payload.splitlines() if line.strip()]
    if not rows or rows[-1] != {"reason": "build-finished", "success": True}:
        raise SourceInputError("Cargo discovery did not finish successfully")
    if any(not isinstance(row, dict) or "reason" not in row for row in rows):
        raise SourceInputError("Cargo discovery contains malformed messages")
    return rows


def dep_info_paths(path: Path, working_directory: Path) -> tuple[Path, ...]:
    """Read compiler-emitted Make dependencies, refusing unsupported ambiguous syntax."""
    return parse_dep_info(path.read_text(encoding="utf-8"), working_directory.absolute())


def _unit_output_directory(directory: Path) -> bool:
    """Recognize Cargo's package/unit/out layout from the exact published output path."""
    return (
        directory.name == "out"
        and re.fullmatch(r"[0-9a-f]{16}", directory.parent.name) is not None
        and directory.parent.parent.parent.name == "build"
    )


def _linked_binary_dep_info(artifact: Path, target: Mapping[str, Any]) -> Path:
    """Cargo test may leave a stale canonical .d; follow the exact hardlinked compiler output."""
    if not artifact.is_file() or artifact.is_symlink():
        raise SourceInputError("Cargo binary is not a regular unsymlinked compiler output")
    stem = target["name"].replace("-", "_")
    prefix = stem + "-"
    candidates = [
        *(artifact.parent / "deps").glob(prefix + "*"),
        *(artifact.parent / "build").glob("*/*/out/" + stem),
    ]
    aliases = [
        path
        for path in candidates
        if path.parent.name == "deps" or _unit_output_directory(path.parent)
        if path.suffix == ""
        and not path.is_symlink()
        and path.is_file()
        and path.samefile(artifact)
    ]
    if len(aliases) != 1:
        raise SourceInputError("Cargo binary has no unique exact linked compiler output")
    return aliases[0].with_name(aliases[0].name + ".d")


def artifact_dep_info(row: Mapping[str, Any]) -> tuple[Path, ...]:
    """Locate only dep-info named by the exact current Cargo artifact, never newest files."""
    result = set()
    for name in row["filenames"]:
        artifact = Path(name)
        unit_output = _unit_output_directory(artifact.parent)
        if unit_output and (not artifact.is_file() or artifact.is_symlink()):
            raise SourceInputError("Cargo unit artifact is not a regular unsymlinked output")
        if artifact.suffix in {".rlib", ".rmeta", ".so", ".dylib", ".dll", ".a"}:
            stem = (
                artifact.stem.removeprefix("lib")
                if artifact.parent.name == "deps" or unit_output
                else artifact.stem
            )
            candidate = artifact.parent / (stem + ".d")
        elif row["target"]["kind"] == ["bin"] and artifact.suffix == ".wasm":
            candidate = artifact.with_suffix(".d")
        elif unit_output:
            candidate = artifact.with_name(artifact.name + ".d")
        elif row["target"]["kind"] == ["bin"] and artifact.parent.name != "deps":
            candidate = _linked_binary_dep_info(artifact, row["target"])
        elif row["target"]["kind"] == ["custom-build"]:
            suffix = artifact.parent.name.rsplit("-", 1)[-1]
            stem = row["target"]["name"].replace("-", "_")
            candidate = artifact.parent / (stem + "-" + suffix + ".d")
        else:
            candidate = artifact.with_name(artifact.name + ".d")
        if not candidate.is_file() or candidate.is_symlink():
            raise SourceInputError("current Cargo artifact has no exact compiler dep-info")
        result.add(candidate)
    if not result:
        raise SourceInputError("current Cargo artifact omitted its compiler outputs")
    return tuple(sorted(result))


def _project_path(root: Path, path: Path, outputs: tuple[Path, ...]) -> str | None:
    absolute = Path(os.path.normpath(path.absolute()))
    if any(absolute.is_relative_to(output) for output in outputs):
        return None
    if not absolute.is_relative_to(root):
        return None  # External compiler/runtime packages retain their existing exact identities.
    resolved = path.absolute().resolve(strict=True)
    if resolved != absolute or absolute.is_symlink() or not absolute.is_file():
        raise SourceInputError("project compiler input is not a regular unsymlinked file")
    return absolute.relative_to(root).as_posix()


def _script_inputs(
    root: Path, row: Mapping[str, Any], packages: Mapping[str, Any]
) -> Iterable[Path]:
    package = packages.get(row["package_id"])
    if package is None:
        raise SourceInputError("Cargo build script is outside its metadata graph")
    manifest = Path(package["manifest_path"])
    if not manifest.is_relative_to(root):
        return ()
    directory = Path(row["out_dir"])
    output = directory.parent / ("run/stdout" if _unit_output_directory(directory) else "output")
    if output.is_symlink():
        raise SourceInputError("Cargo build-script output traverses a symlink")
    if not output.is_file():
        raise SourceInputError("current Cargo build script has no exact output log")
    paths = [
        (manifest.parent / line.split("=", 1)[1]).absolute()
        for line in output.read_text(encoding="utf-8").splitlines()
        if line.startswith(("cargo:rerun-if-changed=", "cargo::rerun-if-changed="))
    ]
    if not paths:
        raise SourceInputError("project build script has unsupported implicit package inputs")
    return paths


def _python_inputs(root: Path) -> set[str]:
    result = set()
    runtimes = tuple(Path(prefix).absolute() for prefix in (sys.prefix, sys.base_prefix))
    if any(
        root.resolve(strict=True).is_relative_to(prefix.resolve(strict=True)) for prefix in runtimes
    ):
        raise SourceInputError("repository root is inside the Python runtime prefix")
    for module in tuple(sys.modules.values()):
        name = getattr(module, "__file__", None)
        if name is not None:
            path = Path(name).absolute()
            lexical = Path(os.path.normpath(path))
            if path.suffix == ".py" and path.is_relative_to(root):
                # The locked interpreter/package closure owns its runtime modules,
                # including a local lib64 -> lib alias, not the project Git census.
                # A runtime-looking alias escaping that prefix still reaches the
                # strict project-input path check below.
                if any(
                    lexical.is_relative_to(prefix)
                    and path.resolve(strict=True).is_relative_to(prefix.resolve(strict=True))
                    for prefix in runtimes
                ):
                    continue
                selected = _project_path(root, path, ())
                if selected is not None:
                    result.add(selected)
    return result


def compiler_read_paths(
    root: Path, metadata: Mapping[str, Any], messages: list[dict[str, Any]]
) -> tuple[str, ...]:
    """Keep the actual compiler read set separate from additional build/configuration inputs."""
    workspace = Path(metadata["workspace_root"]).resolve(strict=True)
    target = Path(metadata["target_directory"]).resolve(strict=True)
    inputs = set()
    tracked = frozenset(tracked_input_paths(root))
    for row in messages:
        if row["reason"] == "compiler-artifact":
            for dep_info in artifact_dep_info(row):
                for path in dep_info_paths(dep_info, workspace):
                    if (
                        path.is_relative_to(target)
                        and path.is_relative_to(root)
                        and path.relative_to(root).as_posix() in tracked
                    ):
                        raise SourceInputError("tracked compiler source is inside Cargo outputs")
                    selected = _project_path(root, path, (target,))
                    if selected is not None:
                        inputs.add(selected)
    return tuple(sorted(inputs, key=lambda value: value.encode("utf-8")))


def _manifest_inputs(root: Path, metadata: Mapping[str, Any], target: Path) -> set[str]:
    result = set()
    for package in metadata["packages"]:
        selected = _project_path(root, Path(package["manifest_path"]), (target,))
        if selected is not None:
            result.add(selected)
    return result


def _cargo_configurations(root: Path, workspace: Path, target: Path) -> set[str]:
    result = set()
    for directory in (workspace, *workspace.parents):
        if not directory.is_relative_to(root):
            break
        for name in ("Cargo.lock", "rust-toolchain.toml", ".cargo/config", ".cargo/config.toml"):
            path = directory / name
            if path.exists():
                selected = _project_path(root, path, (target,))
                if selected is not None:
                    result.add(selected)
    return result


def compiler_input_paths(
    root: Path,
    metadata: Mapping[str, Any],
    messages: list[dict[str, Any]],
    *,
    configuration_paths: Sequence[str] = (),
) -> tuple[str, ...]:
    """Combine all actual units, proc macros, build scripts and configured Cargo metadata."""
    root = root.resolve(strict=True)
    workspace = Path(metadata["workspace_root"]).resolve(strict=True)
    target = Path(metadata["target_directory"]).resolve(strict=True)
    if not workspace.is_relative_to(root) or target == root:
        raise SourceInputError("Cargo workspace/output roots are not designated")
    packages = {row["id"]: row for row in metadata["packages"]}
    inputs = _python_inputs(root) | set(compiler_read_paths(root, metadata, messages))
    inputs.update(
        {
            "spec/quality-gates.json",
            "spec/engines.json",
            "spec/rust-package-layout.json",
            "spec/assets/consumed-versions.json",
        }
    )
    inputs.update(_manifest_inputs(root, metadata, target))
    inputs.update(_cargo_configurations(root, workspace, target))
    inputs.update(configuration_paths)
    for row in messages:
        reason = row["reason"]
        paths: Iterable[Path] = ()
        if reason == "build-script-executed":
            paths = _script_inputs(root, row, packages)
        for path in paths:
            if path.is_dir() and path.is_relative_to(root) and not path.is_relative_to(target):
                raise SourceInputError(
                    "project build script directory input needs exact declaration"
                )
            selected = _project_path(root, path, (target,))
            if selected is not None:
                inputs.add(selected)
    # Every manifest in workspace_members participates in Cargo workspace/lock resolution.
    inputs.add((workspace / "Cargo.toml").relative_to(root).as_posix())
    tracked = frozenset(tracked_input_paths(root))
    if not inputs or not inputs.issubset(tracked):
        raise SourceInputError("configured Cargo input is not tracked")
    return tuple(sorted(inputs, key=lambda value: value.encode("utf-8")))


def compiler_input_evidence(
    root: Path,
    metadata: Mapping[str, Any],
    messages: list[dict[str, Any]],
    *,
    configuration_paths: Sequence[str] = (),
) -> dict[str, Any]:
    """Retain the exact successful compile's rules and separately observed build inputs."""
    paths = compiler_input_paths(root, metadata, messages, configuration_paths=configuration_paths)
    compiler_paths = compiler_read_paths(root, metadata, messages)
    dep_infos = {
        path
        for row in messages
        if row["reason"] == "compiler-artifact"
        for path in artifact_dep_info(row)
    }
    return {
        "repository_root": str(root),
        "workspace_root": Path(metadata["workspace_root"]).relative_to(root).as_posix(),
        "target_directory": Path(metadata["target_directory"]).relative_to(root).as_posix(),
        "compiler_units": [
            {"path": path.relative_to(root).as_posix(), "content": path.read_text(encoding="utf-8")}
            for path in sorted(dep_infos)
        ],
        "build_inputs": sorted(set(paths) - set(compiler_paths)),
    }
