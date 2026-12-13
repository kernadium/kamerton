"""Declared standalone feature legs feeding actual objects into one LLVM export."""

from __future__ import annotations

import json
import os
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

from kamerton_build.adapters import rust_source_build
from kamerton_build.adapters.rust_source_inputs import cargo_messages
from kamerton_build.strict_json import load_unique_json
from kamerton_smoke.source_inputs import SourceInputError

from ..coverage_rust import coverage_rust_roots
from . import outputs

_CRATE_NAMES = "__CARGO_LLVM_COV_RUSTC_WRAPPER_CRATE_NAMES"
_WRAPPER_RUSTFLAGS = "__CARGO_LLVM_COV_RUSTC_WRAPPER_RUSTFLAGS"
_PHASE = "KAMERTON_RUST_SOURCE_PHASE"
_MANIFEST = "src/rust/wasm/Cargo.toml"
Capture = Callable[[Sequence[str], Mapping[str, str], str], bytes]


def _standalone_rustflags(root: Path, raw_flags: str) -> str:
    """Keep workspace remapping while clearing standalone cwd so LLVM never doubles wasm/."""
    flags = raw_flags.split("\x1f")
    workspace_remap = ["--remap-path-prefix", f"{root}/src/rust/="]
    if flags[-2:] != workspace_remap:
        raise SourceInputError("auxiliary instrumentation remap flags differ")
    wasm_root = root / "src/rust/wasm"
    return "\x1f".join(
        (
            *flags,
            "--remap-path-prefix",
            f"{wasm_root}=",
            "--remap-path-prefix",
            f"{wasm_root}/src=wasm/src",
            "--remap-path-prefix",
            f"{wasm_root}/tests=wasm/tests",
            "--remap-path-prefix",
            "src/=wasm/src/",
            "--remap-path-prefix",
            "tests/=wasm/tests/",
        )
    )


@dataclass(frozen=True)
class AuxiliaryRecipe:
    """One exact admitted native feature selection, not a second coverage denominator."""

    feature: str
    argv: tuple[str, ...]


def recipes(root: Path) -> tuple[AuxiliaryRecipe, ...]:
    """Require the complete two-feature declaration and its explicit standalone identity."""
    crates = coverage_rust_roots.auxiliary_crates(root)
    decision = cast(dict[str, Any], load_unique_json(root / "spec/decisions/COV-001.json"))
    preparation = decision["execution"]["rust_compiler_input_preparation"]
    rows = preparation.get("auxiliary_collections", [])
    if not crates:
        if rows:
            raise SourceInputError("auxiliary collection has no declared package")
        return ()
    expected: list[dict[str, Any]] = [
        {
            "id": f"rust_wasm_{feature}_native",
            "manifest_path": _MANIFEST,
            "feature": feature,
            "argv": [
                "cargo",
                "+nightly-2026-08-27",
                "test",
                "--manifest-path",
                _MANIFEST,
                "-p",
                "kamerton-wasm",
                "--no-default-features",
                "--features",
                feature,
                "--all-targets",
                "--locked",
                "--offline",
                "--color",
                "never",
            ],
        }
        for feature in ("educational", "optimized")
    ]
    if rows != expected:
        raise SourceInputError("auxiliary exclusive feature collection census differs")
    return tuple(AuxiliaryRecipe(row["feature"], tuple(row["argv"])) for row in expected)


def require_metadata(root: Path, target: Path, metadata: Mapping[str, Any]) -> str:
    """A standalone package is not silently promoted to a native workspace member."""
    members = [row for row in metadata["packages"] if row["id"] in metadata["workspace_members"]]
    if (
        len(members) != 1
        or members[0]["name"] != "kamerton-wasm"
        or Path(members[0]["manifest_path"]) != root / _MANIFEST
        or Path(metadata["workspace_root"]) != root / "src/rust/wasm"
        or Path(metadata["target_directory"]) != target
    ):
        raise SourceInputError("auxiliary Cargo workspace identity differs")
    return str(members[0]["id"])


def object_paths(target: Path, package: str, messages: list[dict[str, Any]]) -> tuple[Path, ...]:
    """Use actual linked artifacts, not globbed names or objects from a previous feature."""
    selected: set[Path] = set()
    library_test = False
    binary_test = False
    host_binary = False
    for row in messages:
        if row["reason"] != "compiler-artifact" or row["package_id"] != package:
            continue
        if row["profile"]["test"]:
            library_test |= bool({"lib", "rlib", "cdylib"}.intersection(row["target"]["kind"]))
            binary_test |= row["target"]["kind"] == ["bin"]
        if row.get("executable") is not None:
            selected.add(Path(row["executable"]))
            host_binary |= row["target"]["kind"] == ["bin"] and not row["profile"]["test"]
        selected.update(Path(name) for name in row["filenames"] if Path(name).suffix == ".so")
    if not library_test or not binary_test or not host_binary:
        raise SourceInputError("auxiliary collection omitted library/export or executable tests")
    if not selected:
        raise SourceInputError("auxiliary collection omitted linked objects")
    for path in selected:
        if (
            not path.is_relative_to(target)
            or path.resolve(strict=True) != path
            or not os.access(path, os.X_OK)
        ):
            raise SourceInputError("auxiliary object is outside its fresh target or not executable")
        outputs.output_identity(path)
    return tuple(sorted(selected))


@dataclass(frozen=True)
class AuxiliaryCollection:
    """Live source/output custody for a successfully executed feature leg."""

    recipe: AuxiliaryRecipe
    target: Path
    environment: Mapping[str, str]
    compile_argv: tuple[str, ...]
    binding: rust_source_build.CompilerBinding
    prepared: Mapping[Path, outputs.OutputIdentity]
    profile_files: frozenset[Path]
    objects: tuple[Path, ...]


def _prepared(
    binding: rust_source_build.CompilerBinding, messages: list[dict[str, Any]]
) -> dict[Path, outputs.OutputIdentity]:
    # The shell embeds no process-producer report. Its engine dependency still receives
    # its own verified binding; all actual shell objects and dep-info retain exact custody.
    # The main collector's four non-test executable binding checks remain unchanged.
    prepared = outputs.prepared_outputs((), messages)
    prepared[binding.embedded] = outputs.output_identity(binding.embedded)
    return prepared


def prepare(
    root: Path,
    attempt: Path,
    recipe: AuxiliaryRecipe,
    instrumented: Mapping[str, str],
    capture: Capture,
) -> AuxiliaryCollection:
    """Discover, bind, compile and execute one exact recipe in a new target directory."""
    directory = attempt / ("wasm-" + recipe.feature)
    directory.mkdir()
    target = directory / "target"
    target.mkdir()
    environment = {**instrumented, "CARGO_TARGET_DIR": str(target)}
    environment["CARGO_LLVM_COV_TARGET_DIR"] = str(target)
    environment["CARGO_LLVM_COV_BUILD_DIR"] = str(target)
    environment[_WRAPPER_RUSTFLAGS] = _standalone_rustflags(
        root, environment.get(_WRAPPER_RUSTFLAGS, "")
    )
    name = "wasm-" + recipe.feature + "-"
    metadata = json.loads(
        capture(
            [
                *recipe.argv[:2],
                "metadata",
                "--manifest-path",
                _MANIFEST,
                "--format-version",
                "1",
                "--locked",
                "--offline",
                "--no-default-features",
                "--features",
                recipe.feature,
            ],
            environment,
            name + "metadata.json",
        )
    )
    package = require_metadata(root, target, metadata)
    member = next(row for row in metadata["packages"] if row["id"] == package)
    crate_name = member["name"].replace("-", "_")
    names = dict.fromkeys(
        (
            crate_name,
            crate_name + "_tests",
            *(row["name"].replace("-", "_") for row in member["targets"]),
        )
    )
    environment[_CRATE_NAMES] = ",".join(names)
    compile_argv = (*recipe.argv, "--no-run", "--message-format=json")
    unverified = {key: value for key, value in environment.items() if key != _PHASE}
    discovered = cargo_messages(capture(compile_argv, unverified, name + "discovery.jsonl"))
    layout = cast(dict[str, Any], load_unique_json(root / "spec/rust-package-layout.json"))
    engine = "rust_" + recipe.feature
    crate = next(row for row in layout["crates"] if row["owner"] == "engine:" + engine)
    binding = rust_source_build.bind_discovered_inputs(
        root,
        engine,
        layout["consumed_inputs"][engine],
        crate,
        rust_source_build.CompilerDiscovery(
            metadata,
            discovered,
            directory,
            instrumented["KAMERTON_SOURCE_COMMIT"],
            ("spec/decisions/COV-001.json", "spec/rust-package-layout.json"),
        ),
    )
    compiled = cargo_messages(capture(compile_argv, environment, name + "compile.jsonl"))
    rust_source_build.verify_final_inputs(binding, compiled)
    prepared = _prepared(binding, compiled)
    objects = object_paths(target, package, compiled)
    profile_files = outputs.debug_profile_files(target)
    capture(recipe.argv, environment, name + "tests.log")
    collection = AuxiliaryCollection(
        recipe, target, environment, compile_argv, binding, prepared, profile_files, objects
    )
    verify(collection, capture, name + "post-test.jsonl")
    return collection


def verify(collection: AuxiliaryCollection, capture: Capture, name: str) -> None:
    """Reject substituted objects, rebuilt units, changed dep-info and stale source trees."""
    outputs.verify_collection_outputs(
        collection.target, collection.prepared, collection.profile_files
    )
    final = cargo_messages(capture(collection.compile_argv, collection.environment, name))
    if any(row.get("fresh") is not True for row in final if row["reason"] == "compiler-artifact"):
        raise SourceInputError("auxiliary final verification rebuilt a compiler output")
    rust_source_build.verify_final_inputs(collection.binding, final)
    if _prepared(collection.binding, final) != collection.prepared:
        raise SourceInputError("auxiliary compiler outputs changed after collection")
    package = next(
        row["package_id"]
        for row in final
        if row["reason"] == "compiler-artifact" and row["target"]["name"] == "kamerton-memory"
    )
    if object_paths(collection.target, package, final) != collection.objects:
        raise SourceInputError("auxiliary final object census differs")


def export_objects(
    root: Path, attempt: Path, collections: Sequence[AuxiliaryCollection]
) -> tuple[str, Path, outputs.OutputIdentity]:
    """Generate only -object operands from authenticated outputs for ONE LLVM export."""
    if [row.recipe.feature for row in collections] != ["educational", "optimized"]:
        raise SourceInputError("auxiliary export is missing an exclusive feature")
    paths: set[Path] = set()
    files: set[tuple[int, int]] = set()
    for collection in collections:
        if not collection.objects:
            raise SourceInputError("auxiliary export is missing an object")
        for path in collection.objects:
            identity = outputs.output_identity(path)
            file = (identity[0], identity[1])
            if (
                path in paths
                or file in files
                or path not in collection.prepared
                or identity != collection.prepared[path]
            ):
                raise SourceInputError(
                    "auxiliary export object is duplicated, stale or substituted"
                )
            paths.add(path)
            files.add(file)
    response = attempt / "auxiliary-objects.rsp"
    # LLVM response files use quoted arguments; no shell evaluation or arbitrary flags.
    arguments = []
    for path in sorted(paths):
        spelling = str(path.relative_to(root))
        if any(character in spelling for character in "\r\n\0"):
            raise SourceInputError("auxiliary object path cannot be a response-file operand")
        quoted = spelling.replace("\\", "\\\\").replace('"', '\\"')
        arguments.append(f'-object\n"{quoted}"\n')
    with response.open("x", encoding="utf-8") as output:
        output.write("".join(arguments))
    flag = "@" + response.relative_to(root).as_posix()
    if any(character.isspace() for character in flag):
        raise SourceInputError("auxiliary response-file argument contains whitespace")
    return flag, response, outputs.output_identity(response)


def verify_export(
    collections: Sequence[AuxiliaryCollection],
    response: tuple[str, Path, outputs.OutputIdentity] | None,
    capture: Capture,
) -> None:
    """Close every feature's output/source custody and the actual export argument file."""
    for collection in collections:
        verify(collection, capture, "wasm-" + collection.recipe.feature + "-final.jsonl")
    if response is not None and outputs.output_identity(response[1]) != response[2]:
        raise SourceInputError("auxiliary export response file changed during collection")
