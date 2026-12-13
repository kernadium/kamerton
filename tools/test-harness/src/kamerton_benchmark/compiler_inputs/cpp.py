"""Native C++ compiler-receipt capture and retained-source replay."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import cast

from kamerton_smoke.cpp_configure_inputs import verify_registered_recipe
from kamerton_smoke.cpp_receipt_inputs import decode_receipt
from kamerton_smoke.cpp_source_inputs import verify_receipt
from kamerton_smoke.input_ownership import SourceInputError

from ..jsonio import (
    BenchmarkError,
    JsonObject,
    JsonValue,
    canonical_json_bytes,
    load_json,
    parse_json_bytes,
    read_regular_file,
    require_array,
    require_exact_fields,
    require_object,
    require_string,
    sha256_bytes,
    validate_relative_path,
)
from ..runtime.benchmark_source_tree import input_tree_file


@dataclass(frozen=True, slots=True)
class CompilerInputContext:
    source_tree: str | None = None
    git_executable: Path | None = None
    evidence: tuple[Path, JsonObject] | None = None


def cpp_output_path(root: Path, engine: str, commands: list[JsonValue]) -> str:
    """Select the registered native Release image, not a caller-chosen executable."""
    if engine not in {"cpp_hip", "cpp_kokkos"}:
        raise BenchmarkError("BENCH_ENGINE_LAYOUT", "native C++ build intent is unavailable")
    layout = load_json(root / "spec/cpp-package-layout.json", "C++ package layout")
    rows = [
        require_object(value, "C++ engine")
        for value in require_array(layout["engines"], "C++ engines")
        if require_object(value, "C++ engine").get("engine_id") == engine
    ]
    if len(rows) != 1:
        raise BenchmarkError("BENCH_ENGINE_LAYOUT", "C++ shipping executable is ambiguous")
    executable = require_object(rows[0]["executable"], "C++ executable")
    name = validate_relative_path(require_string(executable["name"], "C++ name"), "C++ name")
    if Path(name).name != name:
        raise BenchmarkError("BENCH_ENGINE_LAYOUT", "C++ executable name must be a basename")
    project = Path(
        validate_relative_path(
            require_string(executable["project_path"], "C++ project"), "C++ project"
        )
    ).parent.as_posix()
    provider = require_object(
        require_object(layout["consumed_inputs"], "C++ input providers")[engine], "C++ provider"
    )
    directory = Path(compiler_receipt_path(provider)).parent
    _require_cpp_build(commands, project, directory.as_posix())
    return (directory / name).as_posix()


def _require_cpp_build(commands: list[JsonValue], project: str, directory: str) -> None:
    """Join the output selector to its explicit registered Release configure/build rows."""
    configurations: list[list[str]] = []
    built = False
    for value in commands:
        command = [
            require_string(item, "C++ build argument") for item in require_array(value, "argv")
        ]
        if not command or command[0] != "cmake":
            continue
        selectors = {
            item: command[index + 1]
            for index, item in enumerate(command[:-1])
            if item in {"-S", "-B", "--build"}
        }
        if selectors.get("-S") == project and selectors.get("-B") == directory:
            configurations.append(command)
        built = built or selectors.get("--build") == directory
    if (
        len(configurations) != 1
        or "-DCMAKE_BUILD_TYPE=Release" not in configurations[0]
        or not built
    ):
        raise BenchmarkError(
            "BENCH_ENGINE_BUILD", "C++ compiler directory has no registered Release build"
        )


def cpp_producer_digest(
    producer: JsonObject,
    binding: JsonObject,
    *,
    receipt: JsonObject,
) -> str:
    """Join an actual decoded snapshot producer to this exact image and compiler proof."""
    outputs = require_array(binding["build_outputs"], "native outputs")
    if len(outputs) != 1:
        raise BenchmarkError("BENCH_ENGINE_SOURCE", "native producer requires its exact image")
    executable = require_object(outputs[0], "native image")
    engine = require_string(binding["engine_id"], "engine")
    producer_root = Path(require_string(binding["repository_root"], "producer root"))
    implementation = require_object(producer["implementation"], "native implementation")
    native_source = require_object(producer["source"], "native source")
    native_artifacts = require_object(producer["build_artifacts"], "native build artifacts")
    expected = sorted(
        [
            {"path": str(producer_root / str(row["path"])), "sha256": row["sha256"]}
            for row in (executable, receipt)
        ],
        key=lambda row: str(row["path"]),
    )
    if (
        engine not in {"cpp_hip", "cpp_kokkos"}
        or implementation["projection_id"] != "cpp"
        or implementation["engine_id"] != engine
        or implementation["family_id"] != engine
        or implementation["registered"] is not True
        or native_source["commit"] not in (None, binding["source_commit"])
        or native_source["tree"] != binding["source_tree"]
        or native_artifacts["absence_reason"] is not None
        or native_artifacts["files"] != expected
    ):
        raise BenchmarkError("BENCH_ENGINE_SOURCE", "native producer source/image/receipt differs")
    return sha256_bytes(canonical_json_bytes(producer))


def compiler_receipt_path(declaration: JsonObject) -> str:
    return validate_relative_path(
        require_string(declaration.get("compiler_inputs"), "native compiler receipt"),
        "native compiler receipt",
    )


def compiler_project_inputs(
    root: Path,
    engine: str,
    declaration: JsonObject,
    context: CompilerInputContext,
) -> tuple[str, ...]:
    """Replay captured native evidence, never a caller's self-consistent source subset."""
    path = compiler_receipt_path(declaration)
    receipt_root = root if context.evidence is None else context.evidence[0]
    target = receipt_root / path
    if target.resolve(strict=True) != receipt_root.resolve(strict=True) / path:
        raise SourceInputError("native compiler receipt traverses a symlink")
    payload = read_regular_file(target)
    if context.evidence is not None:
        binding = context.evidence[1]
        references = [
            require_object(value, "native compiler receipt reference")
            for value in require_array(binding.get("runtime_inputs"), "native runtime inputs")
            if require_object(value, "native runtime input").get("path") == path
        ]
        if len(references) != 1:
            raise BenchmarkError(
                "BENCH_ENGINE_SOURCE", "captured native compiler receipt is absent"
            )
        reference = references[0]
        require_exact_fields(
            reference, frozenset({"path", "byte_count", "sha256"}), "native receipt"
        )
        if (reference["byte_count"], reference["sha256"]) != (
            len(payload),
            hashlib.sha256(payload).hexdigest(),
        ):
            raise BenchmarkError("BENCH_ENGINE_SOURCE", "captured native compiler receipt differs")
    receipt = decode_receipt(
        cast(dict[str, object], parse_json_bytes(payload, "native compiler dependency receipt"))
    )
    registry = (
        load_json(root / "spec/quality-gates.json", "native build registry")
        if context.source_tree is None
        else parse_json_bytes(
            input_tree_file(
                root,
                context.source_tree,
                "spec/quality-gates.json",
                git_executable=context.git_executable,
            ),
            "original native build registry",
        )
    )
    verify_registered_recipe(receipt.get("build_recipe"), registry, engine)
    recipe = require_object(cast(JsonValue, receipt["build_recipe"]), "native build recipe")
    if Path(str(recipe["repository"])) / Path(path).parent != Path(str(recipe["build"])):
        raise SourceInputError("native compiler receipt build differs from its registered selector")
    if context.source_tree is None:
        if Path(str(recipe["repository"])) != root.resolve(strict=True):
            raise SourceInputError("live native compiler receipt belongs to another repository")
        database = root / Path(path).parent / "compile_commands.json"
        if hashlib.sha256(read_regular_file(database)).hexdigest() != receipt.get(
            "compile_commands_sha256"
        ):
            raise SourceInputError("native compile command database changed after discovery")
    return verify_receipt(
        root,
        receipt,
        engine,
        source_tree=context.source_tree,
        git_executable=context.git_executable,
    )


def compiler_receipt_reference(root: Path, engine: str) -> JsonObject:
    layout = load_json(root / "spec/cpp-package-layout.json", "native compiler layout")
    declaration = require_object(
        require_object(layout["consumed_inputs"], "native input providers")[engine],
        "native compiler input provider",
    )
    path = compiler_receipt_path(declaration)
    target = root.resolve(strict=True) / path
    if target.resolve(strict=True) != target:
        raise BenchmarkError("BENCH_ENGINE_SOURCE", "native compiler receipt traverses a symlink")
    payload = read_regular_file(target)
    return {"path": path, "byte_count": len(payload), "sha256": hashlib.sha256(payload).hexdigest()}


def retain_compiler_receipt(root: Path, engine: str, runtime: list[JsonValue]) -> None:
    """Use the normal retained runtime-payload mechanism for the native read-set proof."""
    if engine not in {"cpp_hip", "cpp_kokkos"}:
        return
    receipt = compiler_receipt_reference(root, engine)
    if any(require_object(value, "runtime input")["path"] == receipt["path"] for value in runtime):
        raise BenchmarkError("BENCH_ENGINE_SOURCE", "native compiler receipt is duplicated")
    runtime.append(receipt)
