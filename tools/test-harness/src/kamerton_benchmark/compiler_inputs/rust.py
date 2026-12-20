"""Connect the benchmark's native Rust executable to its exact registered build receipt."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

from kamerton_smoke.input_ownership import SourceInputError
from kamerton_smoke.rust_source_inputs import verify_compiler_receipt

from ..jsonio import (
    MAXIMUM_JSON_BYTES,
    BenchmarkError,
    JsonObject,
    JsonValue,
    load_json,
    parse_json_bytes,
    read_regular_file,
    require_array,
    require_exact_fields,
    require_integer,
    require_object,
    require_string,
    validate_relative_path,
)
from ..runtime.benchmark_source_tree import input_tree_file

_LAYOUT_PATH = "spec/rust-package-layout.json"


@dataclass(frozen=True, slots=True)
class CompilerInputContext:
    source_tree: str | None = None
    git_executable: Path | None = None
    evidence: tuple[Path, JsonObject] | None = None
    standalone_cpu: bool = False


@dataclass(frozen=True, slots=True)
class NativeProducer:
    """The registered build command that a verified compiler receipt names as producer."""

    build_index: int
    argv: JsonValue


def _receipt_path(declaration: JsonObject, *, standalone_cpu: bool = False) -> str:
    declared = validate_relative_path(
        require_string(declaration.get("compiler_inputs"), "Rust compiler receipt"),
        "Rust compiler receipt",
    )
    if not standalone_cpu:
        return declared
    path = Path(declared)
    if not path.name.startswith("build-"):
        raise SourceInputError("standalone CPU Rust receipt cannot be derived from declaration")
    return validate_relative_path(
        (path.parent / f"standalone-cpu-{path.name}").as_posix(),
        "standalone CPU Rust compiler receipt",
    )


def _payload(root: Path, path: str) -> bytes:
    candidate = root / path
    if candidate.resolve(strict=True) != root.resolve(strict=True) / path:
        raise SourceInputError("Rust compiler receipt traverses a symlink")
    return read_regular_file(candidate)


def _verify_reference(payload: bytes, path: str, binding: JsonObject) -> None:
    references = [
        require_object(value, "Rust receipt reference")
        for value in require_array(binding.get("runtime_inputs"), "runtime inputs")
        if require_object(value, "runtime input").get("path") == path
    ]
    if len(references) != 1:
        raise SourceInputError("captured Rust compiler receipt is absent or repeated")
    reference = references[0]
    require_exact_fields(reference, frozenset({"path", "byte_count", "sha256"}), "Rust receipt")
    if (
        require_integer(reference["byte_count"], 0, MAXIMUM_JSON_BYTES, "Rust receipt bytes"),
        reference["sha256"],
    ) != (len(payload), hashlib.sha256(payload).hexdigest()):
        raise SourceInputError("captured Rust compiler receipt differs")


def _source_document(
    root: Path, path: str, context: CompilerInputContext, description: str
) -> JsonObject:
    """Read the current file, or the original one from the bound source tree during replay."""
    if context.source_tree is None:
        return load_json(root / path, description)
    return parse_json_bytes(
        input_tree_file(root, context.source_tree, path, git_executable=context.git_executable),
        "original " + description,
    )


def _registered_command(
    root: Path, engine: str, index: int, context: CompilerInputContext
) -> JsonValue:
    registry = _source_document(root, "spec/quality-gates.json", context, "Rust build registry")
    rows = [
        require_object(value, "Rust component")
        for value in require_array(registry["components"], "components")
        if require_object(value, "component")["component_id"] == engine
    ]
    if len(rows) != 1:
        raise SourceInputError("Rust compiler receipt owner is absent or ambiguous")
    if context.standalone_cpu:
        development = require_object(rows[0].get("development"), "development")
        standalone = require_object(development.get("standalone_cpu_gates"), "standalone CPU gates")
        commands = require_array(standalone.get("build"), "standalone CPU build")
    else:
        commands = require_array(require_object(rows[0]["gates"], "gates")["build"], "build")
    if not 0 <= index < len(commands):
        raise SourceInputError("Rust compiler receipt build index is outside registered recipes")
    return commands[index]


def compiler_project_inputs(
    root: Path, engine: str, declaration: JsonObject, context: CompilerInputContext
) -> tuple[str, ...]:
    """Require prior actual native build data; retained replay never launches Cargo."""
    path = _receipt_path(declaration, standalone_cpu=context.standalone_cpu)
    index = declaration["build_index"]
    if type(index) is not int:
        raise SourceInputError("Rust native build index is not an integer")
    receipt_root = root if context.evidence is None else context.evidence[0]
    payload = _payload(receipt_root, path)
    if context.evidence is not None:
        _verify_reference(payload, path, context.evidence[1])
    receipt = parse_json_bytes(payload, "Rust compiler dependency receipt")
    if (
        receipt.get("engine_id") != engine
        or type(receipt.get("build_index")) is not int
        or receipt["build_index"] != index
        or receipt.get("argv") != _registered_command(root, engine, index, context)
    ):
        raise SourceInputError("Rust compiler receipt differs from the exact registered recipe")
    return verify_compiler_receipt(
        root, receipt, source_tree=context.source_tree, git_executable=context.git_executable
    )


def verified_native_producer(
    root: Path, engine: str, context: CompilerInputContext
) -> NativeProducer | None:
    """Select the native producer through the same receipt verification as the source binding.

    The source-owned layout names the build index; the receipt must match the engine, that index
    and its exact registered command, and its compiler inputs must verify. Engines whose layout
    names no compiler receipt return None and keep attesting every registered build command.
    """
    layout = _source_document(root, _LAYOUT_PATH, context, "Rust compiler layout")
    declarations = require_object(layout.get("consumed_inputs"), "Rust input providers")
    declaration = declarations.get(engine)
    if declaration is None:
        return None
    declared = require_object(declaration, "Rust compiler input provider")
    if "compiler_inputs" not in declared:
        return None
    try:
        compiler_project_inputs(root, engine, declared, context)
        index = declared["build_index"]
        if type(index) is not int:
            raise SourceInputError("Rust native build index is not an integer")
        return NativeProducer(index, _registered_command(root, engine, index, context))
    except (SourceInputError, OSError, ValueError) as error:
        raise BenchmarkError(
            "BENCH_MEAS_BUILD", "the native producer's compiler receipt does not verify"
        ) from error


def retain_compiler_receipt(
    root: Path, engine: str, runtime: list[JsonValue], *, standalone_cpu: bool = False
) -> None:
    """Carry the native read-set proof through ordinary authenticated runtime payloads."""
    if not engine.startswith("rust_"):
        return
    layout = load_json(root / _LAYOUT_PATH, "Rust compiler layout")
    declaration = require_object(
        require_object(layout["consumed_inputs"], "Rust input providers")[engine],
        "Rust compiler input provider",
    )
    if "compiler_inputs" not in declaration:
        return  # Historical explicit declarations are replayed using their original source tree.
    path = _receipt_path(declaration, standalone_cpu=standalone_cpu)
    if any(require_object(value, "runtime input")["path"] == path for value in runtime):
        raise BenchmarkError("BENCH_ENGINE_SOURCE", "Rust compiler receipt is duplicated")
    payload = _payload(root, path)
    reference: JsonObject = {
        "path": path,
        "byte_count": len(payload),
        "sha256": hashlib.sha256(payload).hexdigest(),
    }
    runtime.append(reference)
