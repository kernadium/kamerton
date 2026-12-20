"""Create-once registered-output deployment, retaining original build identities."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from ..jsonio import (
    BenchmarkError,
    JsonObject,
    JsonValue,
    canonical_json_bytes,
    open_authenticated_directory,
    open_parent_at,
    parse_json_bytes,
    regular_descriptor_identity,
    require_array,
    require_exact_fields,
    require_integer,
    require_object,
    require_string,
    sha256_bytes,
)
from ..storage.store import FileStore
from . import runtime_identity
from .route_inputs import authenticated_reference, reference_path, verify_reference_identity
from .source_binding import SOURCE_FIELDS

STAGING_ROLE = "registered_output_staging"
STAGING_SCHEMA = "kamerton.registered-output-staging/v1"


@dataclass(frozen=True, slots=True)
class StagingSource:
    engine_id: str
    dependency_evidence: JsonObject | None
    standalone_cpu: bool = False


def _open_output(root: Path, reference: JsonObject) -> int:
    relative = reference_path(reference)
    directory = open_authenticated_directory(root)
    try:
        parent, leaf = open_parent_at(directory, tuple(relative.split("/")), create=False)
        try:
            return os.open(
                leaf, os.O_RDONLY | os.O_CLOEXEC | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=parent
            )
        finally:
            os.close(parent)
    finally:
        os.close(directory)


def _verify_source(root: Path, reference: JsonObject) -> None:
    descriptor = _open_output(root, reference)
    try:
        actual = regular_descriptor_identity(descriptor)
    finally:
        os.close(descriptor)
    if actual != (reference["byte_count"], reference["sha256"]):
        raise BenchmarkError("BENCH_OUTPUT_STAGING", "registered output identity differs")


def stage_registered_outputs(
    root: Path,
    outputs: list[JsonValue],
    executable: Path,
    store: FileStore,
    *,
    source: StagingSource,
) -> tuple[Path, JsonObject | None]:
    """Deploy multiply-linked outputs only after an explicit no-relative-dependency witness.

    This is not dependency discovery. Routes requiring neighbours must supply their
    complete deployment closure through an existing deployment mechanism or refuse.
    """
    records: list[JsonValue] = []
    dependency_evidence = source.dependency_evidence
    selected = executable
    for value in outputs:
        original = require_object(value, "registered output")
        descriptor = _open_output(root, original)
        try:
            expected = (
                require_integer(original["byte_count"], 0, 1 << 63, "output size"),
                require_string(original["sha256"], "output digest"),
            )
            if regular_descriptor_identity(descriptor) != expected:
                raise BenchmarkError("BENCH_OUTPUT_STAGING", "registered output identity differs")
            if os.fstat(descriptor).st_nlink == 1:
                continue
            if dependency_evidence is None:
                raise BenchmarkError(
                    "BENCH_OUTPUT_STAGING", "deployment dependency evidence absent"
                )
            authenticated_reference(root, dependency_evidence)
            relative = Path("outputs") / reference_path(original)
            destination = store.root / relative
            store.create_once_descriptor(destination, descriptor, expected)
            physical = destination.resolve(strict=True)
            staged: JsonObject = {
                "path": physical.relative_to(root).as_posix(),
                "byte_count": original["byte_count"],
                "sha256": original["sha256"],
            }
            records.append({"registered_output": original, "staged_output": staged})
            if root / str(original["path"]) == executable:
                selected = physical
        finally:
            os.close(descriptor)
    if not records:
        return executable, None
    receipt: JsonObject = {
        "schema": STAGING_SCHEMA,
        **runtime_identity.source_identity(
            root, engine_id=source.engine_id, standalone_cpu=source.standalone_cpu
        ),
        "dependency_basis": "no_executable_relative_dependencies",
        "dependency_evidence": dependency_evidence,
        "outputs": records,
    }
    payload = canonical_json_bytes(receipt)
    store.create_once_bytes(store.root / "receipt.json", payload)
    path = (store.root / "receipt.json").resolve(strict=True).relative_to(root).as_posix()
    return selected, {
        "path": path,
        "byte_count": len(payload),
        "sha256": sha256_bytes(payload),
        "role": STAGING_ROLE,
    }


def staging_receipt(root: Path, declaration: JsonObject) -> JsonObject | None:
    """Read one bounded retained receipt; binary payloads never enter replay custody."""
    references = [
        require_object(value, "runtime input")
        for value in require_array(declaration["runtime_inputs"], "runtime inputs")
        if require_object(value, "runtime input").get("role") == STAGING_ROLE
    ]
    if len(references) > 1:
        raise BenchmarkError("BENCH_OUTPUT_STAGING", "ambiguous staging receipt")
    if not references:
        return None
    reference = {key: value for key, value in references[0].items() if key != "role"}
    receipt = parse_json_bytes(authenticated_reference(root, reference), "staging receipt")
    require_exact_fields(
        receipt,
        frozenset(
            {
                "schema",
                *SOURCE_FIELDS,
                "dependency_basis",
                "dependency_evidence",
                "outputs",
            }
        ),
        "staging receipt",
    )
    if (
        receipt["schema"] != STAGING_SCHEMA
        or receipt["dependency_basis"] != "no_executable_relative_dependencies"
    ):
        raise BenchmarkError("BENCH_OUTPUT_STAGING", "unsupported deployment dependency basis")
    evidence = require_object(receipt["dependency_evidence"], "dependency evidence")
    if evidence not in require_array(declaration["runtime_inputs"], "runtime inputs"):
        raise BenchmarkError("BENCH_OUTPUT_STAGING", "dependency evidence is not retained")
    authenticated_reference(root, evidence)
    return receipt


def verify_output_staging(
    root: Path,
    declaration: JsonObject,
    source: JsonObject,
    *,
    live: bool,
) -> list[JsonValue]:
    """Join original outputs, deployment, source and exact argv without future-host replay."""
    receipt = staging_receipt(root, declaration)
    rows = [] if receipt is None else require_array(receipt["outputs"], "staged outputs")
    if receipt is not None and not rows:
        raise BenchmarkError("BENCH_OUTPUT_STAGING", "staging receipt has no outputs")
    if receipt is not None and any(receipt[name] != source[name] for name in SOURCE_FIELDS):
        raise BenchmarkError("BENCH_OUTPUT_STAGING", "staging producer source differs")
    originals = require_array(declaration["build_outputs"], "build outputs")
    seen: set[str] = set()
    argv = require_array(declaration["argv"], "argv")
    executable = Path(require_string(argv[0], "executable"))
    producer_root = (
        root if live else Path(require_string(declaration["repository_root"], "producer root"))
    )
    for value in rows:
        row = require_object(value, "staging output")
        require_exact_fields(
            row, frozenset({"registered_output", "staged_output"}), "staging output"
        )
        original = require_object(row["registered_output"], "registered output")
        staged = require_object(row["staged_output"], "staged output")
        path, staged_path = reference_path(original), reference_path(staged)
        if (
            original not in originals
            or path in seen
            or path == staged_path
            or any(original[name] != staged[name] for name in ("byte_count", "sha256"))
        ):
            raise BenchmarkError("BENCH_OUTPUT_STAGING", "registered/staged identity join differs")
        seen.add(path)
        if live:
            _verify_source(root, original)
            verify_reference_identity(root, staged)
    allowed = [
        require_object(require_object(value, "row")["staged_output"], "staged") for value in rows
    ]
    allowed.extend(
        require_object(value, "output")
        for value in originals
        if require_object(value, "output")["path"] not in seen
    )
    if rows and not any(producer_root / str(value["path"]) == executable for value in allowed):
        raise BenchmarkError("BENCH_OUTPUT_STAGING", "argv does not select staged executable")
    if live:
        for value in originals:
            original = require_object(value, "registered output")
            if original["path"] not in seen:
                verify_reference_identity(root, original)
    return rows
