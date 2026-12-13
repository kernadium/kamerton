"""Interpreted launch identity, distinct from native build artifacts."""

from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import cast

from kamerton_smoke.process import run_direct_child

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
)
from ..streams import digest_record, verify_digest_record
from . import runtime_identity
from .interpreted_runtime_contract import (
    INTERPRETED_ROUTE_CONTRACTS,
    assemble_interpreted_producer,
    build_runtime_query_script,
    verify_interpreted_identity_contract,
    verify_interpreted_producer_contract,
    verify_observed_runtime_facts,
)
from .registered_runtime import runs_on_host_cpu
from .registered_runtime_probe import query_registered_runtime, verify_registered_probe
from .route_inputs import authenticated_reference, reference_path
from .runtime_identity import capture_launch_host, verify_runtime_locks
from .source_binding import (
    SOURCE_FIELDS,
    bound_source_environment,
    capture_source_binding,
    source_projection,
)

__all__ = [
    "capture_runtime_identity",
    "has_interpreted_admission",
    "interpreted_build_configuration",
    "interpreted_producer_from_facts",
    "query_runtime_identity",
    "retained_runtime_identity",
    "runtime_query_argv",
    "verify_interpreted_binding",
    "verify_interpreted_registry",
    "verify_retained_registered_runtime",
    "verify_runtime_identity",
    "verify_runtime_producer",
    "verify_runtime_query_receipt",
]


_INTERPRETED_ADMISSIONS = INTERPRETED_ROUTE_CONTRACTS


def has_interpreted_admission(engine_id: str) -> bool:
    """Only an installed fixed admission selects the interpreted branch."""
    return engine_id in INTERPRETED_ROUTE_CONTRACTS


def interpreted_producer_from_facts(
    root: Path, engine_id: str, source: JsonObject, document: JsonObject
) -> tuple[JsonObject, list[JsonValue]]:
    """Validate observed interpreter facts and assemble the benchmark-owned producer."""
    packages, toolchain = verify_observed_runtime_facts(engine_id, document)
    producer = assemble_interpreted_producer(root, engine_id, source, toolchain)
    return producer, packages


def capture_runtime_identity(
    root: Path,
    interpreter: Path,
    producer: JsonObject,
    packages: list[JsonValue],
    *,
    expected_engine_id: str | None = None,
) -> JsonObject:
    """Hash the real launch binary and authenticate the benchmark-fixed runtime contract."""
    executable = capture_launch_host(interpreter)
    implementation = require_object(producer["implementation"], "runtime implementation")
    # An unregistered producer has no engine_id. Only a caller with an explicitly selected
    # comparison may bind it; never infer admission from its self-reported family_id.
    engine_id = (
        expected_engine_id
        if expected_engine_id is not None
        else require_string(implementation["engine_id"], "registered engine")
    )
    verify_interpreted_producer_contract(engine_id, producer, packages)
    require_object(producer["source"], "runtime source")
    build = require_object(producer["build_artifacts"], "interpreted build absence")
    locks = require_object(producer["dependency_locks"], "runtime dependency locks")
    verify_runtime_locks(root, locks)
    attestation = require_array(producer["toolchain"], "retained runtime attestation")
    identity: JsonObject = {
        "kind": "interpreted_runtime",
        "engine_id": engine_id,
        **capture_source_binding(root, engine_id),
        "executable": executable,
        "launch": _capture_interpreted_launch(interpreter),
        "packages": packages,
        "dependency_locks": locks,
        "runtime_attestation": attestation,
        "build_artifacts": build,
    }
    verify_runtime_producer(identity, producer)
    return identity


def _capture_interpreted_launch(interpreter: Path) -> JsonObject:
    """Bind Python's invoked path/config separately from its authenticated binary inode."""
    if not interpreter.is_absolute() or ".." in interpreter.parts:
        raise BenchmarkError(
            "BENCH_RUNTIME_IDENTITY", "interpreter must be an absolute launch path"
        )
    configurations: list[JsonValue] = []
    for directory in (interpreter.parent, interpreter.parent.parent):
        configuration = directory / "pyvenv.cfg"
        payload = (
            read_regular_file(configuration)
            if configuration.exists() or configuration.is_symlink()
            else None
        )
        configurations.append(
            {
                "path": str(configuration),
                "contents": digest_record(payload) if payload is not None else None,
            }
        )
    record: JsonObject = {
        "path": str(interpreter),
        "pyvenv_cfg": configurations,
    }
    _verify_interpreted_launch(record)
    return record


def _verify_interpreted_launch(value: JsonValue) -> JsonObject:
    """Validate retained pyvenv.cfg digest records without resolving a future host or symlink."""
    record = require_object(value, "interpreted launch")
    require_exact_fields(record, frozenset({"path", "pyvenv_cfg"}), "interpreted launch")
    path = Path(require_string(record["path"], "logical interpreter"))
    if not path.is_absolute() or ".." in path.parts:
        raise BenchmarkError("BENCH_RUNTIME_IDENTITY", "interpreter launch path is invalid")
    configurations = require_array(record["pyvenv_cfg"], "virtual environment candidates")
    directories = (path.parent, path.parent.parent)
    if len(configurations) != len(directories):
        raise BenchmarkError(
            "BENCH_RUNTIME_IDENTITY", "both virtual environment candidates required"
        )
    for candidate, directory in zip(configurations, directories, strict=True):
        configuration = require_object(candidate, "virtual environment config")
        require_exact_fields(configuration, frozenset({"path", "contents"}), "venv config")
        if configuration["path"] != str(directory / "pyvenv.cfg"):
            raise BenchmarkError(
                "BENCH_RUNTIME_IDENTITY", "virtual environment config path differs"
            )
        if configuration["contents"] is not None:
            verify_digest_record(configuration["contents"], "virtual environment config")
    return record


def verify_runtime_producer(identity: JsonObject, producer: JsonObject) -> None:
    """The observed producer must join every retained runtime/source binding."""
    source = require_object(producer["source"], "runtime source")
    engine_id = require_string(identity.get("engine_id"), "engine")
    packages = require_array(identity["packages"], "resolved packages")
    verify_interpreted_producer_contract(engine_id, producer, packages)
    if (
        identity.get("kind") != "interpreted_runtime"
        or identity.get("source_commit") != source.get("commit")
        or identity.get("source_tree") != source.get("tree")
        or identity.get("dependency_locks") != producer.get("dependency_locks")
        or identity.get("runtime_attestation") != producer.get("toolchain")
        or identity.get("build_artifacts") != producer.get("build_artifacts")
    ):
        raise BenchmarkError(
            "BENCH_RUNTIME_IDENTITY", "runtime producer/source attestation differs"
        )


def interpreted_build_configuration(identity: JsonObject) -> JsonObject:
    """Explicit PROTOCOL build absence, never an optimized native-build claim."""
    return {
        "kind": "interpreted_runtime",
        "basis": "actual_route_owned_runtime_attestation",
        "build_artifacts": identity["build_artifacts"],
        "runtime_identity": identity,
        **source_projection(identity),
    }


def verify_interpreted_registry(registry: JsonObject, engine_id: str) -> None:
    """An explicit interpreted absence cannot bypass a registered application build."""
    rows = [
        require_object(value, "component")
        for value in require_array(registry["components"], "components")
    ]
    matches = [row for row in rows if row.get("component_id") == engine_id]
    if len(matches) != 1 or "build" in require_object(matches[0]["gates"], "gates"):
        raise BenchmarkError(
            "BENCH_ENGINE_BUILD", "interpreted build absence differs from registry"
        )


def verify_interpreted_binding(binding: JsonObject, identity: JsonObject) -> None:
    """Join runtime identity to source/launch fields without inventing build outputs."""
    executable = require_object(identity["executable"], "runtime executable")
    launch = _verify_interpreted_launch(identity["launch"])
    argv = require_array(binding["argv"], "runtime argv")
    contract = INTERPRETED_ROUTE_CONTRACTS.get(require_string(identity["engine_id"], "engine"))
    if (
        identity["kind"] != "interpreted_runtime"
        or any(identity[key] != binding[key] for key in ("engine_id", *SOURCE_FIELDS))
        or not argv
        or argv[0] != launch["path"]
        or contract is None
        or argv[1:] != list(contract.launch_suffix)
        or executable["sha256"] != binding["executable_sha256"]
        or executable["byte_count"] != binding["executable_byte_count"]
        or binding["build_commands"] != []
        or binding["build_outputs"] != []
        or binding["build_configuration"] != interpreted_build_configuration(identity)
    ):
        raise BenchmarkError(
            "BENCH_RUNTIME_IDENTITY", "runtime launch/source/build absence differs"
        )


def retained_runtime_identity(root: Path, references: list[JsonValue]) -> JsonObject:
    """Select one authenticated tuple from the existing runtime-input closure."""
    return _retained_runtime_record(root, references)[1]


def _retained_runtime_record(root: Path, references: list[JsonValue]) -> tuple[Path, JsonObject]:
    matches: list[tuple[Path, JsonObject]] = []
    for value in references:
        reference = require_object(value, "runtime input")
        relative = reference_path(reference, identity_only=True)
        if reference.get("role") == "binary_identity":
            continue
        payload = authenticated_reference(root, reference)
        if relative.endswith(".json") and payload.startswith(b"{"):
            document = parse_json_bytes(payload, "runtime input")
            if document.get("kind") in {"interpreted_runtime", "registered_runtime"}:
                matches.append((root / reference_path(reference, identity_only=True), document))
    if len(matches) != 1:
        raise BenchmarkError(
            "BENCH_RUNTIME_IDENTITY", "exactly one retained runtime tuple is required"
        )
    return matches[0]


def verify_retained_registered_runtime(
    query: runtime_identity.RuntimeQuery, references: list[JsonValue]
) -> JsonObject:
    """Reauthenticate the original public GPU observation before any new engine launch."""
    path, identity = _retained_runtime_record(query.root, references)
    execution = require_object(query.execution, "registered probe execution")
    if runs_on_host_cpu(execution):
        return identity
    producer = require_object(identity["producer"], "retained public producer")
    binding: JsonObject = {
        **runtime_identity.source_identity(query.root, engine_id=query.engine_id),
        "repository_root": str(query.root),
        "requested_execution": execution,
        "argv": [str(query.interpreter)],
        "environment": cast(JsonObject, query.environment),
        "producer_identity_sha256": sha256_bytes(canonical_json_bytes(producer)),
    }
    verify_registered_probe(path.parent, binding, identity, authenticate_live_files=True)
    return identity


def runtime_query_argv(query: runtime_identity.RuntimeQuery) -> tuple[str, ...]:
    contract = INTERPRETED_ROUTE_CONTRACTS.get(query.engine_id)
    if contract is None:
        raise BenchmarkError("BENCH_RUNTIME_IDENTITY", "route-owned runtime query is unavailable")
    return (
        "/usr/bin/env",
        "-u",
        "KAMERTON_SOURCE_COMMIT",
        "-u",
        "KAMERTON_SOURCE_TREE",
        *(f"{name}={value}" for name, value in sorted(query.environment.items())),
        str(query.interpreter),
        "-c",
        build_runtime_query_script(contract),
    )


def verify_runtime_query_receipt(
    directory: Path, binding: JsonObject, identity: JsonObject
) -> None:
    """Replay the real bounded query's retained streams, not a synthetic tuple claim."""
    if identity.get("kind") == "registered_runtime":
        verify_registered_probe(directory, binding, identity, authenticate_live_files=False)
        return
    receipt = load_json(directory / "process.json", "runtime query receipt", canonical=True)
    environment = require_object(binding["environment"], "environment")
    if any(not isinstance(value, str) for value in environment.values()):
        raise BenchmarkError("BENCH_RUNTIME_IDENTITY", "runtime query environment is not strings")
    query = runtime_identity.RuntimeQuery(
        Path(require_string(binding["repository_root"], "source root")),
        Path(require_string(require_array(binding["argv"], "argv")[0], "interpreter")),
        require_string(binding["engine_id"], "engine"),
        cast(dict[str, str], environment),
    )
    if receipt["argv"] != list(runtime_query_argv(query)) or (
        receipt["exit_code"] != 0
        or receipt["timed_out"] is not False
        or receipt["launch_error"] is not None
        or receipt["output_complete"] is not True
    ):
        raise BenchmarkError("BENCH_RUNTIME_IDENTITY", "runtime query invocation did not join")
    streams: dict[str, bytes] = {}
    for name in ("stdout", "stderr"):
        streams[name] = read_regular_file(directory / name)
        stream = require_object(receipt[name], "runtime query stream")
        if (stream["total_byte_count"], stream["sha256"], stream["truncated"]) != (
            len(streams[name]),
            sha256_bytes(streams[name]),
            False,
        ):
            raise BenchmarkError(
                "BENCH_RUNTIME_IDENTITY", "runtime query stream differs or truncates"
            )
    if streams["stderr"]:
        raise BenchmarkError("BENCH_RUNTIME_IDENTITY", "runtime query stderr is not empty")
    document = parse_json_bytes(streams["stdout"], "runtime facts")
    packages, toolchain = verify_observed_runtime_facts(query.engine_id, document)
    verify_interpreted_identity_contract(identity)
    if (
        identity.get("kind") != "interpreted_runtime"
        or identity.get("engine_id") != query.engine_id
        or packages != identity["packages"]
        or toolchain != identity["runtime_attestation"]
    ):
        raise BenchmarkError("BENCH_RUNTIME_IDENTITY", "runtime query package set differs")


def query_runtime_identity(query: runtime_identity.RuntimeQuery) -> JsonObject:
    """Recompute actual facts through the same selected interpreter before timing."""
    if query.execution is not None:
        return query_registered_runtime(query)
    source = runtime_identity.source_identity(query.root, engine_id=query.engine_id)
    query = dataclasses.replace(
        query, environment=bound_source_environment(query.environment, source)
    )
    launch = _capture_interpreted_launch(query.interpreter)
    executable = capture_launch_host(query.interpreter)
    argv = runtime_query_argv(query)
    result = run_direct_child(argv, query.root, query.timeout_seconds * 1000, 4 * 1024 * 1024)
    if query.log_directory is not None:
        query.log_directory.mkdir(parents=True)
        for name, payload in (
            ("stdout", result.stdout.retained),
            ("stderr", result.stderr.retained),
        ):
            with (query.log_directory / name).open("xb") as stream:
                stream.write(payload)
        receipt = dataclasses.asdict(result)
        for name in ("stdout", "stderr"):
            require_object(receipt[name], "runtime stream").pop("retained")
        receipt["argv"] = list(argv)
        with (query.log_directory / "process.json").open("xb") as stream:
            stream.write(canonical_json_bytes(receipt))
    if (
        result.exit_code != 0
        or result.timed_out
        or result.launch_error is not None
        or not result.output_complete
        or result.stdout.truncated
        or result.stderr.truncated
        or result.stderr.retained
    ):
        raise BenchmarkError("BENCH_RUNTIME_IDENTITY", "actual runtime query failed or truncated")
    document = parse_json_bytes(result.stdout.retained, "actual runtime facts")
    producer, packages = interpreted_producer_from_facts(
        query.root, query.engine_id, source, document
    )
    identity = capture_runtime_identity(
        query.root, query.interpreter, producer, packages, expected_engine_id=query.engine_id
    )
    if identity["launch"] != launch or identity["executable"] != executable:
        raise BenchmarkError("BENCH_RUNTIME_IDENTITY", "interpreter/config changed during query")
    if identity["engine_id"] != query.engine_id:
        raise BenchmarkError("BENCH_RUNTIME_IDENTITY", "runtime query engine differs")
    return identity


def verify_runtime_identity(expected: JsonObject, actual: JsonObject) -> None:
    """Interpreter, package, source and attestation differences all remain unbound."""
    if expected != actual:
        raise BenchmarkError("BENCH_RUNTIME_IDENTITY", "runtime tuple changed")
