"""A local cache of the initial weights engines produced, so the reference reads the same bytes.

A timed forward session's preparation writes the engine's initial_parameters TensorPack; the
result keeps only its size and SHA-256 once the bytes exceed the record threshold. Before that
disposal the run copies the bytes once into reference-weights/<sha256>.tpk under its state root,
outside every evidence bundle and outside Git, with <sha256>.json naming the network and seed
they belong to. A digest already cached is never written again. On a cold cache the reference
answer step synthesizes the seeded canonical weights itself and stages each file before renaming
it in. The reference answer step finds the file by network and seed, streams it by checksum, and
refuses bytes whose digest differs.
"""

from __future__ import annotations

import os
import stat
from pathlib import Path
from typing import BinaryIO

from ..jsonio import (
    BenchmarkError,
    JsonObject,
    JsonValue,
    document_json_bytes,
    load_json,
    regular_descriptor_identity,
    require_array,
    require_object,
    require_sha256,
    sha256_bytes,
)
from ..storage.store import FileStore
from ..storage.store_io import load_owned_json, open_stored_directory, owned_parent, replace_at

WEIGHTS_DIRECTORY = Path("reference-weights")
WEIGHTS_SCHEMA = "kamerton.reference-weights/v1"


def file_digest(value: JsonValue) -> JsonObject:
    """Byte count and SHA-256 of a file reference, whatever its path or count spelling."""
    reference = require_object(value, "file reference")
    return {"byte_count": int(str(reference["byte_count"])), "sha256": reference["sha256"]}


def cache_initial_weights(store: FileStore, bundle: Path) -> JsonObject:
    """Copy this run's engine-produced initial weights into the cache once per digest."""
    report = load_owned_json(bundle, bundle / "preparation/outputs/report.json", "init report")
    reference = next(
        require_object(value, "initial output")
        for value in require_array(report["outputs"], "initial outputs")
        if require_object(value, "initial output")["name"] == "initial_parameters"
    )
    digest = file_digest(reference)
    name = require_sha256(digest["sha256"], "weights digest", error_code="BENCH_REFERENCE_WEIGHTS")
    directory = store.root / WEIGHTS_DIRECTORY
    if not (directory / f"{name}.tpk").exists():
        with owned_parent(bundle, bundle / "preparation" / str(reference["path"])) as owned:
            source = os.open(owned[1], os.O_RDONLY | os.O_CLOEXEC | os.O_NOFOLLOW, dir_fd=owned[0])
            try:
                expected = (int(str(digest["byte_count"])), name)
                store.create_once_descriptor(directory / f"{name}.tpk", source, expected)
            finally:
                os.close(source)
    _write_weights_index(
        store,
        directory,
        load_owned_json(bundle, bundle / "profile.json", "result workload"),
        digest,
    )
    return digest


def _weights_index_document(workload: JsonObject, digest: JsonObject) -> JsonObject:
    return {
        "schema": WEIGHTS_SCHEMA,
        "model_configuration": workload["model_configuration"],
        "initialization_input": file_digest(workload["initialization_input"]),
        "parameters": digest,
    }


def _write_weights_index(
    store: FileStore, directory: Path, workload: JsonObject, digest: JsonObject
) -> None:
    name = require_sha256(digest["sha256"], "weights digest", error_code="BENCH_REFERENCE_WEIGHTS")
    if not (directory / f"{name}.json").exists():
        store.create_once_json(
            directory / f"{name}.json", _weights_index_document(workload, digest)
        )


def _identity_at(directory_fd: int, leaf: str) -> tuple[int, str] | None:
    """Byte count and SHA-256 of a cached regular file, or None when it is absent."""
    flags = os.O_RDONLY | os.O_CLOEXEC | os.O_NOFOLLOW | os.O_NONBLOCK
    try:
        descriptor = os.open(leaf, flags, dir_fd=directory_fd)
    except FileNotFoundError:
        return None
    except OSError as error:
        raise BenchmarkError("BENCH_REFERENCE_WEIGHTS", f"cannot read cached {leaf}") from error
    try:
        return regular_descriptor_identity(descriptor, error_code="BENCH_REFERENCE_WEIGHTS")
    finally:
        os.close(descriptor)


def cache_synthesized_weights(directory: Path, workload: JsonObject, payload: bytes) -> JsonObject:
    """Cache seeded canonical weights once per digest, each file staged and renamed into place.

    An existing <sha256>.tpk is kept only when its bytes hash to its name; any other bytes (an
    interrupted earlier write) are not those weights and are replaced. The index is renamed in
    only after the weights are durable, and an index already present must name this workload.
    """
    digest: JsonObject = {"byte_count": len(payload), "sha256": sha256_bytes(payload)}
    name = require_sha256(digest["sha256"], "weights digest", error_code="BENCH_REFERENCE_WEIGHTS")
    index = document_json_bytes(
        _weights_index_document(workload, digest), description=f"{name}.json"
    )
    directory_fd = open_stored_directory(directory, create=True)
    try:
        if _identity_at(directory_fd, f"{name}.tpk") != (len(payload), name):
            replace_at(directory_fd, f"{name}.tpk", payload, stem=f"{name}.tpk")
        existing = _identity_at(directory_fd, f"{name}.json")
        if existing is None:
            replace_at(directory_fd, f"{name}.json", index, stem=f"{name}.json")
        elif existing != (len(index), sha256_bytes(index)):
            raise BenchmarkError(
                "BENCH_REFERENCE_WEIGHTS", f"{name}.json already indexes another network or seed"
            )
    finally:
        os.close(directory_fd)
    return digest


def keep_initial_weights(store: FileStore, bundle: Path, raw: JsonObject) -> None:
    """In a timed forward session, before disposal; a cache failure never fails the run."""
    if raw["report_kind"] != "benchmark" or "forward_session" not in raw:
        return
    try:
        cache_initial_weights(store, bundle)
    except BenchmarkError, OSError, StopIteration:
        return  # Nothing is cached; the answer step then names the missing weights file.


def matching_weights(
    directory: Path, workload: JsonObject, selected: str | None = None
) -> list[JsonObject]:
    """Cached weights digests matching this network and seed, optionally filtered by digest."""
    seed = file_digest(workload["initialization_input"])
    found = sorted(
        (
            require_object(index["parameters"], "cached weights")
            for index in (
                load_json(path, "cached weights index")
                for path in (sorted(directory.glob("*.json")) if directory.is_dir() else [])
            )
            if index.get("schema") == WEIGHTS_SCHEMA
            and index.get("model_configuration") == workload["model_configuration"]
            and index.get("initialization_input") == seed
        ),
        key=lambda row: str(row["sha256"]),
    )
    return [row for row in found if selected is None or row["sha256"] == selected]


def cached_weights(
    directory: Path, workload: JsonObject, selected: str | None = None
) -> JsonObject:
    """The one cached weights digest for this network and seed, or the selected one of several."""
    chosen = matching_weights(directory, workload, selected)
    if len(chosen) != 1:
        found = matching_weights(directory, workload, None)
        digests = ", ".join(str(row["sha256"]) for row in found) or "none"
        raise BenchmarkError(
            "BENCH_REFERENCE_WEIGHTS",
            "need exactly one cached engine weights file for this network and seed "
            f"(cached: {digests}); a timed run of the network fills the cache, and --weights "
            "chooses between engines that produced different weights",
        )
    return chosen[0]


def open_cached_weights(directory: Path, digest: JsonObject) -> BinaryIO:
    """The cached file, opened once without following links, for a streaming reader.

    The caller's TensorPack reader authenticates the exact size, every payload CRC and the
    complete-file SHA-256 while it reads, so the bytes are never held twice in memory.
    """
    name = require_sha256(digest["sha256"], "weights digest", error_code="BENCH_REFERENCE_WEIGHTS")
    try:
        descriptor = os.open(directory / f"{name}.tpk", os.O_RDONLY | os.O_CLOEXEC | os.O_NOFOLLOW)
    except OSError as error:
        raise BenchmarkError(
            "BENCH_REFERENCE_WEIGHTS", f"cannot open the cached weights file {name}.tpk"
        ) from error
    stream = os.fdopen(descriptor, "rb")
    if not stat.S_ISREG(os.fstat(descriptor).st_mode):
        stream.close()
        raise BenchmarkError("BENCH_REFERENCE_WEIGHTS", "the cached weights are not a regular file")
    return stream
