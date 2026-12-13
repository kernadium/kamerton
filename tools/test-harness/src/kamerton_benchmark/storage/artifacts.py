"""Bounded artifact records, manifest construction, and durable publication."""

from __future__ import annotations

import os
import re
from fractions import Fraction
from pathlib import Path

from ..jsonio import (
    BenchmarkError,
    JsonObject,
    JsonValue,
    canonical_json_bytes,
    load_json,
    parse_json_bytes,
    read_regular_file,
    require_array,
    require_integer,
    require_object,
    require_string,
    sha256_bytes,
    validate_public_document,
)
from ..models import BenchmarkCell, BenchmarkPlan
from .payload_records import (
    RECORD_THRESHOLD_BYTES,
    is_record_path,
    is_recordable_location,
    recorded_identity,
    retained_trained_weights_limit,
)
from .store_io import stream_file_record

_TRAIN_COMPLETION_FILE_COUNT = 5
_MINIMUM_INTERVAL_SAMPLES = 2

MANIFEST_SCHEMA = "kamerton.benchmark-cell-manifest/v1"


def file_record(root: Path, path: Path) -> JsonObject:
    """Identity of one retained file; disposable large binaries stay only as validated records."""
    if is_record_path(path):
        recorded_identity(root, path)
    try:
        size = path.stat(follow_symlinks=False).st_size
    except OSError as error:
        raise BenchmarkError("BENCH_FILE_READ", f"cannot read regular file {path}") from error
    if size > RECORD_THRESHOLD_BYTES:
        trained_limit = retained_trained_weights_limit(path)
        if trained_limit is not None:
            if size > trained_limit:
                raise BenchmarkError(
                    "BENCH_TRAIN_ARTIFACT", "retained trained weights exceed model extent"
                )
            observed = stream_file_record(path.parent.parent, path)
            if int(str(observed["byte_count"])) > trained_limit:
                raise BenchmarkError(
                    "BENCH_TRAIN_ARTIFACT", "retained trained weights exceed model extent"
                )
            return {
                "byte_count": observed["byte_count"],
                "path": path.relative_to(root).as_posix(),
                "sha256": observed["sha256"],
            }
        if is_recordable_location(path):
            raise BenchmarkError(
                "BENCH_PAYLOAD_RECORD",
                "retained evidence keeps a large binary's record, never a copy",
            )
    # Any other file keeps the 16 MiB JSON budget of the ordinary reader below.
    serialized = read_regular_file(path)
    return {
        "byte_count": len(serialized),
        "path": path.relative_to(root).as_posix(),
        "sha256": sha256_bytes(serialized),
    }


def sample_artifact_records(root: Path, directory: Path) -> list[JsonValue]:
    """Keep complete ordinary sample closures."""
    paths = sorted(path for path in directory.rglob("*") if path.is_file())
    return [file_record(root, path) for path in paths]


def verify_utilization(root: Path, sample: JsonObject) -> str:
    """Current samples require an authenticated diagnostic, never a historical default."""
    identity = require_string(sample.get("sample_id"), "sample id")
    if re.fullmatch(r"sample-[0-9a-f]{64}", identity) is None:
        raise BenchmarkError("BENCH_SAMPLE_IDENTITY", "sample id is not a derived identity")
    reference = require_object(sample.get("utilization"), "utilization reference")
    relative = f"samples/{identity}/utilization.json"
    if reference.get("path") != relative:
        raise BenchmarkError("BENCH_UTILIZATION_IDENTITY", "utilization path differs")
    serialized = read_regular_file(root / relative)
    if reference != {
        "path": relative,
        "byte_count": len(serialized),
        "sha256": sha256_bytes(serialized),
    }:
        raise BenchmarkError("BENCH_UTILIZATION_IDENTITY", "utilization sidecar identity differs")
    document = parse_json_bytes(serialized, "utilization")
    if canonical_json_bytes(document) != serialized:
        raise BenchmarkError("BENCH_JSON_CANONICAL", "utilization sidecar is not canonical JSON")
    validate_public_document(
        Path(__file__).resolve().parents[5], "cell-artifact-manifest.schema.json", document
    )
    _verify_cpu_utilization(document)
    _verify_gpu_utilization(document)
    return relative


def _verify_cpu_utilization(document: JsonObject) -> None:
    capacity = document["effective_cpu_ratio"]
    cpu, wall = document["process_tree_cpu_ns"], document["wall_ns"]
    observed = document["cpu_status"] == "observed"
    if observed:
        if not isinstance(cpu, int) or not isinstance(wall, int) or not isinstance(capacity, str):
            raise BenchmarkError("BENCH_UTILIZATION_RATIO", "observed CPU counters are absent")
        try:
            ratio = Fraction(capacity)
        except ValueError, ZeroDivisionError:
            raise BenchmarkError(
                "BENCH_UTILIZATION_RATIO", "effective CPU ratio is invalid"
            ) from None
        affinity = require_array(document["affinity"], "sampler affinity")
        if (
            wall < require_integer(document["sampler_interval_ns"], 1, 1 << 63, "sampler interval")
            or document["owned_root_reaped"] is not True
            or document["observer_mode"] != "enabled"
            or ratio <= 0
            or ratio > len(affinity)
            or len(affinity) != len(set(affinity))
        ):
            raise BenchmarkError("BENCH_UTILIZATION_RATIO", "effective CPU denominator differs")
        if document["cpu_basis_points"] != int(Fraction(cpu * 10_000, wall) / ratio):
            raise BenchmarkError("BENCH_UTILIZATION_RATIO", "CPU ratio cannot be replayed")
    elif document["cpu_basis_points"] is not None:
        raise BenchmarkError("BENCH_UTILIZATION_RATIO", "unassessable CPU fabricated a ratio")


def _verify_gpu_utilization(document: JsonObject) -> None:
    names: set[str] = set()
    counters = require_array(document["gpu_counters"], "GPU counters")
    for value in counters:
        counter = require_object(value, "GPU counter")
        name = require_string(counter["counter"], "GPU counter name")
        if name in names:
            raise BenchmarkError("BENCH_UTILIZATION_COUNTER", "GPU counter is duplicated")
        names.add(name)
        total, count = counter["percent_sum"], counter["sample_count"]
        if counter["status"] == "observed":
            if (
                not isinstance(total, int)
                or not isinstance(count, int)
                or not 0 <= total <= 100 * count
                or count < _MINIMUM_INTERVAL_SAMPLES
                or not isinstance(counter["device_driver_identity"], str)
                or document["observer_mode"] != "enabled"
            ):
                raise BenchmarkError("BENCH_UTILIZATION_COUNTER", "GPU counter totals differ")
        elif total is not None or count != 0:
            raise BenchmarkError("BENCH_UTILIZATION_COUNTER", "unassessable GPU fabricated data")
    if document["gpu_status"] == "observed" and (
        not counters
        or document["gpu_window_status"] != "interval_samples"
        or any(require_object(value, "GPU counter")["status"] != "observed" for value in counters)
    ):
        raise BenchmarkError("BENCH_UTILIZATION_COUNTER", "device counters are unassessable")


def verify_utilization_role(records: list[JsonValue], reference: JsonObject) -> None:
    """The one referenced diagnostic must also be the one retained sample-file role."""
    diagnostics = [
        require_object(value, "sample file")
        for value in records
        if str(require_object(value, "sample file").get("path")).endswith("/utilization.json")
    ]
    if diagnostics != [reference]:
        raise BenchmarkError("BENCH_SAMPLE_FILES", "sample diagnostic file role differs")


def verify_consumed_outputs(
    response: JsonObject,
    records: list[JsonValue],
    relative_root: Path,
    *,
    expected_file_count: int = _TRAIN_COMPLETION_FILE_COUNT,
) -> None:
    """Bind retained raw files to exactly the bytes consumed before clock stop."""
    inventory = {
        require_string(
            require_object(value, "artifact record")["path"], "artifact path"
        ): require_object(value, "artifact record")
        for value in records
    }
    consumed = require_array(response.get("completion_files"), "consumed completion files")
    if len(consumed) != expected_file_count:
        raise BenchmarkError("BENCH_TRAIN_ARTIFACT", "train completion closure differs")
    for value in consumed:
        record = require_object(value, "consumed completion file")
        path = require_string(record["path"], "consumed path")
        retained_path = (relative_root / path).as_posix()
        if inventory.get(retained_path) != {**record, "path": retained_path}:
            raise BenchmarkError(
                "BENCH_TRAIN_ARTIFACT", "consumed final bytes changed before retention"
            )


def create_manifest(
    root: Path,
    plan: BenchmarkPlan,
    cell: BenchmarkCell,
    expected: JsonObject,
    correctness_bundles: list[JsonValue] | None = None,
) -> JsonObject:
    files: list[JsonValue] = [
        file_record(root, path)
        for path in sorted(
            (path for path in root.rglob("*") if path.is_file()),
            key=lambda path: path.relative_to(root).as_posix(),
        )
    ]
    manifest: JsonObject = {
        "artifact_kind": "cell_result",
        "campaign_id": expected["campaign_id"],
        "cell_id": cell.cell_id,
        "decision_digests": plan.decision_digests,
        "declared_cell_ids": [candidate.cell_id for candidate in plan.cells],
        "file_count": len(files),
        "files": files,
        "immutable": True,
        "job_id": expected["job_id"],
        "measurement_claim": "none",
        "orchestration_only": True,
        "plan_id": plan.plan_id,
        "plan_sha256": plan.source_sha256,
        "publication_eligible": False,
        "result_identity": expected["result_identity"],
        "schema": MANIFEST_SCHEMA,
        "state_directory_id": expected["state_directory_id"],
    }
    if correctness_bundles is not None:
        manifest["correctness_bundles"] = correctness_bundles
    return manifest


def sync_tree(root: Path) -> None:
    directories = [path for path in root.rglob("*") if path.is_dir()]
    for path in sorted(path for path in root.rglob("*") if path.is_file()):
        descriptor = os.open(path, os.O_RDONLY | os.O_CLOEXEC | os.O_NOFOLLOW)
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)
    for directory in sorted(directories, key=lambda path: len(path.parts), reverse=True):
        _sync_directory(directory)
    _sync_directory(root)


def verify_environment_sidecar(root: Path, sample: JsonObject) -> None:
    utilization = load_json(
        root / str(require_object(sample["utilization"], "utilization")["path"]),
        "utilization",
        canonical=True,
    )
    if sample.get("environment_diagnostics") != utilization.get("environment_diagnostics"):
        raise BenchmarkError(
            "BENCH_UTILIZATION_IDENTITY", "in-window environment differs from retained sidecar"
        )


def _sync_directory(path: Path) -> None:
    descriptor = os.open(path, os.O_RDONLY | os.O_CLOEXEC | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)
