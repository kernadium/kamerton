"""The retained reference-check record and sealed correctness bundles, read without the reference.

Post-publication checks write a sidecar beside the published bundle binding its report bytes.
Pre-manifest sealed correctness bundles record compact difference/tolerance verdicts before the
timing bundle seals, with strictly one-way bindings (no cycle against timing report or manifest).
"""

from __future__ import annotations

import errno
import importlib
import os
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from ..jsonio import (
    BenchmarkError,
    JsonObject,
    JsonValue,
    canonical_json_bytes,
    load_json,
    open_parent_at,
    read_regular_file,
    require_array,
    require_integer,
    require_object,
    require_string,
    sha256_bytes,
    validate_public_document,
)
from ..measurement.measurement_inference_inputs import loss_count
from ..runtime.route_inputs import route_report_identity
from ..storage.store_io import open_stored_directory
from .parameters import timed_forward_observations
from .reference_weights import file_digest

if TYPE_CHECKING:
    from ..storage.store import FileStore

CHECK_SCHEMA = "kamerton.reference-check/v1"
CORRECTNESS_MANIFEST_SCHEMA = "kamerton.correctness-bundle-manifest/v1"
CORRECTNESS_RECORD_SCHEMA = "kamerton.correctness-bundle-record/v1"
CORRECTNESS_DIRECTORY = Path("correctness-bundles")
CORRECTNESS_KIND = "forward_reference_check"
EFFECT = "observation_only_changes_no_timing_qualification_or_report"
OUTCOMES = frozenset({"within_tolerance", "outside_tolerance", "not_assessed"})
_MANIFEST_SCHEMA_FILE = "cell-artifact-manifest.schema.json"
_REPOSITORY_ROOT = Path(__file__).resolve().parents[5]
_MAXIMUM_COUNT = (1 << 63) - 1
_WORK_PARENT_DEPTH = 2
_RESULT_PARENT_DEPTH = 4
_RESULT_DIR_ANCESTOR_INDEX = 2
_OUTCOME_TO_STATUS = {
    "within_tolerance": "verified",
    "outside_tolerance": "failed",
    "not_assessed": "not_verified",
}


@dataclass(frozen=True, slots=True)
class SessionOutput:
    """One timed session's final output, its input and the weights its requests named."""

    parameters: JsonObject
    data: JsonObject
    output: bytes


def correctness_bundle_status(outcome: str) -> str:
    status = _OUTCOME_TO_STATUS.get(outcome)
    if status is None:
        raise BenchmarkError(
            "BENCH_CORRECTNESS_BUNDLE", f"unsupported correctness outcome {outcome!r}"
        )
    return status


def summarize_correctness_bundles(entries: list[JsonValue]) -> JsonObject:
    """Summarize correctness bundle entries without inventing verification for absent records."""
    if not entries:
        return {
            "status": "not_verified",
            "reason": "no_correctness_bundle_recorded",
            "bundle_count": 0,
        }
    statuses = [str(require_object(item, "correctness reference")["status"]) for item in entries]
    if "failed" in statuses:
        return {"status": "failed", "reason": "outside_tolerance", "bundle_count": len(entries)}
    if any(status != "verified" for status in statuses):
        return {
            "status": "not_verified",
            "reason": "correctness_not_verified",
            "bundle_count": len(entries),
        }
    return {"status": "verified", "reason": None, "bundle_count": len(entries)}


def read_session_outputs(bundle: Path, observations: list[JsonValue]) -> list[SessionOutput]:
    """Read each timed session's retained final output, input and parameter digests."""
    sessions: list[SessionOutput] = []
    for value in observations:
        sample = require_object(require_object(value, "interval")["sample"], "interval sample")
        loss = sample.get("sample_output_loss")
        if loss is not None:
            sessions.append(_read_one_session(bundle, sample, require_object(loss, "output loss")))
    return sessions


def _read_one_session(bundle: Path, sample: JsonObject, loss: JsonObject) -> SessionOutput:
    directory = bundle / "samples" / require_string(sample["sample_id"], "sample id")
    declared = require_object(loss["output"], "final output")
    retained = require_string(loss["retained_output_path"], "retained output")
    if "/" in retained:
        raise BenchmarkError("BENCH_REFERENCE_CHECK", "retained output path is not a file name")
    payload = read_regular_file(directory / retained)
    if (len(payload), sha256_bytes(payload)) != (
        int(str(declared["byte_count"])),
        declared["sha256"],
    ):
        raise BenchmarkError("BENCH_REFERENCE_CHECK", "retained final output bytes differ")
    request = load_json(directory / "request.json", "final forward request")
    inputs = {
        require_string(row["name"], "input name"): row
        for row in (require_object(item, "input") for item in require_array(request["inputs"], ""))
    }
    cycle = sorted(name for name in inputs if name.startswith("step_"))
    response = load_json(directory / "worker-response.json", "worker response")
    declared_count = require_integer(sample["step_count"], 1, _MAXIMUM_COUNT, "declared count")
    final = (loss_count(response, declared_count) - 1) % len(cycle)
    return SessionOutput(
        parameters=file_digest(inputs["parameters"]),
        data=file_digest(inputs[f"step_{final:08d}_input"]),
        output=payload,
    )


def non_cyclic_correctness_binding(
    bundle: Path, raw: JsonObject, sessions: list[SessionOutput]
) -> JsonObject:
    """One-way binding over workload, route, build and outputs (never timing report/manifest)."""
    execution = require_object(raw["requested_execution"], "requested execution")
    binding = require_object(raw["binding"], "route binding")
    unique: dict[tuple[str, str, str, int], JsonValue] = {
        (
            str(item.parameters["sha256"]),
            str(item.data["sha256"]),
            sha256_bytes(item.output),
            len(item.output),
        ): {
            "input": item.data,
            "output": {"byte_count": len(item.output), "sha256": sha256_bytes(item.output)},
            "parameters": item.parameters,
        }
        for item in sessions
    }
    return {
        "workload_sha256": sha256_bytes(read_regular_file(bundle / "profile.json")),
        "route_sha256": sha256_bytes(canonical_json_bytes(route_report_identity(binding))),
        "requested_execution_sha256": raw["requested_execution_sha256"],
        "binding_sha256": raw["binding_sha256"],
        "result_identity": raw["result_identity"],
        "engine_id": execution["engine_id"],
        "backend_id": execution["backend_id"],
        "output_digests": [unique[key] for key in sorted(unique)],
    }


def _is_timed_forward_session(raw: JsonObject) -> bool:
    return (
        raw.get("report_kind") == "benchmark"
        and "forward_session" in raw
        and raw.get("timing_scope") != "not_measured"
    )


def seal_forward_correctness_bundles(
    root: Path, store: FileStore, bundle: Path, raw: JsonObject
) -> list[JsonValue] | None:
    """Seal the forward correctness bundle before timing manifest sealing; None for other runs."""
    if not _is_timed_forward_session(raw):
        return None
    if (
        not (root / "benchmarks/reference-answers").is_dir()
        and not (root / "build/benchmark/reference-answers").is_dir()
    ):
        return []
    check_module = importlib.import_module(__package__ + ".reference_check")
    record = check_module.pre_publication_check_record(root, bundle, raw)
    if record is None:
        return []
    return [_seal_correctness_bundle(store, record)]


def _seal_correctness_bundle(store: FileStore, record: JsonObject) -> JsonObject:
    validate_public_document(_REPOSITORY_ROOT, _MANIFEST_SCHEMA_FILE, record)
    record_bytes = canonical_json_bytes(record)
    bundle_id = "correctness-" + sha256_bytes(record_bytes)[:32]
    manifest: JsonObject = {
        "schema": CORRECTNESS_MANIFEST_SCHEMA,
        "bundle_id": bundle_id,
        "kind": CORRECTNESS_KIND,
        "immutable": True,
        "binding": record["binding"],
        "record_sha256": sha256_bytes(record_bytes),
        "file_count": 1,
        "files": [
            {
                "path": "record.json",
                "byte_count": len(record_bytes),
                "sha256": sha256_bytes(record_bytes),
            }
        ],
    }
    validate_public_document(_REPOSITORY_ROOT, _MANIFEST_SCHEMA_FILE, manifest)
    manifest_bytes = canonical_json_bytes(manifest)
    _publish_correctness_directory(store, bundle_id, record_bytes, manifest_bytes)
    return {
        "bundle_id": bundle_id,
        "kind": CORRECTNESS_KIND,
        "path": f"{CORRECTNESS_DIRECTORY.as_posix()}/{bundle_id}",
        "manifest_sha256": sha256_bytes(manifest_bytes),
        "record_sha256": sha256_bytes(record_bytes),
        "status": record["status"],
        "outcome": record["outcome"],
        "compared_value_count": record["compared_value_count"],
    }


def _publish_correctness_directory(
    store: FileStore, bundle_id: str, record_bytes: bytes, manifest_bytes: bytes
) -> None:
    artifacts = importlib.import_module("..storage.artifacts", __package__)
    staging = store.create_work_directory("correctness", bundle_id)
    store.create_once_bytes(staging / "record.json", record_bytes)
    store.create_once_bytes(staging / "manifest.json", manifest_bytes)
    artifacts.sync_tree(staging)
    destination = store.root / CORRECTNESS_DIRECTORY / bundle_id
    source_parts = staging.relative_to(store.root).parts
    target_parts = (CORRECTNESS_DIRECTORY.as_posix(), bundle_id)
    root_fd = open_stored_directory(store.root, create=False)
    try:
        src_parent, src_leaf = open_parent_at(root_fd, source_parts, create=False)
        dst_parent, dst_leaf = open_parent_at(root_fd, target_parts, create=True)
        try:
            os.rename(src_leaf, dst_leaf, src_dir_fd=src_parent, dst_dir_fd=dst_parent)
            os.fsync(dst_parent)
        except OSError as error:
            shutil.rmtree(staging, ignore_errors=True)
            if error.errno in {errno.EEXIST, errno.ENOTEMPTY}:
                _verify_existing_sealed(destination, record_bytes, manifest_bytes)
                return
            raise BenchmarkError(
                "BENCH_CORRECTNESS_BUNDLE", "cannot seal correctness bundle"
            ) from error
        finally:
            os.close(src_parent)
            os.close(dst_parent)
    finally:
        os.close(root_fd)


def _verify_existing_sealed(
    destination: Path, expected_record: bytes, expected_manifest: bytes
) -> None:
    if (
        destination.is_symlink()
        or not destination.is_dir()
        or read_regular_file(destination / "record.json") != expected_record
        or read_regular_file(destination / "manifest.json") != expected_manifest
    ):
        raise BenchmarkError(
            "BENCH_CORRECTNESS_BUNDLE",
            f"existing correctness bundle {destination.name} differs from canonical bytes",
        )


def infer_state_root(bundle: Path) -> Path | None:
    resolved = bundle.resolve(strict=True)
    if resolved.parent.name == "work" and len(resolved.parents) >= _WORK_PARENT_DEPTH:
        return resolved.parents[1]
    if (
        len(resolved.parents) >= _RESULT_PARENT_DEPTH
        and resolved.parents[_RESULT_DIR_ANCESTOR_INDEX].name == "results"
    ):
        return resolved.parents[_RESULT_PARENT_DEPTH - 1]
    return None


def verify_manifest_correctness(
    bundle: Path,
    manifest: JsonObject,
    identity: JsonObject,
    raw: JsonObject,
    *,
    state_root: Path | None = None,
) -> list[JsonObject]:
    """Fail-closed verification of sealed correctness bundles named by timing manifest.json."""
    if "correctness_bundles" not in manifest:
        return []
    if not _is_timed_forward_session(raw):
        raise BenchmarkError(
            "BENCH_CORRECTNESS_BUNDLE", "correctness bundles require a timed forward session"
        )
    entries = require_array(manifest["correctness_bundles"], "correctness bundles")
    if not entries:
        return []
    owner_root = state_root or infer_state_root(bundle)
    if owner_root is None:
        raise BenchmarkError(
            "BENCH_CORRECTNESS_BUNDLE", "cannot locate correctness bundles without a state root"
        )
    observations = timed_forward_observations(
        require_object(raw["forward_session"], "forward session")
    )
    sessions = read_session_outputs(bundle, observations)
    expected_binding = non_cyclic_correctness_binding(bundle, raw, sessions)
    if expected_binding["result_identity"] != identity["result_identity"]:
        raise BenchmarkError(
            "BENCH_CORRECTNESS_BUNDLE", "timing raw and manifest identities differ"
        )
    seen_ids: set[str] = set()
    verified: list[JsonObject] = []
    for item in entries:
        entry = require_object(item, "correctness reference")
        bundle_id = require_string(entry["bundle_id"], "correctness bundle id")
        if bundle_id in seen_ids:
            raise BenchmarkError("BENCH_CORRECTNESS_BUNDLE", "duplicate correctness bundle entry")
        seen_ids.add(bundle_id)
        verified.append(_verify_one_sealed(owner_root, entry, expected_binding))
    return verified


def _verify_one_sealed(
    owner_root: Path, entry: JsonObject, expected_binding: JsonObject
) -> JsonObject:
    bundle_id = require_string(entry["bundle_id"], "correctness bundle id")
    relative = require_string(entry["path"], "correctness bundle path")
    if relative != f"{CORRECTNESS_DIRECTORY.as_posix()}/{bundle_id}":
        raise BenchmarkError("BENCH_CORRECTNESS_BUNDLE", "correctness bundle path differs")
    container = owner_root / CORRECTNESS_DIRECTORY
    target = owner_root / relative
    if container.is_symlink() or target.is_symlink() or not target.is_dir():
        raise BenchmarkError("BENCH_CORRECTNESS_BUNDLE", f"missing correctness bundle {bundle_id}")
    actual_names = {child.name for child in target.iterdir()}
    if actual_names != {"manifest.json", "record.json"} or any(
        (target / name).is_symlink() or not (target / name).is_file() for name in actual_names
    ):
        raise BenchmarkError("BENCH_CORRECTNESS_BUNDLE", "correctness bundle closure differs")
    manifest_bytes = read_regular_file(target / "manifest.json")
    record_bytes = read_regular_file(target / "record.json")
    manifest = load_json(target / "manifest.json", "correctness manifest", canonical=True)
    record = load_json(target / "record.json", "correctness record", canonical=True)
    validate_public_document(_REPOSITORY_ROOT, _MANIFEST_SCHEMA_FILE, manifest)
    validate_public_document(_REPOSITORY_ROOT, _MANIFEST_SCHEMA_FILE, record)
    _check_sealed_bindings(
        (entry, expected_binding), (manifest, manifest_bytes), (record, record_bytes)
    )
    return {"entry": entry, "manifest": manifest, "record": record}


def _check_sealed_bindings(
    reference: tuple[JsonObject, JsonObject],
    sealed_manifest: tuple[JsonObject, bytes],
    sealed_record: tuple[JsonObject, bytes],
) -> None:
    entry, expected_binding = reference
    manifest, manifest_bytes = sealed_manifest
    record, record_bytes = sealed_record
    record_digest = sha256_bytes(record_bytes)
    if (
        sha256_bytes(manifest_bytes) != entry["manifest_sha256"]
        or record_digest != entry["record_sha256"]
        or manifest["record_sha256"] != record_digest
        or manifest["bundle_id"] != entry["bundle_id"]
        or entry["bundle_id"] != "correctness-" + record_digest[:32]
    ):
        raise BenchmarkError("BENCH_CORRECTNESS_BUNDLE", "correctness bundle digests differ")
    expected_file = [
        {"path": "record.json", "byte_count": len(record_bytes), "sha256": record_digest}
    ]
    if manifest["files"] != expected_file or manifest["binding"] != record["binding"]:
        raise BenchmarkError("BENCH_CORRECTNESS_BUNDLE", "correctness manifest closure differs")
    if record["binding"] != expected_binding:
        raise BenchmarkError("BENCH_CORRECTNESS_BUNDLE", "correctness bundle binding differs")
    if (
        record["status"] != entry["status"]
        or record["status"] != correctness_bundle_status(str(record["outcome"]))
        or record["outcome"] != entry["outcome"]
        or record["compared_value_count"] != entry["compared_value_count"]
    ):
        raise BenchmarkError("BENCH_CORRECTNESS_BUNDLE", "correctness summary metadata differs")


def check_path(bundle: Path) -> Path:
    return bundle.with_name(bundle.name + ".reference-check.json")


def result_binding(bundle: Path) -> JsonObject:
    report = load_json(
        bundle / "report.json", "result report", canonical=True, document_kind="report"
    )
    return {
        "result_identity": report["result_identity"],
        "report_sha256": sha256_bytes(read_regular_file(bundle / "report.json")),
    }


def load_reference_check(bundle: Path) -> JsonObject | None:
    """The result's check: its verified sealed correctness record, else a post-publication sidecar
    bound to its report; None when neither was recorded."""
    manifest_path = bundle / "manifest.json"
    manifest = (
        load_json(manifest_path, "cell manifest", canonical=True) if manifest_path.exists() else {}
    )
    if manifest.get("correctness_bundles"):
        raw = load_json(bundle / "raw.json", "raw", canonical=True, document_kind="raw")
        identity: JsonObject = {"result_identity": manifest["result_identity"]}
        verified = verify_manifest_correctness(bundle, manifest, identity, raw)
        return require_object(verified[0]["record"], "correctness record")
    path = check_path(bundle)
    if not path.exists():
        return None
    record = load_json(path, "reference check", canonical=True)
    if (
        record.get("schema") != CHECK_SCHEMA
        or record.get("outcome") not in OUTCOMES
        or record.get("binding") != result_binding(bundle)
    ):
        raise BenchmarkError("BENCH_REFERENCE_CHECK", f"{path.name} is not bound to its result")
    return record
