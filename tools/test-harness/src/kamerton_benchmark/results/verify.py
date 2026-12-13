"""Hardware-free replay and digest verification of immutable development result bundles."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

from ..adaptive.adaptive_parameters import MAXIMUM_EVIDENCE_BYTES, MAXIMUM_EVIDENCE_FILES
from ..forward_session.reference_record import verify_manifest_correctness
from ..jsonio import (
    BenchmarkError,
    JsonObject,
    canonical_json_bytes,
    load_json,
    require_array,
    require_integer,
    require_object,
    require_string,
    sha256_bytes,
    validate_artifact_path,
    validate_public_document,
)
from ..measurement.measurement_replay import verify_measurement_bundle
from ..measurement.measurement_report import RAW_SCHEMA
from ..runtime.route_inputs import build_runtime_input_verification
from ..runtime.source_binding import source_projection
from ..storage.artifacts import MANIFEST_SCHEMA, file_record
from .report import IDENTITY_FIELDS, derived_sample_id

VERIFY_RECEIPT_SCHEMA = "kamerton.benchmark-verify-receipt/v1"

_MAXIMUM_PATH_PARTS = 9
_MAXIMUM_PATH_CHARACTERS = 512
_SCHEMA_FILE = "cell-artifact-manifest.schema.json"
_REPOSITORY_ROOT = Path(__file__).resolve().parents[5]
_IDENTITY_FIELDS = IDENTITY_FIELDS


def find_complete_result(cell_bank: Path, *, expected: JsonObject | None = None) -> Path | None:
    for candidate, failure in result_verifications(cell_bank, expected=expected):
        if failure is None:
            return candidate
    return None


def result_verifications(
    cell_bank: Path, *, expected: JsonObject | None = None
) -> Iterator[tuple[Path, BenchmarkError | None]]:
    """Verify each result directory of one cell bank lazily; None marks a complete result."""
    if cell_bank.is_symlink():
        return
    try:
        candidates = sorted(cell_bank.iterdir())
    except OSError:
        return
    for candidate in candidates:
        if candidate.is_symlink() or not candidate.is_dir():
            continue
        failure: BenchmarkError | None = None
        try:
            verify_result_bundle(candidate, expected=expected)
        except BenchmarkError as error:
            failure = error
        yield candidate, failure


def verify_result_bundle(
    bundle: Path,
    *,
    expected: JsonObject | None = None,
    require_result_directory: bool = True,
) -> JsonObject:
    root = bundle.resolve(strict=True)
    if bundle.is_symlink() or not root.is_dir():
        raise BenchmarkError("BENCH_BUNDLE_DIRECTORY", "result bundle must be a directory")
    manifest = load_json(root / "manifest.json", "cell manifest", canonical=True)
    validate_public_document(_REPOSITORY_ROOT, _SCHEMA_FILE, manifest)
    identity = _manifest_identity(manifest, root)
    if expected is not None and identity != expected:
        raise BenchmarkError("BENCH_MANIFEST_IDENTITY", "manifest identity closure differs")
    result_identity = require_string(identity["result_identity"], "result identity")
    if require_result_directory and root.name != f"result-{result_identity}":
        raise BenchmarkError("BENCH_RESULT_DIRECTORY", "result directory identity differs")
    inventory = _verify_inventory(root, manifest)
    sample_count = _verify_documents(root, identity, inventory)
    raw = load_json(root / "raw.json", "replayed raw", canonical=True, document_kind="raw")
    verify_manifest_correctness(root, manifest, identity, raw)
    receipt: JsonObject = {
        "benchmark_fitness_claim": "none",
        "campaign_id": identity["campaign_id"],
        "cell_id": identity["cell_id"],
        "engine_executed": False,
        "file_count": len(inventory) + 1,
        "hardware_probed": False,
        "job_id": identity["job_id"],
        "measurement_claim": "none",
        "orchestration_only": True,
        "publication_eligible": False,
        "real_phase_cell_status": "awaiting_admitted_engine_benchmark_verb",
        "replay_status": "verified_byte_exact",
        "resource_expectation_status": "not_authenticated_development_plan_hint_diagnostic_only",
        "sample_count": sample_count,
        "result_identity": result_identity,
        "schema": VERIFY_RECEIPT_SCHEMA,
    }
    if raw["schema"] == RAW_SCHEMA:
        receipt["real_phase_cell_status"] = "generic_registered_work_completed_unqualified"
        binding = require_object(raw["binding"], "replayed binding")
        if "binary_input_replay_scope" in binding:
            receipt["binary_input_replay_scope"] = binding["binary_input_replay_scope"]
            receipt["build_runtime_input_verification"] = build_runtime_input_verification(binding)
    validate_public_document(_REPOSITORY_ROOT, _SCHEMA_FILE, receipt)
    return receipt


def _verify_documents(
    root: Path,
    identity: JsonObject,
    inventory: dict[str, JsonObject],
) -> int:
    required = {"binding.json", "raw.json", "readiness.json", "report.json"}
    if not required.issubset(inventory):
        raise BenchmarkError("BENCH_MANIFEST_REQUIRED", "bundle lacks a required artifact")
    raw = load_json(root / "raw.json", "cell raw artifact", canonical=True, document_kind="raw")
    if raw.get("schema") != RAW_SCHEMA:
        raise BenchmarkError(
            "BENCH_RAW_SCHEMA",
            "bundle replay admits only measurement observations",
        )
    return verify_measurement_bundle(root, raw, identity, inventory)


def _manifest_identity(manifest: JsonObject, root: Path) -> JsonObject:
    identity = {name: manifest[name] for name in _IDENTITY_FIELDS}
    if identity["cell_id"] not in require_array(identity["declared_cell_ids"], "declared cells"):
        raise BenchmarkError("BENCH_MANIFEST_IDENTITY", "manifest cell closure differs")
    excluded = {"declared_cell_ids", "result_identity"}
    projection = {name: identity[name] for name in _IDENTITY_FIELDS if name not in excluded}
    raw = load_json(root / "raw.json", "raw identity", document_kind="raw")
    if raw.get("schema") != RAW_SCHEMA:
        raise BenchmarkError(
            "BENCH_RAW_SCHEMA",
            "bundle replay admits only measurement observations",
        )
    binding = require_object(raw["binding"], "source binding")
    projection["source_identity"] = source_projection(binding)
    if identity["result_identity"] != sha256_bytes(canonical_json_bytes(projection)):
        raise BenchmarkError("BENCH_MANIFEST_IDENTITY", "result identity derivation differs")
    return identity


def _verify_inventory(root: Path, manifest: JsonObject) -> dict[str, JsonObject]:
    values = require_array(manifest["files"], "manifest files")
    declared_count = require_integer(
        manifest["file_count"], 1, MAXIMUM_EVIDENCE_FILES, "manifest file count"
    )
    if len(values) != declared_count:
        raise BenchmarkError("BENCH_MANIFEST_COUNT", "manifest file count differs")
    records: dict[str, JsonObject] = {}
    previous = ""
    total_bytes = 0
    for index, value in enumerate(values):
        record = require_object(value, f"manifest file {index}")
        relative = validate_artifact_path(
            record["path"], "artifact path", _MAXIMUM_PATH_PARTS, _MAXIMUM_PATH_CHARACTERS
        )
        if relative <= previous or relative == "manifest.json":
            raise BenchmarkError("BENCH_MANIFEST_ORDER", "manifest paths are not strictly sorted")
        previous = relative
        expected_bytes = require_integer(
            record["byte_count"], 0, MAXIMUM_EVIDENCE_BYTES, "artifact byte count"
        )
        expected_sha = require_string(record["sha256"], "artifact sha256")
        path = root / relative
        identity = file_record(root, path)
        if identity["byte_count"] != expected_bytes or identity["sha256"] != expected_sha:
            raise BenchmarkError("BENCH_MANIFEST_DIGEST", f"artifact identity differs: {relative}")
        total_bytes += expected_bytes
        if total_bytes > MAXIMUM_EVIDENCE_BYTES:
            raise BenchmarkError("BENCH_MANIFEST_SIZE", "bundle exceeds its byte budget")
        records[relative] = record
    actual = _actual_files(root)
    if actual != set(records) | {"manifest.json"}:
        raise BenchmarkError("BENCH_MANIFEST_SET", "manifest and bundle file sets differ")
    return records


def _actual_files(root: Path) -> set[str]:
    files: set[str] = set()
    for path in root.rglob("*"):
        if path.is_symlink():
            raise BenchmarkError("BENCH_BUNDLE_SYMLINK", "bundle contains a symlink")
        if path.is_file():
            files.add(path.relative_to(root).as_posix())
        elif not path.is_dir():
            raise BenchmarkError("BENCH_BUNDLE_TYPE", "bundle contains an unsupported node")
        if len(files) > MAXIMUM_EVIDENCE_FILES + 1:
            raise BenchmarkError("BENCH_MANIFEST_COUNT", "bundle file count exceeds bound")
    return files


__all__ = [
    "MANIFEST_SCHEMA",
    "VERIFY_RECEIPT_SCHEMA",
    "derived_sample_id",
    "find_complete_result",
    "result_verifications",
    "verify_result_bundle",
]
