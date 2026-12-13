"""Verify the actual original build evidence for a same-campaign native reuse."""

from __future__ import annotations

from importlib import import_module
from pathlib import Path

from ..jsonio import (
    BenchmarkError,
    JsonObject,
    JsonValue,
    canonical_json_bytes,
    load_json,
    require_array,
    require_exact_fields,
    require_object,
    require_string,
    sha256_bytes,
    validate_relative_path,
)
from ..measurement.measurement_build import native_builds_match, verify_build_responses

_RESULT_BUNDLE_PART_COUNT = 4


def verify_build_receipt(
    bundle: Path,
    binding: JsonObject,
    timeout_seconds: int,
    result_identity: JsonObject | None,
) -> None:
    if "build_origin" not in binding:
        verify_build_responses(bundle, binding, timeout_seconds)
        return
    _verify_native_build_origin(bundle, binding, result_identity)
    for ordinal in range(len(require_array(binding["build_commands"], "build commands"))):
        command = bundle / "build-logs" / f"{ordinal:04d}" / "command.json"
        if command.exists():
            raise BenchmarkError(
                "BENCH_ENGINE_BUILD", "reused point retained a synthetic build command"
            )


def _verify_native_build_origin(
    bundle: Path, binding: JsonObject, result_identity: JsonObject | None
) -> None:
    """Join a HIP reuse to one fresh, complete same-campaign result and its actual build logs."""
    if binding.get("engine_id") != "cpp_hip":
        raise BenchmarkError("BENCH_ENGINE_BUILD", "build reuse is unavailable for this route")
    origin = require_object(binding["build_origin"], "native build origin")
    require_exact_fields(
        origin,
        frozenset(
            {"bundle_path", "binding_sha256", "campaign_id", "cell_id", "job_id", "result_identity"}
        ),
        "native build origin",
    )
    relative = validate_relative_path(
        require_string(origin["bundle_path"], "origin bundle path"), "origin bundle"
    )
    parts = Path(relative).parts
    if (
        len(parts) != _RESULT_BUNDLE_PART_COUNT
        or parts[0] != "results"
        or parts[1] != origin["job_id"]
        or (parts[2] != origin["cell_id"] or parts[3] != f"result-{origin['result_identity']}")
    ):
        raise BenchmarkError("BENCH_ENGINE_BUILD", "origin path does not name its result")
    store_root = _file_store_root(bundle)
    source_bundle = store_root / relative
    if not source_bundle.resolve(strict=True).is_relative_to(store_root.resolve(strict=True)):
        raise BenchmarkError("BENCH_ENGINE_BUILD", "origin bundle escapes the state store")
    verifier = import_module("kamerton_benchmark.results.verify")
    source_identity = verifier.verify_result_bundle(source_bundle)
    campaign = (
        result_identity.get("campaign_id")
        if result_identity is not None
        else binding.get("build_campaign_id")
    )
    job = result_identity.get("job_id") if result_identity is not None else origin["job_id"]
    current_cell = result_identity.get("cell_id") if result_identity is not None else None
    if (
        source_identity.get("campaign_id") != campaign
        or source_identity.get("job_id") != job
        or source_identity.get("cell_id") != origin["cell_id"]
        or source_identity.get("result_identity") != origin["result_identity"]
        or origin["campaign_id"] != campaign
        or binding.get("build_campaign_id") != campaign
        or origin["job_id"] != job
        or source_identity.get("cell_id") == current_cell
    ):
        raise BenchmarkError("BENCH_ENGINE_BUILD", "origin is not a distinct same-campaign result")
    source_binding = load_json(source_bundle / "binding.json", "origin binding", canonical=True)
    if (
        "build_origin" in source_binding
        or sha256_bytes(canonical_json_bytes(source_binding)) != origin["binding_sha256"]
        or not native_builds_match(source_binding, binding)
    ):
        raise BenchmarkError("BENCH_ENGINE_BUILD", "origin build identity differs")
    verify_build_responses(
        source_bundle,
        source_binding,
        _require_origin_timeout(source_binding.get("build_timeout_seconds")),
    )


def _require_origin_timeout(value: JsonValue) -> int:
    if type(value) is not int or value < 1:
        raise BenchmarkError("BENCH_ENGINE_BUILD", "origin build timeout is absent")
    return value


def _file_store_root(bundle: Path) -> Path:
    """Find the authenticated store parent from its work/results directory placement."""
    resolved = bundle.resolve(strict=True)
    for parent in (resolved, *resolved.parents):
        if parent.name in {"work", "results"}:
            return parent.parent
    raise BenchmarkError("BENCH_ENGINE_BUILD", "reuse bundle is outside a file store")
