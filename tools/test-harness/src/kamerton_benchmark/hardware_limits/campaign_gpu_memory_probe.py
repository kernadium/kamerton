"""Pre-campaign GPU DRM fdinfo memory probe with bounded cleanup and schema checks."""

from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Literal, cast

from ..jsonio import (
    BenchmarkError,
    JsonObject,
    load_json,
    require_object,
    validate_public_document,
)
from .campaign_probe_build import CommandRunner, DeviceTarget, run_bounded_command
from .campaign_probe_state import (
    GPU_MEMORY_PROBE_FILENAME,
    GPU_MEMORY_PROBE_STATE_SCHEMA,
    atomic_write_canonical_json,
    require_git_head_commit,
    resolve_probe_workspace,
)

GPU_MEMORY_PROBE_TIMEOUT_SECONDS = 1800.0
_MAX_STDERR_SNIPPET = 400
_MAXIMUM_RATIO = Decimal("10")


@dataclass(frozen=True, slots=True)
class GpuMemoryProbeOutcome:
    """Result of the pre-campaign GPU memory counter verification probe."""

    status: Literal["not_applicable", "passed", "failed"]
    reused: bool
    receipt_path: Path | None
    source_commit: str | None
    exit_code: int | None = None
    reason: str | None = None
    envelope: JsonObject | None = None


def _parse_ratio(raw: object) -> Decimal | None:
    if isinstance(raw, bool) or not isinstance(raw, (int, float, str)):
        return None
    try:
        value = Decimal(str(raw))
    except InvalidOperation:
        return None
    return value if value.is_finite() else None


def _validate_before_after_bytes(data: JsonObject, delta: int) -> str | None:
    before = data.get("gpu_before_bytes")
    after = data.get("gpu_after_bytes")
    if type(after) is not int or after < 0:
        return "GPU memory probe requires a non-negative integer gpu_after_bytes"
    if before is not None and (type(before) is not int or before < 0):
        return "GPU memory probe gpu_before_bytes must be null or a non-negative integer"
    baseline = 0 if before is None else before
    if after - baseline != delta:
        return "GPU memory probe before/after bytes contradict gpu_delta_bytes"
    return None


def _validate_gpu_memory_measurements(data: JsonObject) -> str | None:
    if (
        data.get("kind") != "gpu_memory_probe"
        or data.get("gpu_counter_verified") is not True
        or data.get("gpu_reason") is not None
    ):
        return "GPU memory probe data does not report a verified counter rise"
    expected = data.get("expected_allocation_bytes")
    lower = data.get("lower_bound_bytes")
    upper = data.get("upper_bound_bytes")
    delta = data.get("gpu_delta_bytes")
    if not all(type(value) is int for value in (expected, lower, upper, delta)):
        return "GPU memory probe data lacks integer allocation, bound, or observed delta bytes"
    assert (
        isinstance(expected, int)
        and isinstance(lower, int)
        and isinstance(upper, int)
        and isinstance(delta, int)
    )
    min_ratio = _parse_ratio(data.get("minimum_rise_ratio"))
    max_ratio = _parse_ratio(data.get("maximum_rise_ratio"))
    if (
        expected < 1
        or min_ratio is None
        or max_ratio is None
        or not Decimal(0) < min_ratio <= Decimal(1)
        or not Decimal(1) <= max_ratio <= _MAXIMUM_RATIO
        or lower != int(expected * float(min_ratio))
        or upper != int(expected * float(max_ratio))
    ):
        return "GPU memory probe allocation bounds or rise ratios are missing or inconsistent"
    if lower < 1 or not lower <= delta <= upper:
        return "GPU memory probe observed delta is outside the declared verification bounds"
    return _validate_before_after_bytes(data, delta)


def _validate_verified_gpu_memory_envelope(root: Path, envelope: JsonObject | None) -> str | None:
    if envelope is None:
        return "probe-gpu-memory did not emit a JSON command envelope"
    try:
        validate_public_document(root, "command-envelope.schema.json", envelope)
    except BenchmarkError as error:
        return f"probe-gpu-memory envelope failed schema validation: {error}"
    if (
        envelope.get("command") != "probe-gpu-memory"
        or envelope.get("status") != "success"
        or envelope.get("errors") != []
    ):
        return "probe-gpu-memory envelope does not report a clean success"
    raw_data = envelope.get("data")
    if not isinstance(raw_data, dict):
        return "probe-gpu-memory envelope lacks data object"
    return _validate_gpu_memory_measurements(raw_data)


def _envelope_error_reason(envelope: JsonObject | None) -> str | None:
    if envelope is None:
        return None
    errors = envelope.get("errors")
    if isinstance(errors, list) and errors and isinstance(errors[0], dict):
        message = errors[0].get("message")
        if isinstance(message, str) and message.strip():
            return message.strip()
    return None


def _parse_gpu_memory_probe_envelope(
    root: Path,
    completed: subprocess.CompletedProcess[str],
) -> tuple[bool, JsonObject | None, str | None]:
    raw_out = completed.stdout.strip()
    envelope: JsonObject | None = None
    if raw_out:
        try:
            parsed = json.loads(raw_out)
        except json.JSONDecodeError:
            parsed = None
        if isinstance(parsed, dict):
            envelope = cast(JsonObject, parsed)
    if completed.returncode != 0:
        detail = (
            _envelope_error_reason(envelope)
            or (completed.stderr or raw_out).strip()[-_MAX_STDERR_SNIPPET:]
        )
        return False, envelope, detail or f"probe-gpu-memory exited {completed.returncode}"
    validation_error = _validate_verified_gpu_memory_envelope(root, envelope)
    if validation_error is not None:
        return False, envelope, validation_error
    return True, envelope, None


def _load_reusable_receipt(
    root: Path,
    receipt_path: Path,
    source_commit: str,
) -> GpuMemoryProbeOutcome | None:
    if not receipt_path.exists():
        return None
    loaded = load_json(receipt_path, "GPU memory probe receipt", canonical=True)
    if loaded.get("schema") != GPU_MEMORY_PROBE_STATE_SCHEMA:
        raise BenchmarkError("BENCH_HARDWARE_LIMIT", "unsupported GPU memory probe receipt")
    if loaded.get("source_commit") != source_commit:
        raise BenchmarkError(
            "BENCH_HARDWARE_LIMIT",
            "GPU memory probe receipt source_commit differs from current checkout HEAD",
        )
    if loaded.get("status") != "passed":
        return None
    if type(loaded.get("exit_code")) is not int or loaded.get("exit_code") != 0:
        raise BenchmarkError(
            "BENCH_HARDWARE_LIMIT",
            "cached GPU memory probe receipt claims passed with a non-zero or missing exit_code",
        )
    if loaded.get("reason") is not None:
        raise BenchmarkError(
            "BENCH_HARDWARE_LIMIT",
            "cached GPU memory probe receipt claims passed while recording a failure reason",
        )
    cached_env = require_object(loaded.get("envelope"), "GPU memory probe envelope")
    validation_error = _validate_verified_gpu_memory_envelope(root, cached_env)
    if validation_error is not None:
        raise BenchmarkError(
            "BENCH_HARDWARE_LIMIT",
            f"cached GPU memory probe receipt failed verification: {validation_error}",
        )
    return GpuMemoryProbeOutcome(
        status="passed",
        reused=True,
        receipt_path=receipt_path,
        source_commit=source_commit,
        exit_code=0,
        envelope=cached_env,
    )


def run_or_reuse_gpu_memory_probe(
    root: Path,
    state_root: Path,
    selected_devices: frozenset[DeviceTarget],
    *,
    command_runner: CommandRunner | None = None,
    timeout_seconds: float = GPU_MEMORY_PROBE_TIMEOUT_SECONDS,
) -> GpuMemoryProbeOutcome:
    """Verify the GPU DRM fdinfo memory counter once in a bounded clean child, bound to HEAD."""
    if timeout_seconds <= 0:
        raise BenchmarkError("BENCH_HARDWARE_LIMIT", "GPU memory probe timeout must be positive")
    canonical_root = root.resolve(strict=True)
    source_commit = require_git_head_commit(canonical_root)
    if "gpu" not in selected_devices:
        return GpuMemoryProbeOutcome(
            status="not_applicable",
            reused=False,
            receipt_path=None,
            source_commit=source_commit,
        )
    workspace, _ = resolve_probe_workspace(canonical_root, state_root)
    receipt_path = workspace / GPU_MEMORY_PROBE_FILENAME
    reusable = _load_reusable_receipt(canonical_root, receipt_path, source_commit)
    if reusable is not None:
        return reusable
    completed = (
        command_runner(
            (str(canonical_root / "kamerton"), "bench", "probe-gpu-memory", "--json"),
            canonical_root,
        )
        if command_runner is not None
        else run_bounded_command(
            (str(canonical_root / "kamerton"), "bench", "probe-gpu-memory", "--json"),
            canonical_root,
            timeout_seconds=timeout_seconds,
        )
    )
    passed, envelope, reason = _parse_gpu_memory_probe_envelope(canonical_root, completed)
    status: Literal["passed", "failed"] = "passed" if passed else "failed"
    record: JsonObject = {
        "schema": GPU_MEMORY_PROBE_STATE_SCHEMA,
        "source_commit": source_commit,
        "status": status,
        "exit_code": completed.returncode,
        "reason": reason,
        "envelope": envelope,
    }
    atomic_write_canonical_json(receipt_path, record)
    return GpuMemoryProbeOutcome(
        status=status,
        reused=False,
        receipt_path=receipt_path,
        source_commit=source_commit,
        exit_code=completed.returncode,
        reason=reason,
        envelope=envelope,
    )


__all__ = [
    "GPU_MEMORY_PROBE_TIMEOUT_SECONDS",
    "GpuMemoryProbeOutcome",
    "run_or_reuse_gpu_memory_probe",
]
