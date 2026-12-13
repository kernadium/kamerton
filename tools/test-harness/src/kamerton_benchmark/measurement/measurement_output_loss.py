"""Post-clock final-prefix inference loss, reusing the canonical loss-only implementation."""

from __future__ import annotations

import os
import stat
from math import isfinite
from pathlib import Path
from typing import TYPE_CHECKING, cast

from ..jsonio import (
    BenchmarkError,
    JsonObject,
    canonical_json_bytes,
    require_array,
    require_integer,
    require_object,
    sha256_bytes,
)
from ..ordinary.ordinary_requests import configuration
from ..storage.store_io import load_owned_json, owned_parent
from .measurement_inference_inputs import (
    final_target_reference,
    is_time_budget_response,
    loss_count,
)

if TYPE_CHECKING:
    from ..storage.store import FileStore


# Like the existing producer decoder, basic CLI admission must remain available
# without the optional backend-free numerical package. This never substitutes
# another loss implementation when those dependencies are absent.
_LOSS_DEPENDENCY_ERROR: ModuleNotFoundError | None
try:
    import numpy as np
    from kamerton_canonical.configuration import parse_configuration, validate_configuration
    from kamerton_canonical.data_type import FloatTensor, Target, require_numeric_mode
    from kamerton_canonical.kernels.graph_losses import loss_value
    from kamerton_canonical.tensorpack import (
        TensorDType,
        TensorPackResourceBudget,
        TensorRecord,
        read_tensorpack_stream,
        tensorpack_extent,
    )
except ModuleNotFoundError as missing_dependency:
    if missing_dependency.name not in {"numpy", "kamerton_canonical"}:
        raise
    _LOSS_DEPENDENCY_ERROR = missing_dependency
else:
    _LOSS_DEPENDENCY_ERROR = None


def _require_loss_dependencies() -> None:
    if _LOSS_DEPENDENCY_ERROR is not None:
        raise BenchmarkError(
            "BENCH_INFERENCE_LOSS",
            "activate the existing backend-free loss/TensorPack dependencies",
        ) from _LOSS_DEPENDENCY_ERROR


def retain_final_output(
    store: FileStore, bundle: Path, sample: Path, profile: JsonObject, execution: JsonObject
) -> None:
    """Retain only the final output for loss replay; not weights or backward state."""
    _require_loss_dependencies()
    report = load_owned_json(bundle, sample / "outputs/report.json", "final forward report")
    outputs = require_array(report["outputs"], "outputs")
    if report["status"] != "success" or len(outputs) != 1:
        raise BenchmarkError("BENCH_INFERENCE_LOSS", "final forward output is absent")
    reference = require_object(outputs[0], "final output")
    if reference["name"] != "output" or reference["path"] != "outputs/output":
        raise BenchmarkError("BENCH_INFERENCE_LOSS", "unexpected final output declaration")
    workload = require_object(profile["workload_configuration"], "workload")
    model = require_object(profile["model_configuration"], "model")
    shape = (
        require_integer(workload["batch_size"], 1, (1 << 31) - 1, "batch"),
        require_integer(model["output_width"], 1, (1 << 31) - 1, "output width"),
    )
    limit = tensorpack_extent(
        (("output", 2 if execution["storage_dtype"] == "bf16" else 4, shape),)
    )[0]
    if not 0 < int(str(reference["byte_count"])) <= limit:
        raise BenchmarkError(
            "BENCH_INFERENCE_LOSS", "final output exceeds its shape-derived extent"
        )
    with owned_parent(bundle, sample / "outputs/output") as (parent, leaf):
        descriptor = os.open(leaf, os.O_RDONLY | os.O_CLOEXEC | os.O_NOFOLLOW, dir_fd=parent)
        try:
            store.create_once_descriptor(
                sample / "loss-output",
                descriptor,
                (int(str(reference["byte_count"])), str(reference["sha256"])),
            )
        finally:
            os.close(descriptor)


def _record(
    bundle: Path,
    path: Path,
    reference: JsonObject,
    expected: tuple[str, TensorDType, tuple[int, ...]],
) -> TensorRecord:
    _require_loss_dependencies()
    name, dtype, shape = expected
    file_bytes, tensors, payload_bytes = tensorpack_extent(((name, dtype.byte_count, shape),))
    budget = TensorPackResourceBudget(
        maximum_file_byte_count=file_bytes,
        maximum_tensor_count=tensors,
        maximum_total_payload_byte_count=payload_bytes,
    )
    with owned_parent(bundle, path) as (parent, leaf):
        descriptor = os.open(leaf, os.O_RDONLY | os.O_CLOEXEC | os.O_NOFOLLOW, dir_fd=parent)
        with os.fdopen(descriptor, "rb") as stream:
            if not stat.S_ISREG(os.fstat(stream.fileno()).st_mode):
                raise BenchmarkError("BENCH_INFERENCE_LOSS", "loss operand is not a regular file")
            records = read_tensorpack_stream(
                stream,
                expected_file_byte_count=int(str(reference["byte_count"])),
                expected_sha256=str(reference["sha256"]),
                resource_budget=budget,
            )
    if len(records) != 1 or (records[0].name, records[0].dtype, records[0].shape) != (
        name,
        dtype,
        shape,
    ):
        raise BenchmarkError("BENCH_INFERENCE_LOSS", "final output/target layout differs")
    return records[0]


def _array(record: TensorRecord) -> Target:
    _require_loss_dependencies()
    if record.dtype is TensorDType.BF16:
        # Exact widening of stored BF16 bits, including signed zero; no new rounding.
        return cast(
            "Target",
            (np.frombuffer(record.payload, dtype="<u2").astype(np.uint32) << 16)
            .view(np.float32)
            .reshape(record.shape),
        )
    dtype = "<u4" if record.dtype is TensorDType.UINT32 else "<f4"
    return cast("Target", np.frombuffer(record.payload, dtype=dtype).reshape(record.shape))


def final_output_loss(
    bundle: Path, sample: Path, profile: JsonObject, execution: JsonObject, count: int
) -> JsonObject:
    """Keep malformed/missing loss evidence typed, with its actual nested cause."""
    try:
        return _compute_final_output_loss(bundle, sample, profile, execution, count)
    except BenchmarkError:
        raise
    except (OSError, ValueError, TypeError, KeyError, OverflowError, MemoryError) as error:
        raise BenchmarkError(
            "BENCH_INFERENCE_LOSS", "post-clock final output loss failed"
        ) from error


def _compute_final_output_loss(
    bundle: Path, sample: Path, profile: JsonObject, execution: JsonObject, declared: int
) -> JsonObject:
    """Run only after WorkerClient returned: all GPU work/bytes already completed.

    This is loss of the ACTUAL last output against target at ordinal count-1,
    not mean loss over intermediate outputs and not part of forward timing.
    """
    _require_loss_dependencies()
    payload = canonical_json_bytes(configuration(profile, execution, training=True))
    admitted = validate_configuration(
        parse_configuration(
            payload, expected_byte_count=len(payload), expected_sha256=sha256_bytes(payload)
        )
    )
    workload = admitted.workload_configuration
    if workload is None or workload.loss_identity is None:
        raise BenchmarkError(
            "BENCH_INFERENCE_LOSS", "sample output loss requires a configured target"
        )
    # A time-budget session FINISHes its actual prefix and cycles its K inputs, so its count
    # comes from its retained session record and indexes the cycle, not the ordered rows.
    response = (
        load_owned_json(bundle, sample / "worker-response.json", "worker response")
        if (sample / "worker-response.json").exists()
        else None
    )
    count = loss_count(response, declared)
    ordered = not is_time_budget_response(response)
    if count < 1:
        raise BenchmarkError("BENCH_INFERENCE_LOSS", "no completed final prefix")
    steps = require_array(profile["steps"], "ordered loss targets")
    if ordered and count > len(steps):
        raise BenchmarkError("BENCH_INFERENCE_LOSS", "final target ordinal exceeds ordered data")
    target_reference = final_target_reference(profile, count)
    report = load_owned_json(bundle, sample / "outputs/report.json", "final forward report")
    outputs = require_array(report["outputs"], "outputs")
    if report["status"] != "success" or len(outputs) != 1:
        raise BenchmarkError("BENCH_INFERENCE_LOSS", "final forward did not publish one output")
    output_reference = require_object(outputs[0], "final output")
    if output_reference["name"] != "output" or output_reference["path"] != "outputs/output":
        raise BenchmarkError("BENCH_INFERENCE_LOSS", "unexpected final output declaration")
    shape = (workload.batch_size, admitted.model_configuration.output_width)
    mode = require_numeric_mode(execution["compute_dtype"])
    output = _record(
        bundle,
        sample / "loss-output",
        output_reference,
        ("output", TensorDType.BF16 if mode == "bf16" else TensorDType.FP32, shape),
    )
    classes = workload.loss_identity == "softmax_cross_entropy"
    target_shape = (workload.batch_size,) if classes else shape
    target = _record(
        bundle,
        sample / "loss-target",
        target_reference,
        ("target", TensorDType.UINT32 if classes else TensorDType.FP32, target_shape),
    )
    value = loss_value(
        admitted.model_configuration,
        workload,
        cast(FloatTensor, _array(output)),
        _array(target),
        mode,
    )
    if not isfinite(float(value)):
        raise BenchmarkError("BENCH_INFERENCE_LOSS", "actual final output loss is non-finite")
    return {
        "schema": "kamerton.inference-output-loss/v1",
        "status": "observed",
        "timing_scope": "after_forward_clock_stop",
        "aggregation": "actual_final_prefix_output_only",
        "forward_count": count,
        "final_ordinal": count - 1,
        "output": output_reference,
        "target": target_reference,
        "retained_output_path": "loss-output",
        "retained_target_path": "loss-target",
        "evaluator": "kamerton_canonical.kernels.graph_losses.loss_value",
        "value": float(value),
        "publication_eligible": False,
    }
