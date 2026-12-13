"""Measured reference times per forward pass of one task, from verified machine probes.

A task is one network at one batch size on one device, with one measured reference per task.
Its measured reference time is the larger of two times: the forward pass's matrix work divided by
the device's measured peak matrix rate for the task's operand format, and the bytes the pass must
move divided by the measured copy bandwidth of the memory level those bytes fit in. Work counts are
matrix work only (a lower bound), while probe rates are measured references rather than physical
ceilings, so a specialized kernel may exceed a measured reference rate on this machine:

- matrix work counts only the multiply-adds of the projections (two operations each); RMSNorm,
  SiLU, residual and loss work are left out;
- moved bytes count every parameter once in the operand format, the FP32 input and the stored
  output once; activations may stay in cache and are left out.

The rates are measured, never assumed. Each is the highest per-run median among the selected
verified probe reports of that device: the matrix peak among runs with the task's operand format,
the bandwidth among copies of the task's level. A task whose bytes fit in the cache the probe
queried (the selected CPUs' last-level cache, or the GPU's L2) needs a copy measured within that
cache; a larger task needs a copy measured beyond it. A term without its measurement is not
measured and says which probe is missing; the measured reference is then the measured term alone,
labelled partial, representing that single measured reference term.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal, localcontext
from pathlib import Path
from typing import Final, Literal, cast

from ..jsonio import (
    BenchmarkError,
    JsonObject,
    load_json,
    require_array,
    require_exact_fields,
    require_integer,
    require_object,
    require_string,
)
from .receipts import load_acquired_rung
from .work_model.ladder import MeasuredRung
from .work_model.model_types import MAXIMUM_DIMENSION, FloatFormat

SELECTION_SCHEMA = "kamerton.hardware-limit-selection/v1"
DEVICES = ("CPU", "GPU")
# derived: TENSORPACK-001 stores FP32 in four bytes and BF16 in two.
_FORMAT_BYTES: dict[str, int] = {"fp32": 4, "bf16": 2}
_FP32_BYTES = 4
# derived: one multiply-add is two floating-point operations.
_OPERATIONS_PER_MULTIPLY_ADD = 2
# derived: each residual block has three projections (up, gate, down) of model x intermediate.
_PROJECTIONS_PER_BLOCK = 3
_TARGETS: dict[str, Literal["cpu", "gpu"]] = {"CPU": "cpu", "GPU": "gpu"}
# derived: serial AdamW32 per-parameter traffic = read/write FP32 master (8) + read FP32 grad (4)
# + read/write FP32 first and second moments (16) = 28 B/param, plus 2 B/param BF16 weight refresh.
_ADAMW32_BASE_BYTES: Final = 28
_WIDE_DECIMAL_PREC: Final = 80
SUPPORTED_TRAINING_OPTIMIZERS: Final = ("adamw32",)
COMPUTE_PLUS_OPTIMIZER_BOUND: Final = "compute + optimizer bandwidth"
# derived: BF16 forward arithmetic intensity is ~batch (batch-64 sits at 63.95-63.99 ops/B,
# batch-256 at 255.4-255.9 ops/B, batch-16384 at 14,550-16,153 ops/B; FP32 batch-64 is 32.0 ops/B
# and batch-256 is 127.8 ops/B; training batch-1 graph intensity is <=1.0 ops/B while batch-16384
# is >=11,896 ops/B). The fixed 64 ops/B display floor selects higher-intensity points for the
# achieved matrix-rate column; each device's actual limiting term is evaluated separately.
COMPUTE_POINT_ARITHMETIC_INTENSITY_FLOOR: Final = 64


@dataclass(frozen=True, slots=True)
class TaskWork:
    """What one forward pass of a network at a batch size must do, counted as lower bounds."""

    operations: int
    moved_bytes: int
    operand_format: FloatFormat


@dataclass(frozen=True, slots=True)
class TrainingTaskWork:
    """Two serial phases of one training step (graph forward+backward, plus optional optimizer)."""

    graph_operations: int
    graph_moved_bytes: int
    optimizer_moved_bytes: int | None
    operand_format: FloatFormat
    optimizer: str

    @property
    def optimizer_modeled(self) -> bool:
        """True when the optimizer phase traffic is modeled for reference times."""
        return self.optimizer_moved_bytes is not None


def _model_geometry(model: JsonObject) -> tuple[int, int, int, int, int]:
    inputs, width, intermediate, blocks, outputs = (
        require_integer(model[name], 1, MAXIMUM_DIMENSION, name)
        for name in (
            "input_width",
            "model_width",
            "intermediate_width",
            "block_count",
            "output_width",
        )
    )
    input_madds = inputs * width
    remaining_madds = blocks * _PROJECTIONS_PER_BLOCK * width * intermediate + width * outputs
    multiply_adds = input_madds + remaining_madds
    parameters = (
        multiply_adds + blocks * width + width + (outputs if model["output_bias"] is True else 0)
    )
    return inputs, outputs, input_madds, remaining_madds, parameters


def forward_work(model: JsonObject, batch_size: int, operand_format: FloatFormat) -> TaskWork:
    """Matrix operations and moved bytes of one forward pass (GRAPH-001 dimensions)."""
    inputs, outputs, input_madds, remaining_madds, parameters = _model_geometry(model)
    multiply_adds = input_madds + remaining_madds
    stored = _FORMAT_BYTES[operand_format]
    return TaskWork(
        operations=_OPERATIONS_PER_MULTIPLY_ADD * batch_size * multiply_adds,
        moved_bytes=parameters * stored + batch_size * (inputs * _FP32_BYTES + outputs * stored),
        operand_format=operand_format,
    )


def training_work(
    model: JsonObject,
    batch_size: int,
    operand_format: FloatFormat,
    *,
    optimizer: str = "adamw32",
) -> TrainingTaskWork:
    """Serial two-phase model for forward+backward plus modeled optimizer traffic.

    This is an analytical two-phase model, not a strict lower bound: OPT-STATE-001 permits
    engines to fuse backward and optimizer updates rather than writing FP32 gradients to memory.
    Graph matrix work and traffic do not depend on the optimizer and are returned for every
    optimizer variant; unmodeled optimizers (such as hybrid_blockwise_adamw8bit) leave
    optimizer_moved_bytes as None rather than inventing codec rates. Input-projection activation
    gradients are omitted from matrix work because training steps do not differentiate fixed inputs.
    """
    inputs, outputs, input_madds, remaining_madds, parameters = _model_geometry(model)
    stored = _FORMAT_BYTES[operand_format]
    graph_madds = 2 * input_madds + 3 * remaining_madds
    graph_moved = parameters * (stored + _FP32_BYTES) + batch_size * (
        inputs * _FP32_BYTES + outputs * _FP32_BYTES
    )
    optimizer_bytes: int | None = None
    if optimizer in SUPPORTED_TRAINING_OPTIMIZERS:
        opt_per_param = _ADAMW32_BASE_BYTES + (stored if operand_format == "bf16" else 0)
        optimizer_bytes = parameters * opt_per_param
    return TrainingTaskWork(
        graph_operations=_OPERATIONS_PER_MULTIPLY_ADD * batch_size * graph_madds,
        graph_moved_bytes=graph_moved,
        optimizer_moved_bytes=optimizer_bytes,
        operand_format=operand_format,
        optimizer=optimizer,
    )


@dataclass(frozen=True, slots=True)
class DeviceLimits:
    """The selected verified probe runs of one device, all from one machine context."""

    device: str
    rungs: tuple[MeasuredRung, ...]

    def __post_init__(self) -> None:
        identities = {(rung.device, rung.context_sha256, rung.cache_bytes) for rung in self.rungs}
        if self.device not in DEVICES or len(identities) != 1:
            raise BenchmarkError(
                "BENCH_HARDWARE_LIMIT", "one device's limits need runs of one device and context"
            )

    @property
    def cache_bytes(self) -> int | None:
        return self.rungs[0].cache_bytes


def task_limit(work: TaskWork, limits: DeviceLimits) -> JsonObject:
    """The larger of the measured compute and memory times, naming the resource that bounds."""
    terms = (_compute_term(work, limits), _memory_term(work, limits))
    measured = [term for term in terms if term["status"] == "measured"]
    bound = max(measured, key=lambda term: Decimal(str(term["seconds"])), default=None)
    return {
        "device": limits.device,
        "status": "not_measured"
        if bound is None
        else ("measured" if len(measured) == len(terms) else "partial"),
        "seconds": None if bound is None else bound["seconds"],
        "bound_by": None if bound is None else bound["resource"],
        "compute": terms[0],
        "memory": terms[1],
    }


def _compute_term(work: TaskWork, limits: DeviceLimits) -> JsonObject:
    candidates = [
        rung for rung in limits.rungs if rung.matrix_format.operand == work.operand_format
    ]
    term: JsonObject = {"resource": "compute", "work": work.operations}
    if not candidates:
        return {
            **term,
            "status": "not_measured",
            "reason": f"no {work.operand_format} matrix peak measured on this device",
        }
    peak = max(candidates, key=lambda rung: (rung.operations_per_second, rung.report_sha256))
    return {
        **term,
        "status": "measured",
        "rate_per_second": repr(peak.operations_per_second),
        "seconds": _seconds(work.operations, peak.operations_per_second),
        "probe": f"{peak.provider} {peak.matrix_format.operand} matrix multiply",
        "report_sha256": peak.report_sha256,
    }


def _memory_term_for_bytes(moved_bytes: int, limits: DeviceLimits) -> JsonObject:
    cache = limits.cache_bytes
    in_cache = cache is not None and moved_bytes <= cache
    level = "cache" if in_cache else "memory"
    candidates = [
        rung
        for rung in limits.rungs
        if cache is not None and (rung.memory_working_set_bytes <= cache) is in_cache
    ]
    term: JsonObject = {
        "resource": f"{level} bandwidth",
        "work": moved_bytes,
        "level": level,
        "cache_bytes": cache,
    }
    if not candidates:
        return {
            **term,
            "status": "not_measured",
            "reason": f"no copy measured within the {cache}-byte cache"
            if in_cache
            else "no copy measured beyond the cache",
        }
    fastest = max(candidates, key=lambda rung: (rung.memory_bytes_per_second, rung.report_sha256))
    return {
        **term,
        "status": "measured",
        "rate_per_second": repr(fastest.memory_bytes_per_second),
        "seconds": _seconds(moved_bytes, fastest.memory_bytes_per_second),
        "probe": f"copy of {fastest.memory_working_set_bytes} bytes",
        "report_sha256": fastest.report_sha256,
    }


def _memory_term(work: TaskWork, limits: DeviceLimits) -> JsonObject:
    return _memory_term_for_bytes(work.moved_bytes, limits)


def _combined_memory_bound(graph_mem: JsonObject, opt_mem: JsonObject) -> str:
    if graph_mem["level"] == "cache" and opt_mem["level"] == "cache":
        return "cache bandwidth"
    return "memory bandwidth"


def _combined_memory_probe(graph_mem: JsonObject, opt_mem: JsonObject) -> str:
    first, second = str(graph_mem["probe"]), str(opt_mem["probe"])
    return first if first == second else f"{first}; {second}"


def _sum_seconds(first: str, second: str) -> str:
    with localcontext() as ctx:
        ctx.prec = _WIDE_DECIMAL_PREC
        return str((Decimal(first) + Decimal(second)).normalize())


def _complete_training_phase(
    compute: JsonObject, graph_mem: JsonObject, opt_mem: JsonObject
) -> tuple[str, str, str, str]:
    comp_s, gmem_s = Decimal(str(compute["seconds"])), Decimal(str(graph_mem["seconds"]))
    if comp_s >= gmem_s:
        total = _sum_seconds(str(compute["seconds"]), str(opt_mem["seconds"]))
        return (
            "measured",
            total,
            COMPUTE_PLUS_OPTIMIZER_BOUND,
            f"{compute['probe']}; {opt_mem['probe']}",
        )
    total = _sum_seconds(str(graph_mem["seconds"]), str(opt_mem["seconds"]))
    return (
        "measured",
        total,
        _combined_memory_bound(graph_mem, opt_mem),
        _combined_memory_probe(graph_mem, opt_mem),
    )


def _partial_training_phase(
    compute: JsonObject, graph_mem: JsonObject, opt_mem: JsonObject
) -> tuple[str, str | None, str | None, str | None]:
    comp_ok = compute["status"] == "measured"
    gmem_ok = graph_mem["status"] == "measured"
    omem_ok = opt_mem["status"] == "measured"
    if gmem_ok and omem_ok:
        total = _sum_seconds(str(graph_mem["seconds"]), str(opt_mem["seconds"]))
        return (
            "partial",
            total,
            _combined_memory_bound(graph_mem, opt_mem),
            _combined_memory_probe(graph_mem, opt_mem),
        )
    if comp_ok and omem_ok:
        total = _sum_seconds(str(compute["seconds"]), str(opt_mem["seconds"]))
        return (
            "partial",
            total,
            COMPUTE_PLUS_OPTIMIZER_BOUND,
            f"{compute['probe']}; {opt_mem['probe']}",
        )
    if comp_ok:
        return "partial", str(compute["seconds"]), "compute", str(compute["probe"])
    if omem_ok or gmem_ok:
        term = opt_mem if omem_ok else graph_mem
        return "partial", str(term["seconds"]), str(term["resource"]), str(term["probe"])
    return "not_measured", None, None, None


def training_task_limit(work: TrainingTaskWork, limits: DeviceLimits) -> JsonObject:
    """Measured reference time for serial forward+backward phase plus AdamW32 optimizer phase."""
    if work.optimizer_moved_bytes is None:
        raise BenchmarkError(
            "BENCH_HARDWARE_LIMIT",
            "optimizer variant is not modeled for measured training-step limits",
        )
    graph_work = TaskWork(work.graph_operations, work.graph_moved_bytes, work.operand_format)
    compute = _compute_term(graph_work, limits)
    graph_mem = _memory_term_for_bytes(work.graph_moved_bytes, limits)
    opt_mem = _memory_term_for_bytes(work.optimizer_moved_bytes, limits)
    all_measured = all(term["status"] == "measured" for term in (compute, graph_mem, opt_mem))
    status, seconds, bound_by, probe = (
        _complete_training_phase(compute, graph_mem, opt_mem)
        if all_measured
        else _partial_training_phase(compute, graph_mem, opt_mem)
    )
    return {
        "device": limits.device,
        "status": status,
        "seconds": seconds,
        "bound_by": bound_by,
        "probe": probe,
        "compute": compute,
        "graph_memory": graph_mem,
        "optimizer_memory": opt_mem,
    }


def _seconds(work: int, rate: float) -> str:
    """Work over its rate, in seconds, as an exact decimal of the binary64 rate."""
    return str((Decimal(work) / Decimal(rate)).normalize())


def load_device_limits(root: Path, selection_path: Path) -> dict[str, DeviceLimits]:
    """Each device's selected acquired reports, every one fully verified before use."""
    document = load_json(selection_path, "hardware-limit selection")
    require_exact_fields(document, frozenset({"schema", "devices"}), "hardware-limit selection")
    if document["schema"] != SELECTION_SCHEMA:
        raise BenchmarkError("BENCH_HARDWARE_LIMIT", "hardware-limit selection version differs")
    devices = require_object(document["devices"], "selected devices")
    limits: dict[str, DeviceLimits] = {}
    for device, value in devices.items():
        if device not in _TARGETS:
            raise BenchmarkError("BENCH_HARDWARE_LIMIT", f"unknown device {device}")
        rungs = []
        for row in require_array(value, "selected reports"):
            selected = require_object(row, "selected report")
            require_exact_fields(
                selected, frozenset({"report_path", "receipt_path"}), "selected report"
            )
            rungs.append(
                load_acquired_rung(
                    _TARGETS[device],
                    Path(require_string(selected["report_path"], "report path")),
                    Path(require_string(selected["receipt_path"], "receipt path")),
                    root,
                )
            )
        limits[device] = DeviceLimits(device, tuple(rungs))
    return limits


def operand_format(execution: JsonObject) -> FloatFormat:
    """A route's matrix operand format: its compute type."""
    value = require_string(execution["compute_dtype"], "compute type")
    if value not in _FORMAT_BYTES:
        raise BenchmarkError("BENCH_HARDWARE_LIMIT", f"no limit for compute type {value}")
    return cast(FloatFormat, value)


def is_compute_point_work(operations: int, moved_bytes: int) -> bool:
    """True when the point's matrix-work arithmetic intensity classifies it as a compute point."""
    return (
        operations > 0
        and moved_bytes > 0
        and operations >= moved_bytes * COMPUTE_POINT_ARITHMETIC_INTENSITY_FLOOR
    )


def point_is_compute(work: TaskWork | TrainingTaskWork) -> bool:
    """Decide from the point's own work counts whether every row shows reached matrix TFLOPS."""
    if isinstance(work, TaskWork):
        return is_compute_point_work(work.operations, work.moved_bytes)
    return is_compute_point_work(work.graph_operations, work.graph_moved_bytes)
