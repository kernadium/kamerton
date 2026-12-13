"""PyTorch FP32 tenfold setup drift stop for timing admission.

Gates timed PyTorch anchor runs (both FP32 and BF16) using fresh, device-matched
FP32 replay evidence: compares the device-peak absolute output difference across
the 15 FP32 rows of the stored canonical suite against ten times the pinned device
baseline peak (CPU and ROCm separately). Exceeding tenfold, or supplying missing,
unbound, incomplete or non-finite data, refuses timing admission so the run stops
before timing and reports the failing setup binding or peak difference. This guard
is NOT per-element ULP budgeting, NOT an FP32 pass/fail accuracy verdict, and NEVER
compares BF16 replay errors to FP32 ceilings or widens/substitutes for BF16 comparison.
"""

from __future__ import annotations

import codecs
import math
import re
from dataclasses import asdict, dataclass
from decimal import Decimal
from pathlib import Path
from typing import Literal, NamedTuple, cast

from ..comparison.identity import PINNED_TORCH_VERSION, PYTORCH_ENGINE_ID
from ..jsonio import (
    BenchmarkError,
    JsonObject,
    JsonValue,
    canonical_json_bytes,
    load_json,
    parse_json_bytes,
    require_array,
    require_exact_fields,
    require_integer,
    require_object,
    require_sha256,
    require_string,
)
from .route_inputs import authenticated_reference, reference_path

PYTORCH_FP32_GUARD_SCHEMA = "kamerton.pytorch-fp32-timing-guard-observation/v1"
PYTORCH_FP32_GUARD_SUITE_SHA256 = "50e5a6a6869dc94a3bb5b60215cbe1c064cfc25509445dafef4a68b2be5b229e"
PYTORCH_FP32_GUARD_PINNED_RUNTIME = PINNED_TORCH_VERSION
PYTORCH_FP32_GUARD_METRIC: Literal["device_peak_abs_output_diff"] = "device_peak_abs_output_diff"
PYTORCH_FP32_GUARD_MULTIPLIER = 10
PYTORCH_FP32_DRIFT_ERROR = "BENCH_PYTORCH_FP32_DRIFT"
PYTORCH_FP32_GUARD_ERROR = "BENCH_PYTORCH_FP32_GUARD"

_CANONICAL_STATUS_PATH = "spec/canonical-reference-status.json"
_EXPECTED_FLOAT32_DTYPE = "torch.float32"
_OBJECT_HASH_PATTERNS: dict[str, re.Pattern[str]] = {
    "sha1": re.compile(r"[0-9a-f]{40}\Z", flags=re.ASCII),
    "sha256": re.compile(r"[0-9a-f]{64}\Z", flags=re.ASCII),
}
_SOURCE_FIELDS = ("source_object_format", "source_tree", "source_commit")
_OBSERVATION_FIELDS = frozenset(_SOURCE_FIELDS) | {
    "schema",
    "engine_id",
    "suite_sha256",
    "torch_version",
    "device",
    "dtype",
    "rows",
}
_ROW_FIELDS = frozenset({"suite", "device", "torch", "roster", "mode", "phase", "site"}) | {
    "expected_dtype",
    "observed_dtype",
    "elements",
    "max_abs",
    "rms",
}

# Complete 15-row FP32 closure of stored suite 50e5a6a6... per device. Roster 1-adv has an exact
# zero baseline and is guarded via the device peak, never divided by.
EXPECTED_PYTORCH_FP32_ROWS: frozenset[tuple[str, str, str, int]] = frozenset(
    {
        ("1a", "phase01", "prediction", 256),
        ("1b", "phase01", "logits", 256),
        ("1-adv", "apply01", "logits", 256),
        *(("2a", f"apply0{step}", "prediction", 256) for step in range(1, 5)),
        *(("2b", f"apply0{step}", "logits", 252) for step in range(1, 5)),
        *(("3", f"apply0{step}", "logits", 252) for step in range(1, 5)),
    }
)


@dataclass(frozen=True, slots=True)
class PyTorchFp32DeviceBaseline:
    """Pinned sizing peak and exact tenfold stop ceiling for one PyTorch device class."""

    device_class: Literal["cpu", "rocm"]
    expected_target_id: Literal["cpu", "rocm"]
    expected_device_id: Literal["cpu", "gpu0"]
    torch_device: Literal["cpu", "cuda"]
    baseline_peak_abs_diff: Decimal
    sizing_evidence_filename: str
    sizing_evidence_sha256: str

    @property
    def tenfold_stop_ceiling(self) -> Decimal:
        return self.baseline_peak_abs_diff * PYTORCH_FP32_GUARD_MULTIPLIER


PYTORCH_FP32_DEVICE_BASELINES: dict[str, PyTorchFp32DeviceBaseline] = {
    "cpu": PyTorchFp32DeviceBaseline(
        "cpu",
        "cpu",
        "cpu",
        "cpu",
        Decimal("9.5367431640625e-7"),
        "pytorch-anchor-output-cpu-20261128.jsonl",
        "c7759af1db5e79f8af54f523237da67d3de004527a2148cbde2da242e18b64f6",
    ),
    "rocm": PyTorchFp32DeviceBaseline(
        "rocm",
        "rocm",
        "gpu0",
        "cuda",
        Decimal("2.384185791015625e-6"),
        "pytorch-anchor-output-gpu-20261128.jsonl",
        "c11de1a4797c769acf3c9a69ded1588d97bf68db55ffb3b7567cfabe420b0b41",
    ),
}


@dataclass(frozen=True, slots=True)
class PyTorchFp32TimingGuardVerdict:
    """Timing-admission record for a passing PyTorch FP32 setup drift stop."""

    device_class: Literal["cpu", "rocm"]
    torch_device: Literal["cpu", "cuda"]
    torch_version: str
    suite_sha256: str
    source_object_format: str
    source_tree: str
    source_commit: str | None
    row_count: int
    baseline_peak_abs_diff: Decimal
    tenfold_stop_ceiling: Decimal
    observed_peak_abs_diff: Decimal
    peak_rows: tuple[tuple[str, str, str], ...]
    sizing_evidence_filename: str
    sizing_evidence_sha256: str
    admitted_for_timing: Literal[True] = True
    guard_kind: Literal["fp32_setup_drift_stop"] = "fp32_setup_drift_stop"
    metric: Literal["device_peak_abs_output_diff"] = PYTORCH_FP32_GUARD_METRIC
    is_accuracy_verdict: Literal[False] = False
    fp32_accuracy_verdict: Literal["not_declared"] = "not_declared"
    bf16_comparison_effect: Literal["none"] = "none"

    def to_json(self) -> JsonObject:
        """Return a canonical JSON-serializable audit record of the guard decision."""
        raw = asdict(self)
        for field in ("baseline_peak_abs_diff", "tenfold_stop_ceiling", "observed_peak_abs_diff"):
            raw[field] = str(raw[field])
        raw["peak_rows"] = [
            {"roster": roster, "phase": phase, "site": site}
            for roster, phase, site in self.peak_rows
        ]
        return cast(JsonObject, raw)


def _guard_error(message: str) -> BenchmarkError:
    return BenchmarkError(PYTORCH_FP32_GUARD_ERROR, message)


def requires_pytorch_fp32_timing_guard(execution: JsonObject) -> bool:
    """Return True iff the execution is a PyTorch anchor route subject to the FP32 setup guard.

    Every timed PyTorch anchor mode (FP32 or BF16) requires fresh, device-matched FP32 setup
    drift evidence; BF16 replay accuracy stays strictly descriptive and is never compared to
    FP32 ceilings. Non-PyTorch routes return False.
    """
    return execution.get("engine_id") == PYTORCH_ENGINE_ID


def extract_pytorch_fp32_guard_rows(payload: bytes) -> list[JsonObject]:
    """Parse replay JSONL bytes strictly and retain only mode=fp32 rows."""
    if not payload or payload.startswith(codecs.BOM_UTF8):
        raise _guard_error("PyTorch replay JSONL is empty or has a UTF-8 BOM")
    try:
        decoded = payload.decode("utf-8", errors="strict")
    except UnicodeDecodeError as error:
        raise _guard_error("PyTorch replay JSONL is not valid UTF-8") from error
    fp32_rows: list[JsonObject] = []
    for line_number, line in enumerate(decoded.splitlines(), start=1):
        if not line.strip():
            raise _guard_error(f"PyTorch replay JSONL line {line_number} is blank")
        row = parse_json_bytes(line.encode("utf-8"), f"PyTorch replay JSONL line {line_number}")
        mode = row.get("mode")
        if mode not in {"fp32", "bf16"}:
            raise _guard_error(f"PyTorch replay JSONL line {line_number} has bad mode {mode!r}")
        if mode == "fp32":
            fp32_rows.append(row)
    return fp32_rows


def build_pytorch_fp32_guard_observation(
    rows: list[JsonObject],
    *,
    device: Literal["cpu", "cuda"],
    source: JsonObject,
    torch_version: str = PYTORCH_FP32_GUARD_PINNED_RUNTIME,
    suite_sha256: str = PYTORCH_FP32_GUARD_SUITE_SHA256,
) -> JsonObject:
    """Assemble a bound PyTorch FP32 timing-guard observation document."""
    return {
        "schema": PYTORCH_FP32_GUARD_SCHEMA,
        "engine_id": PYTORCH_ENGINE_ID,
        "suite_sha256": suite_sha256,
        "torch_version": torch_version,
        "source_tree": source["source_tree"],
        "source_object_format": source["source_object_format"],
        "source_commit": source.get("source_commit"),
        "device": device,
        "dtype": "fp32",
        "rows": cast(list[JsonValue], rows),
    }


def _select_device_baseline(execution: JsonObject) -> PyTorchFp32DeviceBaseline:
    compute_dtype = execution.get("compute_dtype")
    storage_dtype = execution.get("storage_dtype")
    if (
        execution.get("engine_id") != PYTORCH_ENGINE_ID
        or compute_dtype not in {"fp32", "bf16"}
        or storage_dtype != compute_dtype
    ):
        raise _guard_error(
            "PyTorch FP32 timing guard requires python_pytorch with matched fp32 or bf16 dtypes"
        )
    target_id = require_string(execution.get("target_id"), "PyTorch target_id")
    device_id = require_string(execution.get("device_id"), "PyTorch device_id")
    baseline = PYTORCH_FP32_DEVICE_BASELINES.get(target_id)
    if baseline is None or device_id != baseline.expected_device_id:
        raise _guard_error(
            f"unsupported PyTorch device binding target_id={target_id!r}, device_id={device_id!r}"
        )
    return baseline


class PyTorchTimingRoute(NamedTuple):
    """Route identity and authenticated runtime inputs for PyTorch FP32 timing admission."""

    execution: JsonObject
    runtime_inputs: JsonValue
    expected_source: JsonObject | None = None


def require_pinned_guard_suite(suite_root: Path | None) -> None:
    if suite_root is None:
        return
    status_path = suite_root / _CANONICAL_STATUS_PATH
    if not status_path.is_file():
        raise _guard_error(
            f"missing {_CANONICAL_STATUS_PATH} under {suite_root}; "
            "timing admission refused; restore the canonical-reference status file and rerun"
        )
    status = load_json(status_path, "canonical reference status")
    suite = require_object(status.get("suite_manifest"), "canonical suite manifest")
    suite_digest = require_sha256(
        suite.get("sha256"), "canonical suite sha256", error_code=PYTORCH_FP32_GUARD_ERROR
    )
    if suite_digest != PYTORCH_FP32_GUARD_SUITE_SHA256:
        raise _guard_error(
            "stored canonical suite SHA-256 differs from pinned PyTorch FP32 guard baseline; "
            "timing admission refused; verify the suite checkout or refresh the pinned guard "
            "baseline"
        )


def _require_object_hash(value: JsonValue, object_format: str, label: str) -> str:
    text = require_string(value, label)
    pattern = _OBJECT_HASH_PATTERNS.get(object_format)
    if pattern is None or pattern.fullmatch(text) is None:
        raise _guard_error(f"invalid {object_format!r} object hash for {label}")
    return text


def _verify_source_binding(
    observation: JsonObject, expected_source: JsonObject | None
) -> tuple[str, str, str | None]:
    object_format = require_string(observation.get("source_object_format"), "source_object_format")
    if object_format not in _OBJECT_HASH_PATTERNS:
        raise _guard_error(f"unsupported source_object_format {object_format!r}")
    source_tree = _require_object_hash(observation.get("source_tree"), object_format, "source_tree")
    raw_commit = observation.get("source_commit")
    source_commit = (
        None if raw_commit is None else _require_object_hash(raw_commit, object_format, "commit")
    )
    if expected_source is not None and (object_format, source_tree, source_commit) != tuple(
        expected_source.get(field) for field in _SOURCE_FIELDS
    ):
        raise _guard_error("PyTorch FP32 guard source binding differs from route source identity")
    return object_format, source_tree, source_commit


def _require_finite_nonnegative_decimal(value: JsonValue, label: str) -> Decimal:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise _guard_error(f"{label} must be a finite non-negative number")
    if isinstance(value, float) and not math.isfinite(value):
        raise _guard_error(f"{label} is non-finite and cannot attest the setup")
    numeric = Decimal(value) if isinstance(value, int) else Decimal.from_float(value)
    if numeric < 0:
        raise _guard_error(f"{label} must be non-negative, got {numeric}")
    return numeric


def _validate_fp32_row(
    raw_row: JsonValue, baseline: PyTorchFp32DeviceBaseline, suite_sha256: str, torch_version: str
) -> tuple[tuple[str, str, str], int, Decimal]:
    row = require_object(raw_row, "PyTorch FP32 guard row")
    require_exact_fields(row, _ROW_FIELDS, "PyTorch FP32 guard row")
    expected_bindings = (
        suite_sha256,
        baseline.torch_device,
        torch_version,
        "fp32",
        _EXPECTED_FLOAT32_DTYPE,
        _EXPECTED_FLOAT32_DTYPE,
    )
    actual_bindings = (
        row["suite"],
        row["device"],
        row["torch"],
        row["mode"],
        row["expected_dtype"],
        row["observed_dtype"],
    )
    if actual_bindings != expected_bindings:
        raise _guard_error("PyTorch FP32 guard row binding (suite/device/torch/mode/dtype) differs")
    key = (
        require_string(row["roster"], "row roster"),
        require_string(row["phase"], "row phase"),
        require_string(row["site"], "row site"),
    )
    elements = require_integer(row["elements"], 1, 1 << 31, "row elements")
    max_abs = _require_finite_nonnegative_decimal(row["max_abs"], "row max_abs")
    _require_finite_nonnegative_decimal(row["rms"], "row rms")
    return key, elements, max_abs


def _collect_fp32_rows(
    raw_rows: list[JsonValue],
    baseline: PyTorchFp32DeviceBaseline,
    suite_sha256: str,
    torch_version: str,
) -> dict[tuple[str, str, str], Decimal]:
    observed: dict[tuple[str, str, str], tuple[int, Decimal]] = {}
    for raw_row in raw_rows:
        key, elements, max_abs = _validate_fp32_row(raw_row, baseline, suite_sha256, torch_version)
        if key in observed:
            raise _guard_error(f"duplicate PyTorch FP32 guard row for {key!r}")
        observed[key] = (elements, max_abs)
    actual_closure = {(*key, elements) for key, (elements, _diff) in observed.items()}
    if actual_closure != EXPECTED_PYTORCH_FP32_ROWS:
        missing = sorted(EXPECTED_PYTORCH_FP32_ROWS - actual_closure)
        extra = sorted(actual_closure - EXPECTED_PYTORCH_FP32_ROWS)
        raise _guard_error(
            f"PyTorch FP32 guard needs complete 15-row suite closure; "
            f"missing={missing}, unexpected={extra}"
        )
    return {key: max_abs for key, (_elements, max_abs) in observed.items()}


def _check_header(
    observation: JsonObject,
    baseline: PyTorchFp32DeviceBaseline,
    expected_runtime: str | None,
) -> tuple[str, str]:
    require_exact_fields(observation, _OBSERVATION_FIELDS, "PyTorch FP32 timing guard observation")
    suite_sha256 = require_sha256(
        observation["suite_sha256"], "guard suite_sha256", error_code=PYTORCH_FP32_GUARD_ERROR
    )
    torch_version = require_string(observation["torch_version"], "guard torch_version")
    header_pairs = (
        (observation["schema"], PYTORCH_FP32_GUARD_SCHEMA),
        (observation["engine_id"], PYTORCH_ENGINE_ID),
        (observation["dtype"], "fp32"),
        (observation["device"], baseline.torch_device),
        (suite_sha256, PYTORCH_FP32_GUARD_SUITE_SHA256),
    )
    if any(actual != expected for actual, expected in header_pairs):
        raise _guard_error("PyTorch FP32 guard observation header binding differs from setup")
    if torch_version != PYTORCH_FP32_GUARD_PINNED_RUNTIME or (
        expected_runtime is not None and torch_version != expected_runtime
    ):
        raise _guard_error(
            f"PyTorch FP32 guard runtime {torch_version!r} differs from bound runtime "
            f"(pinned={PYTORCH_FP32_GUARD_PINNED_RUNTIME!r}, expected={expected_runtime!r}); "
            "timing admission refused; regenerate the guard observation on the pinned PyTorch "
            "runtime"
        )
    return suite_sha256, torch_version


def evaluate_pytorch_fp32_timing_guard(
    observation: JsonObject,
    *,
    execution: JsonObject,
    expected_source: JsonObject | None = None,
    expected_runtime: str | None = None,
    suite_root: Path | None = None,
) -> PyTorchFp32TimingGuardVerdict:
    """Evaluate the PyTorch FP32 device-peak tenfold setup drift stop."""
    baseline = _select_device_baseline(execution)
    require_pinned_guard_suite(suite_root)
    suite_sha256, torch_version = _check_header(observation, baseline, expected_runtime)
    object_format, source_tree, source_commit = _verify_source_binding(observation, expected_source)
    row_diffs = _collect_fp32_rows(
        require_array(observation["rows"], "PyTorch FP32 guard rows"),
        baseline,
        suite_sha256,
        torch_version,
    )
    observed_peak = max(row_diffs.values())
    peak_rows = tuple(sorted(key for key, value in row_diffs.items() if value == observed_peak))
    if observed_peak > baseline.tenfold_stop_ceiling:
        raise BenchmarkError(
            PYTORCH_FP32_DRIFT_ERROR,
            f"PyTorch FP32 timing admission refused on {baseline.device_class} "
            f"({baseline.torch_device}): device-peak abs output diff {observed_peak} exceeds "
            f"tenfold setup drift ceiling {baseline.tenfold_stop_ceiling} "
            f"(10x baseline {baseline.baseline_peak_abs_diff}; peak_rows={list(peak_rows)}). "
            "Timing admission stopped; inspect the PyTorch runtime, device state, and replay "
            "inputs before timing again; this setup drift stop is not an FP32 accuracy verdict.",
        )
    return PyTorchFp32TimingGuardVerdict(
        baseline.device_class,
        baseline.torch_device,
        torch_version,
        suite_sha256,
        object_format,
        source_tree,
        source_commit,
        len(row_diffs),
        baseline.baseline_peak_abs_diff,
        baseline.tenfold_stop_ceiling,
        observed_peak,
        peak_rows,
        baseline.sizing_evidence_filename,
        baseline.sizing_evidence_sha256,
    )


def _runtime_identity_bindings(document: JsonObject) -> tuple[JsonObject, str | None]:
    source: JsonObject = {field: document.get(field) for field in _SOURCE_FIELDS}
    raw_packages = document.get("packages")
    version = next(
        (
            item.get("version")
            for item in (raw_packages if isinstance(raw_packages, list) else ())
            if isinstance(item, dict) and item.get("name") == "torch"
        ),
        None,
    )
    return source, (version if isinstance(version, str) and version else None)


def _merge_expected_bindings(
    expected_source: JsonObject | None,
    derived_sources: list[JsonObject],
    derived_runtimes: list[str],
) -> tuple[JsonObject | None, str | None]:
    bound_source = expected_source or (derived_sources[0] if derived_sources else None)
    if bound_source is not None and any(
        any(bound_source.get(field) != src.get(field) for field in _SOURCE_FIELDS)
        for src in derived_sources
    ):
        raise _guard_error("retained PyTorch runtime identity source differs from route source")
    unique_runtimes = set(derived_runtimes)
    if len(unique_runtimes) > 1:
        raise _guard_error("retained PyTorch runtime identity torch version differs")
    return bound_source, (next(iter(unique_runtimes)) if unique_runtimes else None)


def require_pytorch_fp32_timing_admission(
    root: Path,
    route: PyTorchTimingRoute,
    *,
    suite_root: Path | None,
    measured: bool = True,
) -> PyTorchFp32TimingGuardVerdict | None:
    """Enforce the PyTorch FP32 tenfold drift stop on authenticated route runtime_inputs.

    Preflight and route preparation pass the repository checkout as ``suite_root`` so a missing
    or changed canonical-reference status file refuses fail-closed. Retained-bundle replay
    passes ``suite_root=None`` because preflight and preparation already checked the repository.
    """
    if not measured or not requires_pytorch_fp32_timing_guard(route.execution):
        return None
    guards: list[JsonObject] = []
    derived_sources: list[JsonObject] = []
    derived_runtimes: list[str] = []
    for value in require_array(route.runtime_inputs, "runtime inputs"):
        reference = require_object(value, "runtime input")
        relative = reference_path(reference, identity_only=True)
        if reference.get("role") == "binary_identity":
            continue
        payload = authenticated_reference(root, reference)
        if not (relative.endswith(".json") and payload.startswith(b"{")):
            continue
        document = parse_json_bytes(payload, "runtime input")
        if document.get("schema") == PYTORCH_FP32_GUARD_SCHEMA:
            if canonical_json_bytes(document) != payload:
                raise BenchmarkError("BENCH_JSON_CANONICAL", "guard observation must be canonical")
            guards.append(document)
        elif (
            document.get("kind") == "interpreted_runtime"
            and document.get("engine_id") == PYTORCH_ENGINE_ID
        ):
            source, runtime_version = _runtime_identity_bindings(document)
            derived_sources.append(source)
            if runtime_version is not None:
                derived_runtimes.append(runtime_version)
    if len(guards) != 1:
        raise _guard_error(
            "PyTorch FP32 timing admission requires exactly one authenticated setup drift guard "
            "observation in runtime_inputs; timing admission refused; attach a fresh guard "
            "observation and rerun"
        )
    bound_source, bound_runtime = _merge_expected_bindings(
        route.expected_source, derived_sources, derived_runtimes
    )
    return evaluate_pytorch_fp32_timing_guard(
        guards[0],
        execution=route.execution,
        expected_source=bound_source,
        expected_runtime=bound_runtime,
        suite_root=suite_root,
    )


__all__ = [
    "EXPECTED_PYTORCH_FP32_ROWS",
    "PYTORCH_ENGINE_ID",
    "PYTORCH_FP32_DEVICE_BASELINES",
    "PYTORCH_FP32_DRIFT_ERROR",
    "PYTORCH_FP32_GUARD_ERROR",
    "PYTORCH_FP32_GUARD_METRIC",
    "PYTORCH_FP32_GUARD_MULTIPLIER",
    "PYTORCH_FP32_GUARD_PINNED_RUNTIME",
    "PYTORCH_FP32_GUARD_SCHEMA",
    "PYTORCH_FP32_GUARD_SUITE_SHA256",
    "PyTorchFp32DeviceBaseline",
    "PyTorchFp32TimingGuardVerdict",
    "PyTorchTimingRoute",
    "build_pytorch_fp32_guard_observation",
    "evaluate_pytorch_fp32_timing_guard",
    "extract_pytorch_fp32_guard_rows",
    "require_pytorch_fp32_timing_admission",
    "requires_pytorch_fp32_timing_guard",
]
