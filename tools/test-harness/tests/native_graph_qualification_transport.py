"""Engine-neutral test custody for actual graph stores; never a numerical evaluator."""

from __future__ import annotations

import os
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path

from kamerton_benchmark.jsonio import (
    JsonObject,
    JsonValue,
    canonical_json_bytes,
    descriptor_identity,
    parse_json_bytes,
    read_regular_file,
    require_array,
    require_object,
    require_string,
    sha256_bytes,
)
from kamerton_benchmark.ordinary.ordinary_requests import artifact_reference, ordinary_request
from kamerton_benchmark.publication.checked_threads import (
    capture_settings,
    launch_receipts,
    verify_checked_settings,
)
from kamerton_benchmark.publication.same_computation import (
    verify_same_computation,
)
from kamerton_benchmark.runtime.interpreted_runtime import (
    verify_runtime_identity,
    verify_runtime_producer,
)
from kamerton_smoke.process import ProcessResult, controlled_environment, run_direct_child
from route_admission.graph_custody import (
    MAXIMUM_CAPTURE_BYTES,
    require,
    retain_file,
    retained,
)

__all__ = ["MAXIMUM_CAPTURE_BYTES", "require", "retain_file", "retained"]

GRAPH_MEMBERS = frozenset({"activation_cache", "backward", "gradients"})
REQUIRED_RUN_COUNT = 2
OBSERVATION_SCOPE = "correctness_only_retained_device_stores_not_residency_or_timing"
TENSORPACK_CONTRACT = "kamerton:tensorpack:1.0"
TENSORPACK_MEDIA = "application/vnd.kamerton.tensorpack.v1"


@dataclass(frozen=True, slots=True)
class GraphCapture:
    index: JsonObject
    runs: tuple[dict[str, bytes], dict[str, bytes]]
    index_sha256: str


@dataclass(frozen=True, slots=True)
class ProducerBinding:
    """Externally selected build identity, never derived from candidate claims."""

    commit: str | None
    tree: str
    executable_sha256: str | None = None
    runtime_identity: JsonObject | None = None


def load_graph_capture(
    directory: Path,
    *,
    expected_index_sha256: str,
    expected_binding: ProducerBinding,
    expected_execution: JsonObject,
) -> GraphCapture:
    """Bind both actual runs to externally selected source and execution identities."""
    index = load_capture_index(
        directory,
        expected_index_sha256=expected_index_sha256,
        expected_binding=expected_binding,
        expected_execution=expected_execution,
    )
    runs = load_capture_runs(
        directory, index, kind="graph", phases={"phase01"}, members=GRAPH_MEMBERS
    )
    return GraphCapture(index, runs, expected_index_sha256)


def load_capture_runs(
    directory: Path, index: JsonObject, *, kind: str, phases: set[str], members: frozenset[str]
) -> tuple[dict[str, bytes], dict[str, bytes]]:
    """Authenticate the complete member closure and require two identical own observations."""
    require(index["capture_kind"] == kind, "capture kind differs")
    require(index["phase_id"] in phases, "capture phase differs")
    rows = index["runs"]
    require(
        type(rows) is list and len(rows) == REQUIRED_RUN_COUNT,
        "two actual own-route runs are required",
    )
    assert isinstance(rows, list)
    runs = []
    for row in rows:
        references = require_object(row, "native capture run")
        require(set(references) == members, "capture member closure differs")
        runs.append(
            {
                name: retained(directory, require_object(value, name))
                for name, value in references.items()
            }
        )
    require(runs[0] == runs[1], "actual own-route retained bytes are not repeatable")
    return runs[0], runs[1]


def load_capture_index(
    directory: Path,
    *,
    expected_index_sha256: str,
    expected_binding: ProducerBinding,
    expected_execution: JsonObject,
) -> JsonObject:
    """Shared byte/producer custody for the existing graph and optimizer captures."""
    raw = read_regular_file(directory / "capture.json")
    require(len(raw) <= MAXIMUM_CAPTURE_BYTES, "capture index exceeds bound")
    require(sha256_bytes(raw) == expected_index_sha256, "capture index digest differs")
    index = parse_json_bytes(raw, "native graph qualification capture")
    require(canonical_json_bytes(index) == raw, "capture index is not canonical")
    capture_kind = index.get("capture_kind")
    require(capture_kind in ("graph", "optimizer"), "unsupported capture kind")
    require(
        set(index)
        == {"capture_kind", "execution", "producer", "observation_scope", "runs"}
        | {"case_manifest", "phase_id"}
        | ({"runtime_identity"} if expected_binding.runtime_identity is not None else set())
        | ({"same_computation", "launch_observations"} if "same_computation" in index else set()),
        "capture index fields differ",
    )
    if "same_computation" in index:
        computation = verify_same_computation(index["same_computation"])
        verify_checked_settings(
            directory, expected_execution, computation, index["launch_observations"]
        )
    require(index["observation_scope"] == OBSERVATION_SCOPE, "observation scope differs")
    require(index["execution"] == expected_execution, "capture execution differs")
    require(
        bool(require_string(expected_execution.get("engine_id"), "selected engine"))
        and bool(require_string(expected_execution.get("backend_id"), "selected backend"))
        and expected_execution.get("compute_dtype") in ("fp32", "bf16")
        and expected_execution.get("storage_dtype") == expected_execution.get("compute_dtype"),
        "capture is not the selected compute/storage route",
    )
    producer = require_object(index["producer"], "native graph producer")
    files = authenticate_producer(producer, expected_binding, str(expected_execution["engine_id"]))
    if expected_binding.runtime_identity is not None:
        runtime = require_object(index["runtime_identity"], "interpreted runtime identity")
        verify_runtime_identity(expected_binding.runtime_identity, runtime)
        verify_runtime_producer(runtime, producer)
        require(
            not files
            and require_object(runtime["executable"], "runtime executable")["sha256"]
            == expected_binding.executable_sha256,
            "interpreted executable identity differs",
        )
    return index


def authenticate_producer(
    producer: JsonObject,
    expected_binding: ProducerBinding,
    engine_id: str,
    *,
    require_executable: bool = False,
) -> list[JsonValue]:
    """One source/executable custody check for native capture and ordinary invocation."""
    implementation = require_object(producer["implementation"], "native graph implementation")
    require(implementation.get("engine_id") == engine_id, "producer engine differs")
    source = require_object(producer["source"], "native graph source")
    require(
        source.get("commit") == expected_binding.commit
        and source.get("tree") == expected_binding.tree,
        "producer source identity differs",
    )
    artifacts = require_object(producer["build_artifacts"], "native graph executable identity")
    files = require_array(artifacts.get("files"), "native graph executable files")
    if require_executable and expected_binding.runtime_identity is None:
        require(
            expected_binding.executable_sha256 is not None, "producer executable binding is absent"
        )
    if expected_binding.runtime_identity is None:
        require(bool(files), "producer executable identity is absent")
    if expected_binding.executable_sha256 is not None and expected_binding.runtime_identity is None:
        require(
            sum(
                require_object(value, "executable").get("sha256")
                == expected_binding.executable_sha256
                for value in files
            )
            == 1,
            "producer executable identity differs",
        )
    return files


def tensor_declaration(name: str) -> JsonObject:
    return {
        "name": name,
        "path": "outputs/" + name,
        "contract_id": TENSORPACK_CONTRACT,
        "media_type": TENSORPACK_MEDIA,
    }


def request_inputs(directory: Path, sources: dict[str, bytes]) -> list[JsonValue]:
    inputs: list[JsonValue] = []
    for name, payload in sources.items():
        relative = "inputs/" + name
        retain_file(directory, relative, payload)
        report = name == "activation_cache_report"
        inputs.append(
            artifact_reference(
                name,
                relative,
                payload,
                "kamerton:engine_protocol:1.0" if report else TENSORPACK_CONTRACT,
                "application/json" if report else TENSORPACK_MEDIA,
            )
        )
    return inputs


def authenticate_report(directory: Path, request: JsonObject) -> JsonObject:
    """Join the ordinary publication to its authenticated request and output bytes."""
    payload = read_regular_file(directory / "outputs/report.json")
    report = parse_json_bytes(payload, "ordinary engine report")
    require(canonical_json_bytes(report) == payload, "ordinary report is not canonical")
    require(
        report.get("status") == "success"
        and report.get("exit_code") == 0
        and report.get("request_sha256") == sha256_bytes(canonical_json_bytes(request))
        and report.get("request_id") == request["request_id"]
        and report.get("verb") == request["verb"]
        and report.get("inputs") == request["inputs"]
        and report.get("requested_execution") == request["requested_execution"]
        and report.get("resolved_execution") == request["requested_execution"],
        "ordinary report/request binding differs",
    )
    declarations = require_array(request["expected_outputs"], "ordinary declarations")
    outputs = require_array(report.get("outputs"), "ordinary outputs")
    require(len(outputs) == len(declarations), "ordinary output closure differs")
    for value, declared in zip(outputs, declarations, strict=True):
        reference = require_object(value, "ordinary output")
        declaration = require_object(declared, "ordinary declaration")
        require(
            all(
                reference.get(key) == declaration[key]
                for key in ("name", "path", "contract_id", "media_type")
            ),
            "ordinary output declaration differs",
        )
        retained(directory, reference)
    return report


def report_producer(report: JsonObject) -> JsonObject:
    provenance = require_object(report["provenance"], "ordinary provenance")
    snapshots = require_array(provenance["snapshots"], "ordinary snapshots")
    require(len(snapshots) == 1, "ordinary capture requires one authentic phase snapshot")
    snapshot = require_object(snapshots[0], "ordinary snapshot")
    return require_object(snapshot["producer_identity"], "ordinary engine producer")


@dataclass(frozen=True, slots=True)
class CaseCaptureSelection:
    """Authenticated scenario selection, separate from build/output identities."""

    source_root: Path
    fixture_root: Path
    manifest: JsonObject
    execution: JsonObject


@dataclass(frozen=True, slots=True)
class GraphChildLimits:
    """Existing supervisor's time and retained-stream resource bounds."""

    timeout_milliseconds: int
    maximum_stream_bytes: int


def invoke_graph_child(
    directory: Path,
    request: JsonObject,
    argv: tuple[str, ...],
    *,
    environment_assignments: tuple[str, ...],
    limits: GraphChildLimits,
) -> ProcessResult:
    """Retain the existing supervisor's complete child result without retrying."""
    retain_file(directory, "request.json", canonical_json_bytes(request))
    result = run_direct_child(
        argv, directory, limits.timeout_milliseconds, limits.maximum_stream_bytes
    )
    retain_file(directory, "stdout", result.stdout.retained)
    retain_file(directory, "stderr", result.stderr.retained)
    diagnostic = asdict(result)
    for name in ("stdout", "stderr"):
        diagnostic[name].pop("retained")
    supervisor_environment = controlled_environment(argv)
    diagnostic.update(
        argv=list(argv),
        supervisor_environment=supervisor_environment,
        environment=supervisor_environment
        | dict(item.split("=", 1) for item in environment_assignments),
        publishable=False,
        timeout_milliseconds=limits.timeout_milliseconds,
    )
    retain_file(directory, "process.json", canonical_json_bytes(diagnostic))
    require(
        result.exit_code == 0 and not result.timed_out and result.launch_error is None,
        "ordinary child failed; original process.json/streams retained",
    )
    require(
        result.output_complete and not result.stdout.truncated and not result.stderr.truncated,
        "SMOKE_OUTPUT_COMPLETE: complete original streams are required",
    )
    require(not result.stdout.retained, "ordinary stdout is not empty")
    return result


def run_member_references(directory: Path, ordinal: int) -> JsonObject:
    """Index original native stores without rewriting their names or values."""
    return {
        name: {
            "path": path,
            "byte_count": str(len(payload := read_regular_file(directory / path))),
            "sha256": sha256_bytes(payload),
        }
        for name, path in (
            ("activation_cache", f"run{ordinal}/forward/outputs/activation_cache"),
            ("backward", f"run{ordinal}/backward/outputs/backward_output"),
            ("gradients", f"run{ordinal}/backward/outputs/gradient_snapshot"),
        )
    }


@dataclass(frozen=True, slots=True)
class GraphCaptureInputs:
    """Selected case plus its ordinary inputs; no answer or tolerance payloads."""

    selection: CaseCaptureSelection
    configuration: JsonObject
    sources: dict[str, bytes]


def capture_graph_runs(
    directory: Path,
    *,
    executable: Path,
    inputs: GraphCaptureInputs,
    invoke: Callable[[Path, Path, JsonObject, ProducerBinding], JsonObject],
    expected_binding: ProducerBinding,
) -> JsonObject:
    """Run forward/cache-backward twice through the actual shipping executable."""
    selection, configuration, sources = inputs.selection, inputs.configuration, inputs.sources
    require(directory.is_dir() and not any(directory.iterdir()), "capture directory is not fresh")
    descriptor = os.open(executable, os.O_RDONLY | os.O_CLOEXEC | os.O_NOFOLLOW | os.O_NONBLOCK)
    try:
        require(
            descriptor_identity(descriptor)[1] == expected_binding.executable_sha256,
            "executable changed",
        )
    finally:
        os.close(descriptor)
    execution = selection.execution
    runs: list[JsonValue] = []
    reports: list[JsonValue] = []
    producer = None
    for ordinal in (1, 2):
        forward = directory / f"run{ordinal}/forward"
        forward.mkdir(parents=True)
        request = ordinary_request(
            f"graph-case1b-forward-{ordinal}",
            "forward",
            execution,
            configuration,
            (
                request_inputs(forward, sources),
                [tensor_declaration(name) for name in ("output", "loss", "activation_cache")],
            ),
        )
        forward_report = invoke(forward, executable, request, expected_binding)
        observed_producer = report_producer(forward_report)
        require(producer is None or producer == observed_producer, "own-run producer differs")
        producer = observed_producer
        backward = directory / f"run{ordinal}/backward"
        backward.mkdir(parents=True)
        backward_inputs = {name: sources[name] for name in ("parameters", "target")}
        backward_inputs.update(
            activation_cache=read_regular_file(forward / "outputs/activation_cache"),
            activation_cache_report=read_regular_file(forward / "outputs/report.json"),
        )
        request = ordinary_request(
            f"graph-case1b-backward-{ordinal}",
            "backward-from-cache",
            execution,
            configuration,
            (
                request_inputs(backward, backward_inputs),
                [tensor_declaration("backward_output"), tensor_declaration("gradient_snapshot")],
            ),
        )
        backward_report = invoke(backward, executable, request, expected_binding)
        require(report_producer(backward_report) == producer, "backward producer differs")
        runs.append(run_member_references(directory, ordinal))
        reports.append({"forward": forward_report, "backward": backward_report})
    index: JsonObject = {
        "capture_kind": "graph",
        "case_manifest": selection.manifest,
        "phase_id": "phase01",
        "execution": execution,
        "producer": producer,
        "observation_scope": OBSERVATION_SCOPE,
        "runs": runs,
    }
    computation = capture_same_computation(directory, execution)
    if computation is not None:
        index["same_computation"] = computation
        index["launch_observations"] = launch_receipts(directory)
    retain_file(directory, "ordinary-reports.json", canonical_json_bytes({"runs": reports}))
    return retain_file(directory, "capture.json", canonical_json_bytes(index))


def capture_same_computation(directory: Path, execution: JsonObject) -> JsonObject | None:
    """Bind actual recorded child launches; missing records never silently match timing."""
    return capture_settings(_REPOSITORY_ROOT, directory, execution)


_REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
