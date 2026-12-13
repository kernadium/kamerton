"""Case1b-only ordinary HIP capture; no answer bytes enter the engine process.

The existing bounded smoke supervisor owns each child. This adapter constructs
ordinary requests and retains complete reports/streams, not another numerical
judge or an accepted-route receipt. Other SCEN cases remain policy-gated.
"""

from __future__ import annotations

from pathlib import Path

from kamerton_benchmark.jsonio import (
    JsonObject,
    canonical_json_bytes,
)
from native_graph_qualification_comparison import selected_sources
from native_graph_qualification_transport import (
    CaseCaptureSelection,
    GraphCaptureInputs,
    GraphChildLimits,
    ProducerBinding,
    authenticate_producer,
    authenticate_report,
    capture_graph_runs,
    invoke_graph_child,
    report_producer,
    require,
    retain_file,
)

CHILD_TIMEOUT_MILLISECONDS = 90_000
MAXIMUM_STREAM_BYTES = 8 * 1024 * 1024


def invoke_ordinary(
    directory: Path,
    executable: Path,
    request: JsonObject,
    expected_binding: ProducerBinding,
) -> JsonObject:
    """Retain original terminal evidence even on failure; no retry or zero-work PASS."""
    argv = (
        "/usr/bin/env",
        "HIP_VISIBLE_DEVICES=0",
        "ROCBLAS_USE_HIPBLASLT=0",
        "ROCBLAS_USE_HIPBLASLT_BATCHED=0",
        "ROCBLAS_LAYER=9",
        str(executable),
        str(request["verb"]),
        "--request",
        "request.json",
        "--report",
        "outputs/report.json",
    )
    result = invoke_graph_child(
        directory,
        request,
        argv,
        environment_assignments=argv[1:5],
        limits=GraphChildLimits(CHILD_TIMEOUT_MILLISECONDS, MAXIMUM_STREAM_BYTES),
    )
    counts = completed_provider_counts(result.stderr.retained)
    retain_file(directory, "provider-counts.json", canonical_json_bytes(counts))
    report = authenticate_report(directory, request)
    producer = report_producer(report)
    authenticate_producer(producer, expected_binding, "cpp_hip", require_executable=True)
    return report


def completed_provider_counts(stderr: bytes) -> JsonObject:
    """Count actual completed rows in the retained stream, not presumed calls."""
    counts: dict[str, int] = {"hipblaslt": 0, "rocblas": 0}
    for line in stderr.splitlines():
        if not line.startswith(b"diagnostic=hip_bf16_product "):
            continue
        fields = dict(piece.split(b"=", 1) for piece in line.split() if b"=" in piece)
        library = fields.get(b"library", b"").decode("ascii")
        require(
            library in counts
            and fields.get(b"execution") == b"vendor_completed"
            and fields.get(b"evidence") == b"private_unqualified"
            and fields.get(b"native_matrix_core") == b"false",
            "completed provider diagnostic identity differs",
        )
        if library == "rocblas":
            require(
                fields.get(b"backend") == b"Tensile"
                and not ({b"kernel", b"index", b"workspace"} & fields.keys()),
                "rocBLAS diagnostic invents hipBLASLt fields",
            )
        else:
            require(
                {b"kernel", b"index", b"workspace"} <= fields.keys(),
                "hipBLASLt algorithm evidence absent",
            )
        counts[library] += 1
    require(sum(counts.values()) > 0, "no completed BF16 products were observed")
    return dict(counts)


def capture_case1b(
    directory: Path,
    *,
    executable: Path,
    selection: CaseCaptureSelection,
    expected_binding: ProducerBinding,
) -> JsonObject:
    """Keep HIP environment/provider capture local; delegate identical graph custody."""
    require(executable.name == "kamerton-engine-cpp_hip", "ordinary executable name differs")
    configuration, sources = selected_sources(
        selection.source_root, selection.fixture_root, selection.manifest, selection.execution
    )
    return capture_graph_runs(
        directory,
        executable=executable,
        inputs=GraphCaptureInputs(selection, configuration, sources),
        expected_binding=expected_binding,
        invoke=invoke_ordinary,
    )
