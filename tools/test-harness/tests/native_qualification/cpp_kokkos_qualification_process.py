"""Kokkos-owned ordinary case1b invocation, using the existing neutral custody.

No vendor diagnostic is invented for project-owned Kokkos kernels. Actual
capability observations and canonical role judgments remain separate evidence;
capturing two graph runs alone does not admit training or an accepted route.
"""

from __future__ import annotations

from pathlib import Path

from kamerton_benchmark.jsonio import (
    JsonObject,
)
from kamerton_benchmark.models import _EXECUTION_FIELDS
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
)

CHILD_TIMEOUT_MILLISECONDS = 90_000
MAXIMUM_STREAM_BYTES = 8 * 1024 * 1024


def invoke_ordinary(
    directory: Path,
    executable: Path,
    request: JsonObject,
    expected_binding: ProducerBinding,
) -> JsonObject:
    """Keep actual original streams and producer identity, including refusals."""
    require(
        expected_binding.runtime_identity is None
        and expected_binding.executable_sha256 is not None,
        "native Kokkos build binding is absent",
    )
    argv = (
        "/usr/bin/env",
        "HIP_VISIBLE_DEVICES=0",
        str(executable),
        str(request["verb"]),
        "--request",
        "request.json",
        "--report",
        "outputs/report.json",
    )
    invoke_graph_child(
        directory,
        request,
        argv,
        environment_assignments=argv[1:2],
        limits=GraphChildLimits(CHILD_TIMEOUT_MILLISECONDS, MAXIMUM_STREAM_BYTES),
    )
    report = authenticate_report(directory, request)
    producer = report_producer(report)
    authenticate_producer(producer, expected_binding, "cpp_kokkos")
    authenticate_kokkos_registration(producer)
    return report


def authenticate_kokkos_registration(producer: JsonObject) -> None:
    """Kokkos registration complements the neutral transport's source/build custody."""
    require(
        producer["implementation"]
        == {
            "engine_id": "cpp_kokkos",
            "family_id": "cpp_kokkos",
            "projection_id": "cpp",
            "registered": True,
        },
        "ordinary Kokkos registration differs",
    )


def capture_case1b(
    directory: Path,
    *,
    executable: Path,
    selection: CaseCaptureSelection,
    expected_binding: ProducerBinding,
) -> JsonObject:
    """Consume the selected Kokkos route without duplicating the judge or custody."""
    require(executable.name == "kamerton-engine-cpp_kokkos", "ordinary executable name differs")
    require(selection.execution.get("compute_dtype") == "bf16", "Kokkos case1b must use BF16")
    authenticate_kokkos_route(selection.execution)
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


def authenticate_kokkos_route(execution: JsonObject) -> None:
    """One declared complete execution check for graph and optimizer custody."""
    compute_dtype = execution.get("compute_dtype")
    require(
        set(execution) == _EXECUTION_FIELDS
        and compute_dtype in ("fp32", "bf16")
        and execution.get("engine_id") == "cpp_kokkos"
        and execution.get("backend_id") == "kokkos_hip"
        and execution.get("provider_id") == "project_owned_kokkos"
        and execution.get("configuration_id") == f"cpp_kokkos_rocm_gfx1151_{compute_dtype}"
        and execution.get("device_id") == "gfx1151"
        and execution.get("target_id") == "gpu"
        and execution.get("storage_dtype") == compute_dtype
        and execution.get("accumulation_dtype") == "fp32"
        and execution.get("master_dtype") == "fp32",
        "Kokkos capture must use its declared route",
    )
    require(
        execution.get("materialization_permission") == "forbid",
        "materialization permission differs",
    )
