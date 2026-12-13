"""Open a diagnostic session on the ordinary, capability-checked forward route."""

from dataclasses import dataclass
from pathlib import Path

from ..jsonio import BenchmarkError, JsonObject
from ..measurement.measurement_admission import probe_route
from ..measurement.measurement_inference_inputs import MAXIMUM_SESSION_FORWARD_COUNT
from ..measurement.measurement_work import (
    PreparationContext,
    SampleInvocation,
    SampleWork,
    StorageContext,
    prepare_measurement_sample,
    prepare_workload,
)
from ..models import BenchmarkCell
from ..runtime.source_binding import SOURCE_BINDING_ARTIFACT_PATH, source_projection
from ..storage.artifacts import file_record
from ..supervision.session_client import SessionDeclaration
from ..supervision.session_io import MAXIMUM_STANDARD_COMMAND_TIMEOUT_SECONDS
from .diagnostic import collect_forward_diagnostic


@dataclass(frozen=True)
class ForwardDiagnosticPoint:
    cell: BenchmarkCell
    binding: JsonObject
    seconds: int


def run_ready_route_diagnostic(
    root: Path,
    storage: StorageContext,
    preparation: PreparationContext,
    point: ForwardDiagnosticPoint,
) -> JsonObject:
    """Use a point-private scratch directory; return a summary, never a benchmark bundle."""
    cell, binding = point.cell, point.binding
    if cell.operation != "forward":
        raise BenchmarkError("BENCH_DIAGNOSTIC_SCOPE", "forward diagnostic requires a forward cell")
    worker = preparation.worker
    support = probe_route(storage, cell, worker, binding)
    if support is None or support.get("status") != "implemented":
        raise BenchmarkError("BENCH_DIAGNOSTIC_SCOPE", f"resident forward not supported: {support}")
    worker.enable_measurement_state_records()
    profile = prepare_workload(root, storage, cell, preparation)
    store, bundle = storage
    sample = store.create_directory(bundle.relative_to(store.root) / "session/outputs").parent
    prepare_measurement_sample(
        root,
        storage,
        SampleWork(profile, cell, records_only=True, forward_maximum=MAXIMUM_SESSION_FORWARD_COUNT),
        SampleInvocation(sample, MAXIMUM_SESSION_FORWARD_COUNT, "diagnostic-forward"),
    )
    source = source_projection(binding)
    artifact = sample / SOURCE_BINDING_ARTIFACT_PATH
    store.create_once_json(artifact, source)
    declaration = SessionDeclaration(
        "session",
        "forward",
        min(cell.timeout_seconds, MAXIMUM_STANDARD_COMMAND_TIMEOUT_SECONDS),
        MAXIMUM_SESSION_FORWARD_COUNT,
        source,
        file_record(sample, artifact),
        positive_prefix=True,
    )
    with worker.ordinary_session(declaration) as session:
        return collect_forward_diagnostic(
            session, seconds=point.seconds, declared_work_limit=declaration.work_limit
        )
