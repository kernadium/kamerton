"""Run one prepared forward point without writing any publishable measurement artifacts."""

import os
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory

from ..forward_session.time_budget import is_time_budget
from ..jsonio import BenchmarkError, JsonObject, require_integer, require_object, require_string
from ..machine.exclusive_gpu import require_exclusive_gpu_access
from ..measurement.measurement_inputs import retain_route_inputs
from ..measurement.measurement_routes import preflight_route_rocm, prepare_measurement_route
from ..measurement.measurement_work import PreparationContext, StorageContext, preflight_measurement
from ..models import load_plan
from ..storage.queue_authority import machine_lock
from ..storage.store import FileStore
from .diagnostic_session import ForwardDiagnosticPoint, run_ready_route_diagnostic


def diagnose_forward_plan(
    root: Path, plan_path: Path, store: FileStore, seconds: int
) -> JsonObject:
    """Authenticate the selected point; keep its short budget outside the governed plan."""
    require_integer(seconds, 1, 60, "forward diagnostic seconds")
    plan = load_plan(root, plan_path)
    parameters = require_object(plan.measurement_parameters, "forward session parameters")
    if len(plan.cells) != 1 or not is_time_budget(parameters) or plan.report_kind != "correctness":
        raise BenchmarkError("BENCH_DIAGNOSTIC_SCOPE", "expected a single forward correctness plan")
    cell = plan.cells[0]
    if cell.operation != "forward":
        raise BenchmarkError("BENCH_DIAGNOSTIC_SCOPE", "expected forward operation")
    preflight_measurement(root, plan, cell, store)
    preflight_route_rocm(root, cell)
    if require_object(cell.route_binding, "route").get("gpu_device_path") is not None:
        require_exclusive_gpu_access("forward diagnostic")
    lock = Path(require_string(parameters["lock_identity"], "machine lock"))
    with (
        machine_lock(lock),
        TemporaryDirectory(dir=store.root, prefix="forward-") as scratch,
        closing(FileStore(Path(scratch).resolve())) as temporary,
    ):
        bundle = temporary.create_directory(Path("work"))
        storage = StorageContext(temporary, bundle)
        route = prepare_measurement_route(
            root, cell, bundle / "build-logs", measured=True, storage_owner=temporary
        )
        try:
            retain_route_inputs(root, storage, route.binding)
            with route.open_worker(bundle, cell.engine_id) as worker:
                return run_ready_route_diagnostic(
                    root,
                    storage,
                    PreparationContext(worker, parameters),
                    ForwardDiagnosticPoint(cell, route.binding, seconds),
                )
        finally:
            os.close(route.executable_fd)
