"""Current family layouts select physical devices without changing wire execution identities."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest
from kamerton_benchmark.jsonio import (
    BenchmarkError,
    JsonObject,
    JsonValue,
    canonical_json_bytes,
    load_json,
    require_array,
    require_object,
    require_string,
)
from kamerton_benchmark.machine import measurement_fitness
from kamerton_benchmark.machine.exclusive_gpu import exclusive_gpu_lease
from kamerton_benchmark.machine.measurement_fitness import observe_fitness, physical_target
from kamerton_benchmark.measurement.measurement_routes import (
    _layout_row,
    _route_identity,
    validate_gpu_path,
)
from kamerton_benchmark.models import BenchmarkCell

_ROOT = Path(__file__).resolve().parents[4]
_FAKE_BUSY_PERCENT = 7
_FAKE_KFD_CLIENT_COUNT = 2


@pytest.mark.parametrize(
    "engine_id", [pytest.param("cpp_hip", id="hip"), pytest.param("cpp_kokkos", id="kokkos")]
)
def test_should_preserve_scalar_mechanisms_when_cpp_layout_has_no_mode(
    engine_id: str,
) -> None:
    # Given: the ordinary tracked family metadata, not a hardware observation.
    layout = load_json(_ROOT / "spec/cpp-package-layout.json", "C++ layout")
    engine = next(
        require_object(value, "engine")
        for value in require_array(layout["engines"], "engines")
        if require_object(value, "engine")["engine_id"] == engine_id
    )
    # When: active numeric configuration identities are read from their route rows.
    configurations = {
        require_string(value, "configuration_id")
        for route in require_array(engine["routes"], "routes")
        for value in require_array(require_object(route, "route")["configuration_ids"], "ids")
    }
    # Then: only mode-less IDs remain; cpp_hip declares its single BF16 route and
    # cpp_kokkos keeps both FP32 and BF16 scalar mechanism evidence.
    expected_configurations = (
        {"cpp_hip_rocm_gfx1151_bf16"}
        if engine_id == "cpp_hip"
        else {f"{engine_id}_rocm_gfx1151_fp32", f"{engine_id}_rocm_gfx1151_bf16"}
    )
    assert configurations == expected_configurations
    if engine_id == "cpp_kokkos":
        rows = [
            require_object(value, "predicate")
            for value in require_array(engine["capability_predicate_registrations"], "predicates")
        ]
        availability = [row for row in rows if row["predicate_kind"] == "route_available"]
        assert {row["predicate_id"] for row in availability} == {
            "cpp_kokkos_kokkos_hip_fp32_route_available",
            "cpp_kokkos_kokkos_hip_bf16_route_available",
        }
        assert any(
            row["predicate_kind"] == "execution_environment_strict_scalar_semantics" for row in rows
        )


def layout_cell(engine_id: str, backend: str, device: str) -> tuple[JsonObject, BenchmarkCell]:
    """Read the current tracked route; this fixture neither executes nor qualifies that engine."""
    family = engine_id.split("_", 1)[0]
    layout = load_json(_ROOT / f"spec/{family}-package-layout.json", "actual family layout")
    engine = next(
        require_object(value, "engine")
        for value in require_array(layout["engines"], "engines")
        if require_object(value, "engine")["engine_id"] == engine_id
    )
    route = next(
        require_object(value, "route")
        for value in require_array(engine["routes"], "routes")
        if require_object(value, "route")["backend_id"] == backend
        and require_object(value, "route")["device_id"] == device
    )
    execution: JsonObject = {
        "engine_id": engine_id,
        "target_id": "native",
        **{name: route[name] for name in ("backend_id", "provider_id", "device_id")},
        "configuration_id": require_array(route["configuration_ids"], "configurations")[0]
        if route["configuration_ids"]
        else "not-admitted",
    }
    return engine, BenchmarkCell(
        cell_id="layout-control",
        engine_id=engine_id,
        backend_id=backend,
        profile_id="diagnostic",
        phase_id="ordinary",
        operation="train",
        requested_execution=execution,
        estimated_memory_bytes=1,
        timeout_seconds=1,
        iteration_batch_size=1,
    )


@pytest.mark.parametrize(
    "engine,backend,device,target",
    [
        pytest.param("julia", "cpu_blas", "cpu", "cpu", id="openblas-cpu"),
        pytest.param("julia", "reactant_xla", "gfx1151", "gpu", id="reactant-gpu"),
        pytest.param("julia", "reactant_xla", "cpu", "cpu", id="reactant-cpu"),
    ],
)
def test_should_preserve_native_wire_target_when_implemented_julia_layout_is_projected(
    engine: str,
    backend: str,
    device: str,
    target: str,
) -> None:
    # Given: an exact current implemented route with the producer's native wire vocabulary.
    row, cell = layout_cell(engine, backend, device)
    # When: admission selects the authenticated physical route and its observation boundary.
    route = _route_identity(row, cell)
    observed = physical_target(cell.requested_execution, route)
    validate_gpu_path(
        cell.requested_execution,
        "/sys/class/drm/card0/device" if target == "gpu" else None,
        route=route,
    )
    # Then: only its declared scheme supplies cpu/gpu; the wire request remains byte-equal.
    assert observed == target
    assert cell.requested_execution["target_id"] == "native"


@pytest.mark.parametrize(
    "fault",
    [
        pytest.param("provider", id="wrong-provider"),
        pytest.param("device", id="wrong-device"),
        pytest.param("scheme", id="unknown-scheme"),
        pytest.param("status", id="not-implemented"),
        pytest.param("layout-target", id="contradictory-layout-target"),
    ],
)
def test_should_refuse_native_projection_when_selected_julia_route_is_not_bound(
    fault: str,
) -> None:
    # Given: the current Reactant ROCm row with one deliberately inconsistent physical identity.
    row, cell = layout_cell("julia", "reactant_xla", "gfx1151")
    route = _route_identity(row, cell).copy()
    field, value = {
        "provider": ("provider_id", "other-provider"),
        "device": ("device_id", "other-device"),
        "scheme": ("target_identity_scheme", "unknown-native"),
        "status": ("status", "not_started"),
        "layout-target": ("target_id", "cpu"),
    }[fault]
    route[field] = value
    # When: physical admission is evaluated without execution or an invented native=cpu default.
    with pytest.raises(BenchmarkError) as failure:
        physical_target(cell.requested_execution, route)
    # Then: changed or unimplemented identities are refused, not silently projected.
    assert failure.value.code == "BENCH_ROUTE_IDENTITY"


def test_should_refuse_unimplemented_cpu_when_reactant_native_route_is_requested() -> None:
    # Given: the actual Reactant CPU layout route returned to not_started, the state it had
    # before the CPU route was implemented, with every other field unchanged.
    row, cell = layout_cell("julia", "reactant_xla", "cpu")
    routes: list[JsonValue] = []
    for value in require_array(row["routes"], "routes"):
        route = require_object(value, "route").copy()
        if route["backend_id"] == "reactant_xla" and route["device_id"] == "cpu":
            route["status"] = "not_started"
        routes.append(route)
    # When: the same actual-layout selector attempts native physical admission.
    with pytest.raises(BenchmarkError) as failure:
        _route_identity({**row, "routes": routes}, cell)
    # Then: public CPU admission cannot be activated by a harness projection.
    assert failure.value.code == "BENCH_ROUTE_IDENTITY"


@pytest.mark.parametrize(
    "field",
    [
        pytest.param("target_id", id="missing-target"),
        pytest.param("status", id="missing-status"),
        pytest.param("backend_id", id="missing-backend"),
        pytest.param("provider_id", id="missing-provider"),
        pytest.param("device_id", id="missing-device"),
        pytest.param("target_identity_scheme", id="missing-scheme"),
    ],
)
def test_should_refuse_native_projection_when_required_route_field_is_missing(field: str) -> None:
    # Given: a current implemented Julia GPU layout with a required binding field removed.
    row, cell = layout_cell("julia", "reactant_xla", "gfx1151")
    route = _route_identity(row, cell).copy()
    del route[field]
    # When: native physical classification attempts to use this incomplete identity.
    with pytest.raises(BenchmarkError) as failure:
        physical_target(cell.requested_execution, route)
    # Then: the original required native binding is not weakened by sparse Rust layouts.
    assert failure.value.code == "BENCH_ROUTE_IDENTITY"


def test_should_keep_gpu_observations_when_native_julia_selects_gpu_layout(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: fake sysfs sensor bytes and a current GPU layout; no hardware fitness claim.
    row, cell = layout_cell("julia", "reactant_xla", "gfx1151")
    device = tmp_path / "sys/devices/gpu"
    device.mkdir(parents=True)
    (device / "gpu_busy_percent").write_text("7", encoding="ascii")
    monkeypatch.setattr(measurement_fitness, "observe_held_lock", lambda _lock: {"valid": False})
    # When: the existing machine fitness observation selects the same physical route as admission.
    gpu_lock = tmp_path / "gpu.lock"
    gpu_lock.touch()
    with exclusive_gpu_lease("admission-native-gpu", lock_path=gpu_lock):
        boundary = observe_fitness(
            cell.requested_execution,
            {"route": _route_identity(row, cell), "gpu_device_path": str(device)},
            {},
            sys_root=tmp_path / "sys",
            proc_root=tmp_path / "proc",
        )
    # Then: native does not drop mandatory GPU sensors or rewrite the requested execution.
    gpu = require_object(boundary["gpu"], "GPU boundary")
    assert gpu["applicable"] is True
    assert require_object(gpu["busy_percent"], "busy")["value"] == _FAKE_BUSY_PERCENT
    assert cell.requested_execution["target_id"] == "native"


@pytest.mark.parametrize(
    "engine,backend,provider,device,physical",
    [
        pytest.param(
            "rust_burn", "burn_rocm", "burn", "hip_device_0", ("hip", "gpu"), id="burn-hip"
        ),
        pytest.param(
            "rust_cubecl",
            "cubecl_hip",
            "project_owned_cubecl",
            "hip_device_0",
            ("hip", "gpu"),
            id="cubecl-hip",
        ),
        pytest.param("cpp_hip", "rocm_hip", "hipblaslt", "gfx1151", ("gpu", "gpu"), id="hip-gpu"),
        pytest.param("rust_burn", "burn_flex", "burn", "cpu_host", ("cpu", "cpu"), id="burn-cpu"),
        pytest.param(
            "python_jax", "gpu_jax", "project_owned_jax", "hip_gpu0", ("gpu", "gpu"), id="jax-gpu"
        ),
        pytest.param(
            "python_jax", "cpu_jax", "project_owned_jax", "cpu", ("cpu", "cpu"), id="jax-cpu"
        ),
        pytest.param(
            "python_iree", "rocm_hip", "iree_hip", "hip_gpu0", ("gpu", "gpu"), id="iree-gpu"
        ),
        pytest.param(
            "python_iree", "llvm_cpu", "iree_local_task", "cpu", ("cpu", "cpu"), id="iree-cpu"
        ),
    ],
)
def test_should_classify_current_wire_targets_when_authenticated_family_is_selected(
    engine: str, backend: str, provider: str, device: str, physical: tuple[str, str]
) -> None:
    # Given: current declared execution vocabulary and the tracked family layout, not an engine run.
    wire, target = physical
    _row, base = layout_cell("julia", "cpu_blas", "cpu")
    execution: JsonObject = {
        "engine_id": engine,
        "backend_id": backend,
        "provider_id": provider,
        "device_id": device,
        "target_id": wire,
        "configuration_id": "cpp_hip_rocm_gfx1151_bf16"
        if engine == "cpp_hip"
        else "layout-control",
    }
    cell = replace(base, engine_id=engine, backend_id=backend, requested_execution=execution)
    row, _identity = _layout_row(_ROOT, cell)
    # When: one classifier drives both layout admission and explicit GPU path selection.
    route = _route_identity(row, cell)
    observed = physical_target(execution, route)
    validate_gpu_path(
        execution, "/sys/class/drm/card0/device" if target == "gpu" else None, route=route
    )
    # Then: hip is physically GPU, cpu is physically CPU, and neither wire spelling is rewritten.
    assert observed == target
    assert execution["target_id"] == wire


@pytest.mark.parametrize(
    "wire,route,path",
    [
        pytest.param("unknown", {}, None, id="unknown-without-path"),
        pytest.param("unknown", {}, "/sys/class/drm/card0/device", id="unknown-with-path"),
        pytest.param(
            "hip", {"target_id": "cpu"}, "/sys/class/drm/card0/device", id="hip-cpu-layout"
        ),
        pytest.param(
            "hip",
            {"target_identity_scheme": "julia_machine_cpu_tuple"},
            "/sys/class/drm/card0/device",
            id="hip-cpu-scheme",
        ),
        pytest.param(
            "hip",
            {"provider_id": "other"},
            "/sys/class/drm/card0/device",
            id="hip-foreign-provider",
        ),
        pytest.param("cpu", {}, "/sys/class/drm/card0/device", id="cpu-with-gpu-path"),
        pytest.param("gpu", {}, None, id="gpu-without-path"),
        pytest.param("cpu", {"target_identity_scheme": ""}, None, id="cpu-empty-scheme"),
        pytest.param(
            "cpu",
            {"target_identity_scheme": "jax_compute_capability"},
            None,
            id="cpu-with-jax-gpu-scheme",
        ),
        pytest.param(
            "gpu",
            {"target_identity_scheme": "jax_cpu_device_tuple"},
            "/sys/class/drm/card0/device",
            id="gpu-with-jax-cpu-scheme",
        ),
        pytest.param(
            "cpu",
            {"target_identity_scheme": "jax_cpu_device_tuple"},
            "/sys/class/drm/card0/device",
            id="jax-cpu-with-gpu-path",
        ),
        pytest.param(
            "cpu",
            {"target_identity_scheme": "iree_hal_device_tuple"},
            None,
            id="cpu-with-iree-gpu-scheme",
        ),
        pytest.param(
            "gpu",
            {"target_identity_scheme": "iree_local_task_device_tuple"},
            "/sys/class/drm/card0/device",
            id="gpu-with-iree-local-task-scheme",
        ),
    ],
)
def test_should_refuse_physical_projection_when_target_or_route_is_inconsistent(
    wire: str, route: JsonObject, path: str | None
) -> None:
    # Given: an unknown or contradictory target without any observed engine execution.
    execution: JsonObject = {"target_id": wire, "provider_id": "burn"}
    # When: the same admission guard attempts to select physical observation inputs.
    with pytest.raises(BenchmarkError):
        validate_gpu_path(execution, path, route=route)
    # Then: no unknown-to-CPU fallback or omitted GPU telemetry can pass admission.
    assert execution["target_id"] == wire


@pytest.mark.parametrize("wire", [pytest.param("hip", id="hip"), pytest.param("gpu", id="gpu")])
def test_should_keep_gpu_sensors_when_non_native_wire_target_selects_gpu(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, wire: str
) -> None:
    # Given: synthetic sysfs bytes; this observes the selected sensors, not hardware fitness.
    device = tmp_path / "sys/devices/gpu"
    device.mkdir(parents=True)
    (device / "gpu_busy_percent").write_text("7", encoding="ascii")
    monkeypatch.setattr(measurement_fitness, "observe_held_lock", lambda _lock: {"valid": False})
    monkeypatch.setattr(
        measurement_fitness,
        "observe_kfd_clients",
        lambda _root: {"status": "observed", "value": _FAKE_KFD_CLIENT_COUNT},
    )
    execution: JsonObject = {"target_id": wire}
    # When: fitness uses the exact same physical classifier as GPU path admission.
    gpu_lock = tmp_path / "gpu.lock"
    gpu_lock.touch()
    with exclusive_gpu_lease("admission-wire-gpu", lock_path=gpu_lock):
        boundary = observe_fitness(
            execution,
            {"route": {}, "gpu_device_path": str(device)},
            {},
            sys_root=tmp_path / "sys",
            proc_root=tmp_path / "proc",
        )
    # Then: both admitted GPU spellings preserve GPU sensors and competing KFD clients.
    gpu = require_object(boundary["gpu"], "GPU boundary")
    assert gpu["applicable"] is True
    assert require_object(gpu["busy_percent"], "busy")["value"] == _FAKE_BUSY_PERCENT
    assert (
        require_object(gpu["competing_accelerator_processes"], "KFD")["value"]
        == _FAKE_KFD_CLIENT_COUNT
    )


def test_should_resolve_actual_mojo_layout_when_registered_family_is_selected() -> None:
    # Given: a cell selecting the actual Mojo family, without any build or runtime observation.
    _row, julia = layout_cell("julia", "cpu_blas", "cpu")
    cell = replace(julia, engine_id="mojo")
    # When: the existing family layout locator resolves its current registry row.
    row, identity = _layout_row(_ROOT, cell)
    # Then: Mojo uses its own authenticated layout rather than an unsupported-family fallback.
    assert row["engine_id"] == "mojo"
    assert identity["path"] == "spec/mojo-package-layout.json"


@pytest.mark.parametrize(
    "row_count", [pytest.param(0, id="missing"), pytest.param(2, id="ambiguous")]
)
def test_should_refuse_layout_when_exact_engine_row_is_missing_or_ambiguous(
    tmp_path: Path, row_count: int
) -> None:
    # Given: an isolated current-family layout with zero or two copies of the requested row.
    row, cell = layout_cell("julia", "cpu_blas", "cpu")
    directory = tmp_path / "spec"
    directory.mkdir()
    (directory / "julia-package-layout.json").write_bytes(
        canonical_json_bytes({"engines": [row] * row_count})
    )
    # When: the existing exact locator selects the declared engine.
    with pytest.raises(BenchmarkError) as failure:
        _layout_row(tmp_path, cell)
    # Then: absent and duplicate declarations cannot silently select another row.
    assert failure.value.code == "BENCH_ENGINE_LAYOUT"
