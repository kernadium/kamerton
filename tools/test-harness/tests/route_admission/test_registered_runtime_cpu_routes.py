"""Shipping-probe route admission, for CPU BLAS and Reactant GPU; synthetic only."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest
from benchmark_registered_runtime_support import registered_repository, retained_binding
from kamerton_benchmark.jsonio import (
    BenchmarkError,
    JsonObject,
    JsonValue,
    require_object,
)
from kamerton_benchmark.runtime.interpreted_runtime import query_runtime_identity
from kamerton_benchmark.runtime.registered_runtime import (
    RegisteredLauncher,
    ShippingRoute,
    _verify_shipping_build,
    require_blas_launch_pin,
    require_registered_probe,
)
from kamerton_benchmark.runtime.registered_runtime_probe import verify_registered_probe
from kamerton_benchmark.runtime.runtime_identity import RuntimeQuery
from measurement.test_benchmark_measurement_build import located_source_git as source_git_fixture
from registered_runtimes.registered_runtime_gpu_support import (
    probe_replay_binding,
)

registered_source_git = source_git_fixture
_REACTANT_CPU_PROVIDER = "reactant_project_owned_cpu_optimizer"
_REACTANT_GPU_PROVIDER = "reactant_project_owned_optimizer"


def _probe_query(
    *,
    engine: str,
    backend: str,
    provider: JsonValue,
    device: str,
    target: str = "native",
) -> RuntimeQuery:
    """A route selection only; nothing is launched, built or observed."""
    execution: JsonObject = {
        "engine_id": engine,
        "backend_id": backend,
        "provider_id": provider,
        "device_id": device,
        "target_id": target,
    }
    return RuntimeQuery(
        Path("/synthetic/repository"),
        Path("/synthetic/repository/launcher"),
        engine,
        {},
        execution=execution,
    )


@pytest.mark.parametrize(
    "query",
    [
        pytest.param(
            _probe_query(
                engine="julia",
                backend="reactant_xla",
                provider=_REACTANT_GPU_PROVIDER,
                device="gfx1151",
            ),
            id="reactant-gpu",
        ),
        pytest.param(
            _probe_query(
                engine="julia",
                backend="reactant_xla",
                provider=_REACTANT_CPU_PROVIDER,
                device="cpu",
            ),
            id="reactant-cpu",
        ),
        pytest.param(
            _probe_query(
                engine="julia",
                backend="cpu_blas",
                provider="julia_project_owned_blas",
                device="cpu",
            ),
            id="eager-cpu",
        ),
    ],
)
def test_should_admit_the_shipping_route_when_provider_matches_its_device(
    query: RuntimeQuery,
) -> None:
    # Given: one registered shipping route with its own provider on its own device class.
    execution = dict(query.execution or {})
    # When: the shipping-probe route gate selects it.
    require_registered_probe(query)
    # Then: the route is admitted unchanged.
    assert query.execution == execution


@pytest.mark.parametrize(
    "query",
    [
        pytest.param(
            _probe_query(
                engine="julia",
                backend="unknown_backend_a",
                provider="unknown_provider_a",
                device="gfx1151",
            ),
            id="unknown-gpu-backend",
        ),
        pytest.param(
            _probe_query(
                engine="julia",
                backend="reactant_xla",
                provider=_REACTANT_GPU_PROVIDER,
                device="cpu",
            ),
            id="reactant-gpu-provider-on-cpu",
        ),
        pytest.param(
            _probe_query(
                engine="julia",
                backend="reactant_xla",
                provider=_REACTANT_CPU_PROVIDER,
                device="gfx1151",
            ),
            id="reactant-cpu-provider-on-gpu",
        ),
        pytest.param(
            _probe_query(
                engine="julia",
                backend="reactant_xla",
                provider=_REACTANT_GPU_PROVIDER,
                device="gfx1151",
                target="cpu",
            ),
            id="reactant-gpu-non-native-target",
        ),
        pytest.param(
            replace(
                _probe_query(
                    engine="julia",
                    backend="reactant_xla",
                    provider=_REACTANT_GPU_PROVIDER,
                    device="gfx1151",
                ),
                engine_id="different_engine",
            ),
            id="execution-for-another-engine",
        ),
        pytest.param(
            _probe_query(
                engine="julia",
                backend="cpu_blas",
                provider="julia_project_owned_blas",
                device="gfx1151",
            ),
            id="eager-cpu-provider-on-gpu",
        ),
    ],
)
def test_should_refuse_the_route_when_provider_device_target_or_engine_differs(
    query: RuntimeQuery,
) -> None:
    # Given: a route that changes one identity away from every registered shipping route.
    execution = dict(query.execution or {})
    # When: the shipping-probe route gate selects it.
    with pytest.raises(BenchmarkError) as failure:
        require_registered_probe(query)
    # Then: the route is refused before any launch, with the existing route reason.
    assert (failure.value.code, str(failure.value)) == (
        "BENCH_RUNTIME_IDENTITY",
        "requested Julia runtime route is not admitted",
    )
    assert query.execution == execution


def test_should_refuse_the_route_with_a_typed_error_when_its_provider_is_not_a_string() -> None:
    # Given: the Reactant CPU route whose provider is a JSON list instead of a string.
    query = _probe_query(
        engine="julia",
        backend="reactant_xla",
        provider=[_REACTANT_CPU_PROVIDER],
        device="cpu",
    )
    # When: the shipping-probe route gate reads the provider.
    with pytest.raises(BenchmarkError) as failure:
        require_registered_probe(query)
    # Then: the malformed request is a typed schema refusal, never an unhashable TypeError.
    assert (failure.value.code, str(failure.value)) == (
        "BENCH_SCHEMA_TYPE",
        "registered provider must be a nonempty string",
    )


def test_should_replay_host_evidence_when_observing_the_cpu_blas_route(
    tmp_path: Path, registered_source_git: None
) -> None:
    # Given: a registered CPU BLAS route with source custody.
    del registered_source_git
    query, _cell, producer, identity = registered_repository(tmp_path)
    directory = query.root / "build/public-cpu-probe"
    # When: init, forward and capabilities run through the shipping launcher and are replayed.
    observed = query_runtime_identity(replace(query, log_directory=directory))
    replay = probe_replay_binding(query, identity, producer)
    verify_registered_probe(directory, replay, identity, authenticate_live_files=True)
    # Then: the CPU route is observed with host capabilities only, and its receipts replay.
    assert observed == identity


@pytest.mark.parametrize(
    ("route", "environment", "refused"),
    (
        pytest.param(
            ShippingRoute("julia", "cpu_blas", "julia_project_owned_blas", True),
            {},
            False,
            id="eager-cpu-sets-its-own",
        ),
        pytest.param(
            ShippingRoute("julia", "reactant_xla", _REACTANT_GPU_PROVIDER, False),
            {},
            True,
            id="gpu-unpinned",
        ),
        pytest.param(
            ShippingRoute("julia", "reactant_xla", _REACTANT_GPU_PROVIDER, False),
            {"OPENBLAS_NUM_THREADS": "2"},
            True,
            id="reactant-gpu-two-threads",
        ),
        pytest.param(
            ShippingRoute("julia", "reactant_xla", _REACTANT_GPU_PROVIDER, False),
            {"OPENBLAS_NUM_THREADS": "1"},
            False,
            id="reactant-gpu-pinned",
        ),
    ),
)
def test_should_pin_one_blas_thread_when_a_route_does_not_set_its_own(
    route: ShippingRoute, environment: dict[str, str], refused: bool
) -> None:
    # Given: one shipping route and its launch environment.
    # When: the probe or a timed binding checks the route's BLAS launch setting.
    # Then: only the eager CPU route, which sets and reports its own threads, omits the pin.
    if refused:
        with pytest.raises(BenchmarkError, match="requires OPENBLAS_NUM_THREADS=1"):
            require_blas_launch_pin(route, environment)
    else:
        require_blas_launch_pin(route, environment)


def test_should_refuse_a_timed_gpu_binding_when_its_launch_lacks_the_blas_pin(
    tmp_path: Path, registered_source_git: None
) -> None:
    del registered_source_git
    # Given: a complete synthetic timed binding moved onto the Reactant GPU route, unpinned
    # even when this process inherits a BLAS pin.
    query, cell, _producer, identity = registered_repository(tmp_path)
    binding = retained_binding(query, cell, identity)
    binding["requested_execution"] = {
        **require_object(binding["requested_execution"], "execution"),
        "backend_id": "reactant_xla",
        "provider_id": _REACTANT_GPU_PROVIDER,
        "device_id": "gfx1151",
    }
    binding["environment"] = {
        name: value
        for name, value in require_object(binding["environment"], "environment").items()
        if name != "OPENBLAS_NUM_THREADS"
    }
    definition = RegisteredLauncher.read(query.root, "julia")
    # When: the timed binding's shipping build is verified.
    with pytest.raises(BenchmarkError, match="requires OPENBLAS_NUM_THREADS=1") as failure:
        _verify_shipping_build(binding, definition, require_object(identity["launcher"], "l"))
    # Then: a GPU route's timed launch keeps the single-thread pin it declares.
    assert failure.value.code == "BENCH_RUNTIME_IDENTITY"
