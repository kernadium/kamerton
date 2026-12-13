"""The harness hands its tuning store and phase to declared-root engine children only."""

from __future__ import annotations

from pathlib import Path

import pytest
from kamerton_benchmark.jsonio import (
    BenchmarkError,
    JsonObject,
    JsonValue,
    canonical_json_bytes,
    require_object,
)
from kamerton_benchmark.measurement import measurement_routes
from kamerton_benchmark.models import BenchmarkCell
from kamerton_benchmark.publication.same_computation import (
    NO_TUNING_CHOICES,
    PHASE_VARIABLE,
    ROOTS_PATH,
    STORE_VARIABLE,
)

_REPOSITORY_ROOT = Path(__file__).resolve().parents[4]
_ARGV = ("/usr/local/bin/kamerton-engine", "serve")
_DECLARED = {"OMP_NUM_THREADS": "1"}
_BURN_ROCM: JsonObject = {
    "engine_id": "rust_burn",
    "backend_id": "burn_rocm",
    "provider_id": "burn",
    "device_id": "hip_device_0",
    "target_id": "gpu",
}
_CUBECL_HIP: JsonObject = {
    "engine_id": "rust_cubecl",
    "backend_id": "cubecl_hip",
    "provider_id": "project_owned_cubecl",
    "device_id": "hip_device_0",
    "target_id": "gpu",
}
_JAX_GPU: JsonObject = {
    "engine_id": "python_jax",
    "backend_id": "gpu_jax",
    "provider_id": "project_owned_jax",
    "device_id": "hip_gpu0",
    "target_id": "gpu",
}
_TRITON_GPU: JsonObject = {
    "engine_id": "python_triton",
    "backend_id": "gpu_triton",
    "provider_id": "project_owned_triton",
    "device_id": "hip_gpu0",
    "target_id": "gpu",
}
_FLEX_CPU: JsonObject = {
    "engine_id": "rust_burn",
    "backend_id": "burn_flex",
    "provider_id": "burn",
    "device_id": "cpu_host",
    "target_id": "cpu",
}
_ROOT_OF = {"python_triton": "triton-tile-choices"}


def _repository(tmp_path: Path) -> Path:
    """A repository holding only the real roots declaration the launch reads."""
    root = tmp_path / "repository"
    (root / ROOTS_PATH).parent.mkdir(parents=True)
    (root / ROOTS_PATH).write_bytes((_REPOSITORY_ROOT / ROOTS_PATH).read_bytes())
    return root


def _cell(execution: JsonObject) -> BenchmarkCell:
    return BenchmarkCell(
        cell_id="tuning-store-launch",
        engine_id=str(execution["engine_id"]),
        backend_id=str(execution["backend_id"]),
        profile_id="synthetic",
        phase_id="ordinary",
        operation="train",
        requested_execution=execution,
        estimated_memory_bytes=1,
        timeout_seconds=1,
        iteration_batch_size=1,
    )


def _harness(monkeypatch: pytest.MonkeyPatch, store: str | None, phase: str | None) -> None:
    """Set exactly the harness's own tuning variables, as the ./kamerton launcher passes them."""
    for name, value in ((STORE_VARIABLE, store), (PHASE_VARIABLE, phase)):
        if value is None:
            monkeypatch.delenv(name, raising=False)
        else:
            monkeypatch.setenv(name, value)


def _launch(
    tmp_path: Path, execution: JsonObject, declared: dict[str, str] = _DECLARED
) -> tuple[dict[str, str], JsonObject]:
    """A timed launch; none of these wire targets needs the layout route to name its device."""
    launch = measurement_routes.ChildLaunch(dict(declared), _ARGV, None, measured=True)
    return measurement_routes._launch_same_computation(
        _repository(tmp_path), _cell(execution), launch, tmp_path / "logs"
    )


def _record(fields: JsonObject, name: str) -> JsonValue:
    """One part of the launch's same-computation record."""
    return require_object(fields["same_computation"], "same computation")[name]


def _settings(fields: JsonObject) -> JsonObject:
    return require_object(_record(fields, "execution_settings"), "execution settings")


def _recheck_after_last_pair(tmp_path: Path, execution: JsonObject, fields: JsonObject) -> None:
    """Run the real after-last-pair recheck over the parts of a prepared binding it reads."""
    binding: JsonObject = {
        "environment": dict(_DECLARED),
        "argv": list(_ARGV),
        "requested_execution": execution,
        **fields,
    }
    measurement_routes.verify_live_same_computation(
        tmp_path / "repository", binding, tmp_path / "probe"
    )


@pytest.mark.parametrize(
    "execution",
    [
        pytest.param(_TRITON_GPU, id="triton-gpu"),
        pytest.param(_JAX_GPU, id="jax-gpu"),
    ],
)
def test_should_pass_harness_store_and_phase_to_engine_child_when_route_declares_roots(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, execution: JsonObject
) -> None:
    # Given: a harness started with a store and the replay phase, and a declared-root route.
    store = str(tmp_path / "store")
    _harness(monkeypatch, store, "replay")
    # When: the launch prepares the engine child.
    child, fields = _launch(tmp_path, execution)
    # Then: the child receives both, and the same-computation record carries both.
    assert child == {**_DECLARED, STORE_VARIABLE: store, PHASE_VARIABLE: "replay"}
    settings = _settings(fields)
    assert (settings["tuning_store"], settings["tuning_phase"]) == (store, "replay")


@pytest.mark.parametrize(
    "execution",
    [
        pytest.param(_FLEX_CPU, id="flex-cpu"),
        pytest.param(_BURN_ROCM, id="burn-rocm-untuned"),
        pytest.param(_CUBECL_HIP, id="cubecl-hip"),
    ],
)
def test_should_withhold_store_and_phase_when_route_declares_no_roots(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, execution: JsonObject
) -> None:
    # Given: a harness naming a store, and an untuned route that keeps no saved choices.
    _harness(monkeypatch, str(tmp_path / "store"), "replay")
    # When: the launch prepares the engine child.
    child, fields = _launch(tmp_path, execution)
    # Then: the child sees only its declaration, nothing is recorded and no store is created.
    assert child == _DECLARED
    settings = _settings(fields)
    assert (settings["tuning_store"], settings["tuning_phase"]) == (None, None)
    assert _record(fields, "tuning_choices") == NO_TUNING_CHOICES
    assert not (tmp_path / "store").exists()


def test_should_refuse_launch_when_known_mechanism_route_declares_no_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: a store named by the harness, and a known-mechanism route without a declared root.
    _harness(monkeypatch, str(tmp_path / "store"), "replay")
    repo = tmp_path / "repository"
    (repo / ROOTS_PATH).parent.mkdir(parents=True)
    declaration: JsonObject = {
        "schema": "kamerton.tuning-choice-roots/v1",
        "store_variable": STORE_VARIABLE,
        "known_mechanisms": [
            {
                "engine_id": "synthetic_gpu",
                "device_ids": ["hip_device_0"],
                "mechanism": "persistent_autotune",
                "source": "synthetic test fixture",
            }
        ],
        "routes": [],
    }
    (repo / ROOTS_PATH).write_bytes(canonical_json_bytes(declaration))
    undeclared: JsonObject = {
        "engine_id": "synthetic_gpu",
        "backend_id": "synthetic_rocm",
        "provider_id": "synthetic",
        "device_id": "hip_device_0",
        "target_id": "gpu",
    }
    launch = measurement_routes.ChildLaunch(dict(_DECLARED), _ARGV, None, measured=True)
    # When: the route is launched under the harness store.
    # Then: the store does not admit a route whose choices stay undeclared.
    with pytest.raises(BenchmarkError) as caught:
        measurement_routes._launch_same_computation(
            repo, _cell(undeclared), launch, tmp_path / "logs"
        )
    assert caught.value.code == "BENCH_TUNING_CHOICES_UNDECLARED"


@pytest.mark.parametrize(
    "name", [pytest.param(STORE_VARIABLE, id="store"), pytest.param(PHASE_VARIABLE, id="phase")]
)
def test_should_refuse_declaration_when_it_names_a_machine_local_tuning_setting(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str
) -> None:
    # Given: a route declaration carrying a tuning setting the harness owns.
    _harness(monkeypatch, str(tmp_path / "store"), "replay")
    declared = {**_DECLARED, name: str(tmp_path / "declared")}
    # When: the route is launched.
    # Then: the launch refuses it instead of choosing between two values.
    with pytest.raises(BenchmarkError) as caught:
        _launch(tmp_path, _TRITON_GPU, declared)
    assert caught.value.code == "BENCH_ROUTE_ENVIRONMENT"


@pytest.mark.parametrize(
    "store",
    [
        pytest.param(None, id="unset"),
        pytest.param("relative/store", id="relative"),
        pytest.param("{tmp}/elsewhere/../store", id="climbing"),
        pytest.param("{tmp}/alias/store", id="symlink-ancestor"),
    ],
)
def test_should_refuse_store_before_creating_any_root_when_store_is_unsafe(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, store: str | None
) -> None:
    # Given: an unusable store; the alias redirects into a directory that must stay untouched.
    target = tmp_path / "target"
    target.mkdir()
    (tmp_path / "alias").symlink_to(target, target_is_directory=True)
    _harness(monkeypatch, None if store is None else store.format(tmp=tmp_path), "replay")
    # When: the launch prepares a declared-root route.
    with pytest.raises(BenchmarkError) as caught:
        _launch(tmp_path, _TRITON_GPU)
    # Then: it refuses the store and created nothing through it.
    assert caught.value.code == "BENCH_TUNING_CHOICES_ROOT"
    assert list(target.iterdir()) == []


def test_should_fingerprint_cold_store_identically_when_launch_only_creates_the_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: a store that does not exist yet, prepared by the harness before Triton GPU starts.
    store = tmp_path / "store"
    _harness(monkeypatch, str(store), None)
    _child, fields = _launch(tmp_path, _TRITON_GPU)
    root = store / _ROOT_OF[str(_TRITON_GPU["engine_id"])]
    # When: the engine only creates its root and removes a probe file.
    root.mkdir(exist_ok=True)
    (root / ".kamerton-write-probe-1").write_bytes(b"")
    (root / ".kamerton-write-probe-1").unlink()
    # Then: the root was fingerprinted present and empty, and the recheck finds it unchanged.
    manifest = require_object(_record(fields, "tuning_choices"), "tuning choices")["roots"]
    assert manifest == [{"root": root.name, "status": "present", "files": []}]
    _recheck_after_last_pair(tmp_path, _TRITON_GPU, fields)


def test_should_refuse_live_recheck_when_a_triton_choice_file_changes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: a launch over a warm Triton GPU store.
    root = tmp_path / "store" / "triton-tile-choices"
    root.mkdir(parents=True)
    (root / "machine.json").write_bytes(b'{"choices":{"k":{"block_rows":32}}}')
    _harness(monkeypatch, str(tmp_path / "store"), None)
    _child, fields = _launch(tmp_path, _TRITON_GPU)
    # When: the run writes a new choice into the saved tile-choice file.
    (root / "machine.json").write_bytes(b'{"choices":{"k":{"block_rows":64}}}')
    # Then: the after-last-pair recheck refuses the run.
    with pytest.raises(BenchmarkError) as caught:
        _recheck_after_last_pair(tmp_path, _TRITON_GPU, fields)
    assert caught.value.code == "BENCH_TUNING_CHOICES_CHANGED"


@pytest.mark.parametrize(
    "phase", [pytest.param(None, id="phase-unset"), pytest.param("tuning", id="phase-tuning")]
)
def test_should_refuse_xla_gpu_launch_when_harness_phase_is_not_replay(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, phase: str | None
) -> None:
    # Given: a harness with a store but without the replay phase, and the JAX GPU route.
    _harness(monkeypatch, str(tmp_path / "store"), phase)
    # When: a timed XLA run is launched.
    # Then: it is refused before anything is fingerprinted.
    with pytest.raises(BenchmarkError, match="timed XLA runs require replay"):
        _launch(tmp_path, _JAX_GPU)
    assert not (tmp_path / "store").exists()


def test_should_admit_triton_gpu_launch_when_harness_phase_is_unset(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: a harness with a store and no phase; Triton does not read KAMERTON_TUNING_PHASE.
    _harness(monkeypatch, str(tmp_path / "store"), None)
    # When: the launch prepares the Triton GPU route.
    child, fields = _launch(tmp_path, _TRITON_GPU)
    # Then: it proceeds, recording the absent phase rather than a label Triton would ignore.
    assert PHASE_VARIABLE not in child
    assert _settings(fields)["tuning_phase"] is None
