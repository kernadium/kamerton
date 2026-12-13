"""A timed run must match its checked run exactly."""

from __future__ import annotations

from pathlib import Path

import pytest
from kamerton_benchmark.jsonio import BenchmarkError, JsonObject, canonical_json_bytes, sha256_bytes
from kamerton_benchmark.measurement import measurement_routes
from kamerton_benchmark.publication.same_computation import (
    NO_TUNING_CHOICES,
    ROOTS_PATH,
    STORE_VARIABLE,
    child_affinity,
    declared_tuning_roots,
    require_same_computation,
    same_computation,
    tuning_choices,
    verify_same_computation,
)

_REPOSITORY_ROOT = Path(__file__).resolve().parents[4]
_TRITON: JsonObject = {
    "engine_id": "python_triton",
    "backend_id": "gpu_triton",
    "provider_id": "project_owned_triton",
    "device_id": "hip_gpu0",
}
_ARGV = ["fixture/bin/engine", "--threads=1", "serve"]


def _fields(environment: dict[str, str], cpus: list[int], roots: list[str]) -> JsonObject:
    return same_computation(environment, _ARGV, cpus, None, roots)


def _store(tmp_path: Path, payload: bytes) -> dict[str, str]:
    choices = tmp_path / "store/triton-tile-choices"
    choices.mkdir(parents=True, exist_ok=True)
    (choices / "machine.json").write_bytes(payload)
    return {STORE_VARIABLE: str(tmp_path / "store"), "OMP_NUM_THREADS": "1"}


def test_should_refuse_unknown_settings_version_even_when_its_digest_matches() -> None:
    # Given: an ordinary record with a valid version and digest.
    record = _fields({}, [16], [])
    settings = record["execution_settings"]
    assert isinstance(settings, dict) and settings["schema"] == "kamerton.execution-settings/v1"
    verify_same_computation(record)
    # When: another format is presented with a matching digest for its actual bytes.
    settings["schema"] = "kamerton.execution-settings/v2"
    record["execution_settings_sha256"] = sha256_bytes(canonical_json_bytes(settings))
    # Then: the version itself disqualifies the record.
    with pytest.raises(BenchmarkError, match="execution settings schema differs"):
        verify_same_computation(record)


@pytest.mark.parametrize(
    ("checked", "timed"),
    [
        pytest.param(
            ({"OMP_NUM_THREADS": "1"}, [16]), ({"OMP_NUM_THREADS": "32"}, [16]), id="omp-threads"
        ),
        pytest.param(
            ({"KMP_AFFINITY": "disabled"}, [16]),
            ({}, [16]),
            id="kmp-affinity",
        ),
        pytest.param(({}, list(range(16, 32))), ({}, list(range(32))), id="affinity-set"),
        pytest.param(
            ({"OPENBLAS_CORETYPE": "Haswell"}, [16]),
            ({"OPENBLAS_CORETYPE": "Zen"}, [16]),
            id="openblas-coretype",
        ),
        pytest.param(
            ({"KAMERTON_TUNING_PHASE": "tuning"}, [16]),
            ({"KAMERTON_TUNING_PHASE": "replay"}, [16]),
            id="tuning-versus-replay",
        ),
    ],
)
def test_should_refuse_timed_run_when_execution_settings_differ(
    checked: tuple[dict[str, str], list[int]], timed: tuple[dict[str, str], list[int]]
) -> None:
    # Given: a checked run and a timed run that differ only in one thread control.
    checked_fields = _fields(checked[0], checked[1], [])
    timed_fields = _fields(timed[0], timed[1], [])
    # When: the two runs are compared.
    # Then: the binding comparison refuses the difference.
    with pytest.raises(BenchmarkError) as caught:
        require_same_computation(checked_fields, timed_fields)
    assert caught.value.code == "BENCH_BASELINE_BINDING"


def test_should_refuse_timed_run_when_one_saved_choice_byte_differs(tmp_path: Path) -> None:
    # Given: the same store's declared root holding choices that differ in one byte.
    checked = _fields(_store(tmp_path, b'{"tile":64}'), [16], ["triton-tile-choices"])
    timed = _fields(_store(tmp_path, b'{"tile":65}'), [16], ["triton-tile-choices"])
    # When: the two runs are compared.
    # Then: the tuning-choice digest differs and the timed run is refused.
    assert checked["execution_settings_sha256"] == timed["execution_settings_sha256"]
    with pytest.raises(BenchmarkError, match="tuning_choices_sha256 differs"):
        require_same_computation(checked, timed)


def test_should_accept_none_only_when_compared_against_none(tmp_path: Path) -> None:
    # Given: two routes without roots, and one with a declared but empty root.
    environment = {STORE_VARIABLE: str(tmp_path / "store")}
    (tmp_path / "store/jax-autotune").mkdir(parents=True)
    # When: the manifests are computed.
    none_fields = _fields(environment, [16], [])
    empty_fields = _fields(environment, [16], ["jax-autotune"])
    # Then: none matches none, and never a declared root, even an empty one.
    assert tuning_choices([], environment) == NO_TUNING_CHOICES
    require_same_computation(none_fields, _fields(environment, [16], []))
    with pytest.raises(BenchmarkError, match="tuning_choices_sha256 differs"):
        require_same_computation(none_fields, empty_fields)


def test_should_refuse_run_when_choices_file_is_rewritten_mid_run(tmp_path: Path) -> None:
    # Given: a timed-run binding computed at launch over the declared Triton root.
    (tmp_path / ROOTS_PATH).parent.mkdir(parents=True)
    (tmp_path / ROOTS_PATH).write_bytes((_REPOSITORY_ROOT / ROOTS_PATH).read_bytes())
    environment = _store(tmp_path, b'{"tile":64}')
    roots = declared_tuning_roots(tmp_path, _TRITON)
    computation = same_computation(environment, _ARGV, child_affinity(), None, roots)
    binding: JsonObject = {
        # The store is recorded in the settings, never part of the declared environment.
        "environment": {"OMP_NUM_THREADS": "1"},
        "argv": list(_ARGV),
        "requested_execution": _TRITON,
        "same_computation": computation,
        "execution_settings_sha256": computation["execution_settings_sha256"],
        "tuning_choices_sha256": computation["tuning_choices_sha256"],
    }
    # When: the engine rewrites its choices file before the last pair finishes.
    _store(tmp_path, b'{"tile":128}')
    # Then: the after-last-pair recomputation refuses the run.
    with pytest.raises(BenchmarkError) as caught:
        measurement_routes.verify_live_same_computation(tmp_path, binding, tmp_path / "probe")
    assert caught.value.code == "BENCH_TUNING_CHOICES_CHANGED"


@pytest.mark.parametrize(
    ("environment", "argv", "roots", "code"),
    [
        pytest.param({}, _ARGV, ["triton-tile-choices"], "BENCH_TUNING_CHOICES_ROOT", id="unset"),
        pytest.param(
            {STORE_VARIABLE: "relative/store"},
            _ARGV,
            ["triton-tile-choices"],
            "BENCH_TUNING_CHOICES_ROOT",
            id="relative-store",
        ),
        pytest.param(
            {},
            ["/usr/bin/taskset", "-c", "0", "fixture/bin/engine"],
            [],
            "BENCH_SAME_COMPUTATION",
            id="cpu-set-launcher",
        ),
    ],
)
def test_should_refuse_launch_when_store_or_cpu_set_is_untrue(
    environment: dict[str, str], argv: list[str], roots: list[str], code: str
) -> None:
    # Given: an unresolvable store or a launcher that rebinds the CPU set after exec.
    # When: the same-computation identity is requested.
    # Then: no identity is produced.
    with pytest.raises(BenchmarkError) as caught:
        same_computation(environment, argv, [16], None, roots)
    assert caught.value.code == code


def test_should_refuse_route_when_known_mechanism_has_no_declared_root(tmp_path: Path) -> None:
    # Given: a known mechanism on hip_device_0 with a backend that declares no root row.
    repo = tmp_path / "repo"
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
    execution = {
        **_TRITON,
        "engine_id": "synthetic_gpu",
        "backend_id": "hip",
        "device_id": "hip_device_0",
    }
    # When: the declared tuning roots are looked up.
    # Then: the harness refuses it until the route declares a root.
    with pytest.raises(BenchmarkError) as caught:
        declared_tuning_roots(repo, execution)
    assert caught.value.code == "BENCH_TUNING_CHOICES_UNDECLARED"


@pytest.mark.parametrize(
    "execution",
    [
        pytest.param(
            {
                "engine_id": "rust_burn",
                "backend_id": "burn_flex",
                "provider_id": "burn",
                "device_id": "cpu_host",
            },
            id="burn-flex-cpu",
        ),
        pytest.param(
            {
                "engine_id": "rust_burn",
                "backend_id": "burn_rocm",
                "provider_id": "burn",
                "device_id": "hip_device_0",
            },
            id="rust-burn-rocm-untuned",
        ),
        pytest.param(
            {
                "engine_id": "rust_cubecl",
                "backend_id": "cubecl_hip",
                "provider_id": "project_owned_cubecl",
                "device_id": "hip_device_0",
            },
            id="rust-cubecl-hip",
        ),
    ],
)
def test_should_admit_untuned_rust_route_when_cubecl_saved_choices_do_not_apply(
    execution: JsonObject,
) -> None:
    # Given: a Rust route built without persistent kernel autotuning.
    # When: saved-choice roots are resolved from the actual route declaration.
    roots = declared_tuning_roots(_REPOSITORY_ROOT, execution)
    # Then: no fabricated empty root is required for a route without persistent tuning choices.
    assert roots == []
    assert tuning_choices(roots, {}) == NO_TUNING_CHOICES


def test_should_resolve_one_engine_owned_root_when_triton_gpu_route_is_declared() -> None:
    # Given: the offered Triton GPU route storing tile choices in its declared root.
    # When: saved-choice roots are resolved from the repository declaration.
    roots = declared_tuning_roots(_REPOSITORY_ROOT, _TRITON)
    # Then: the route hashes exactly its own declared Triton tile-choice root.
    assert roots == ["triton-tile-choices"]


def test_should_refuse_known_mechanism_route_when_its_exact_key_is_undeclared(
    tmp_path: Path,
) -> None:
    # Given: a tuning-choice-roots file declaring a known mechanism without a matching route row.
    repo = tmp_path / "repo"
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
    execution: JsonObject = {
        "engine_id": "synthetic_gpu",
        "backend_id": "synthetic_rocm",
        "provider_id": "synthetic",
        "device_id": "hip_device_0",
    }
    # When: the declared tuning roots are looked up for that undeclared key.
    # Then: the known mechanism refuses the undeclared route fail-closed.
    with pytest.raises(BenchmarkError) as caught:
        declared_tuning_roots(repo, execution)
    assert caught.value.code == "BENCH_TUNING_CHOICES_UNDECLARED"


def test_should_refuse_manifest_when_root_holds_a_symlink(tmp_path: Path) -> None:
    # Given: a declared root whose saved choice is a symlink to another file.
    environment = _store(tmp_path, b"{}")
    (tmp_path / "store/triton-tile-choices/link.json").symlink_to(tmp_path / "elsewhere.json")
    # When: the tuning-choice manifest is built.
    # Then: the manifest refuses rather than following the link.
    with pytest.raises(BenchmarkError) as caught:
        tuning_choices(["triton-tile-choices"], environment)
    assert caught.value.code == "BENCH_TUNING_CHOICES_ENTRY"
