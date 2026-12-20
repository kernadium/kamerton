"""Read-only shipping-runtime selection controls; no engine or GPU is launched."""

import os
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from kamerton_benchmark.forward_session import plan_preparation, runtime_routes
from kamerton_benchmark.jsonio import (
    BenchmarkError,
    JsonObject,
    load_json,
    require_object,
    sha256_bytes,
)
from kamerton_benchmark.publication.same_computation import same_computation
from kamerton_benchmark.supervision.worker import LaunchBinding, WorkerClient

_ROOT = Path(__file__).resolve().parents[4]


def _execution(name: str) -> JsonObject:
    return require_object(
        load_json(_ROOT / f"benchmarks/plans/{name}-forward-session.json", "settings")[
            "requested_execution"
        ],
        "execution",
    )


def test_should_bind_exact_registered_julia_wrapper_when_nothing_is_launched(
    tmp_path: Path,
) -> None:
    engine = "julia"
    # Given: the actual registered layout/template and its generated copy, not a running engine.
    layout = tmp_path / "spec/julia-package-layout.json"
    layout.parent.mkdir()
    shutil.copyfile(_ROOT / "spec/julia-package-layout.json", layout)
    template = tmp_path / f"src/julia/Kamerton/bin/kamerton-engine-{engine}.in"
    template.parent.mkdir(parents=True)
    shutil.copyfile(_ROOT / template.relative_to(tmp_path), template)
    with pytest.raises(BenchmarkError, match="build the registered"):
        runtime_routes.runtime_outputs(tmp_path, engine)
    binary = tmp_path / f"build/bin/kamerton-engine-{engine}"
    binary.parent.mkdir(parents=True)
    shutil.copyfile(template, binary)
    # When: the built entry is read, then changed independently of its template.
    argv, outputs, inputs = runtime_routes.runtime_outputs(tmp_path, engine)
    binary.write_bytes(b"unregistered alternate launcher")
    # Then: only the exact named wrapper binds; its digest is not a producer identity.
    assert argv == [str(binary)]
    assert len(outputs) == len(inputs) == 1
    with pytest.raises(BenchmarkError, match="differs from its template"):
        runtime_routes.runtime_outputs(tmp_path, engine)


@pytest.mark.parametrize(
    "name,target",
    (("julia-cpu", "cpu"), ("julia-reactant-cpu", "cpu"), ("julia-gpu", "gpu")),
    ids=("openblas", "reactant-cpu", "reactant-rocm"),
)
def test_should_keep_native_wire_target_when_existing_julia_layout_selects_physical_route(
    name: str, target: str
) -> None:
    # Given: a committed Julia execution.
    execution = _execution(name)
    # When: the existing ordinary route reader joins it.
    route = runtime_routes.runtime_route(_ROOT, execution)
    # Then: the requested wire stays native; device scheme determines the actual target class.
    assert execution["target_id"] == "native"
    assert (route["device_id"] == "cpu") is (target == "cpu")


@pytest.mark.parametrize(
    "name",
    ("python-jax-cpu", "python-jax-gpu", "python-iree-cpu", "python-iree-gpu"),
    ids=("jax-cpu", "jax-gpu", "iree-cpu", "iree-gpu"),
)
def test_should_record_committed_python_import_roots_when_allocator_controls_apply(
    name: str,
) -> None:
    # Given: the closed ordinary harness environment, with no imported SDK.
    execution = _execution(name)
    base = {"PYTHONPATH": "harness", "PATH": "/usr/bin"}
    # When: that route's ordinary process environment is prepared.
    child = runtime_routes.runtime_environment(_ROOT, execution, base)
    # Then: engine/canonical/shared import origins and no-preallocation settings are explicit.
    package = str(execution["engine_id"]).removeprefix("python_")
    assert child["PYTHONPATH"].split(":")[:3] == [
        str(_ROOT / f"src/python/{package}/src"),
        str(_ROOT / "canonical-reference/src"),
        str(_ROOT / "src/python/shared/src"),
    ]
    assert child["OPENBLAS_NUM_THREADS"] == "1"
    assert child["XLA_PYTHON_CLIENT_PREALLOCATE"] == "false"
    if execution["device_id"] == "cpu":
        assert child["HIP_VISIBLE_DEVICES"] == child["ROCR_VISIBLE_DEVICES"] == ""
    assert base == {"PYTHONPATH": "harness", "PATH": "/usr/bin"}


def test_should_refuse_missing_selected_sdk_when_quality_or_arbitrary_python_is_available(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: install metadata cannot authenticate the selected SDK; probes would be a test error.
    def absent(*_args: object) -> object:
        raise RuntimeError("no matching installed SDK")

    monkeypatch.setattr(
        runtime_routes,
        "import_module",
        lambda _name: SimpleNamespace(locked_versions=absent, QUALITY_LOCK="quality.lock"),
    )
    # When: the runtime outputs are requested for the Triton engine.
    # Then: there is no silent .venv, system Python or /opt fallback.
    with pytest.raises(BenchmarkError, match=r"no \.venv fallback") as failure:
        runtime_routes.runtime_outputs(_ROOT, "python_triton")
    assert failure.value.code == "BENCH_RUNTIME_UNAVAILABLE"


def test_should_authenticate_sdk_install_metadata_when_python_and_pip_are_not_run(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: existing complete-install metadata and the registered Python module entry point.
    layout = tmp_path / "spec/python-package-layout.json"
    layout.parent.mkdir()
    shutil.copyfile(_ROOT / layout.relative_to(tmp_path), layout)
    lock = tmp_path / "requirements/sdk.lock"
    lock.parent.mkdir()
    lock.write_bytes(b"synthetic locked SDK")
    python = tmp_path / "installed/bin/python"
    python.parent.mkdir(parents=True)
    python.write_bytes(b"synthetic host bytes; never executed")
    seen: list[tuple[object, ...]] = []
    composition = SimpleNamespace(
        locks=("requirements/sdk.lock",), inputs=lambda _root: {"lock": "a"}
    )
    bootstrap = SimpleNamespace(
        locked_versions=lambda _path: {}, _engine_composition=lambda *_args: composition
    )

    def locate(*args: object) -> Path:
        seen.append(args)
        return python.parent.parent

    shared = SimpleNamespace(QUALITY_LOCK="quality.lock", locate=locate)
    monkeypatch.setattr(
        runtime_routes,
        "import_module",
        lambda name: bootstrap if name.endswith("bootstrap") else shared,
    )
    # When: preparation selects the already installed locked host, using metadata only.
    argv, outputs, inputs = runtime_routes.runtime_outputs(tmp_path, "python_jax")
    # Then: interpreted build absence is retained and no Python/pip probe API was needed.
    assert argv == [str(python), "-m", "kamerton_jax.runner"]
    assert outputs == [] and inputs[0]["path"] == "requirements/sdk.lock"
    assert seen == [(tmp_path, "build/quality/python_jax/runtime", "python-runtime", {"lock": "a"})]


def _route_execution(relative: str) -> JsonObject:
    return require_object(
        load_json(_ROOT / relative, "settings")["requested_execution"], "execution"
    )


@pytest.mark.parametrize(
    ("settings_path", "expects_disabled"),
    (
        pytest.param(
            "benchmarks/plans/comparison-anchors/pytorch_cpu_bf16.json",
            True,
            id="pytorch-cpu",
        ),
        pytest.param(
            "benchmarks/plans/comparison-anchors/pytorch_rocm_bf16.json",
            True,
            id="pytorch-rocm",
        ),
        pytest.param(
            "benchmarks/plans/python-triton-gpu-forward-session.json",
            True,
            id="python-triton-gpu",
        ),
        pytest.param(
            "benchmarks/plans/python-jax-cpu-forward-session.json",
            False,
            id="python-jax-cpu-unchanged",
        ),
        pytest.param(
            "benchmarks/plans/python-jax-gpu-forward-session.json",
            False,
            id="python-jax-gpu-unchanged",
        ),
        pytest.param(
            "benchmarks/plans/python-iree-cpu-forward-session.json",
            False,
            id="python-iree-cpu-unchanged",
        ),
    ),
)
def test_should_bind_kmp_affinity_disabled_only_on_traced_libomp_routes_when_building_env(
    settings_path: str, expects_disabled: bool
) -> None:
    # Given: a registered Python route execution descriptor and a clean base environment.
    execution = _route_execution(settings_path)
    base = {"PYTHONPATH": "harness", "PATH": "/usr/bin"}

    # When: preparing the declared runtime environment and same-computation binding.
    child = runtime_routes.runtime_environment(_ROOT, execution, base)
    comp = same_computation(child, ["/bin/true"], [0, 1], None, [])
    thread_env = require_object(
        require_object(comp["execution_settings"], "execution_settings")["thread_environment"],
        "thread_environment",
    )

    # Then: KMP_AFFINITY=disabled is present and bound on the three traced routes only.
    if expects_disabled:
        assert child.get("KMP_AFFINITY") == "disabled"
        assert thread_env.get("KMP_AFFINITY") == "disabled"
    else:
        assert "KMP_AFFINITY" not in child
        assert "KMP_AFFINITY" not in thread_env


@pytest.mark.parametrize(
    "settings_path",
    (
        pytest.param("benchmarks/plans/comparison-anchors/pytorch_cpu_bf16.json", id="pytorch-cpu"),
        pytest.param(
            "benchmarks/plans/comparison-anchors/pytorch_rocm_bf16.json", id="pytorch-rocm"
        ),
        pytest.param(
            "benchmarks/plans/python-triton-gpu-forward-session.json", id="python-triton-gpu"
        ),
    ),
)
def test_should_deliver_kmp_affinity_disabled_to_spawned_child_when_worker_launches(
    tmp_path: Path, settings_path: str
) -> None:
    # Given: a declared libomp route environment and an isolated executable script.
    execution = _route_execution(settings_path)
    child_env = runtime_routes.runtime_environment(
        _ROOT, execution, plan_preparation._child_environment(_ROOT)
    )
    captured = tmp_path / "observed-kmp-affinity.txt"
    script = tmp_path / "echo_kmp_affinity"
    script.write_text(
        f"#!{sys.executable}\n"
        "import os\n"
        "from pathlib import Path\n"
        f"val = os.environ.get('KMP_AFFINITY', '')\n"
        f"Path({str(captured)!r}).write_text(val, encoding='utf-8')\n",
        encoding="utf-8",
    )
    script.chmod(0o755)
    bundle = tmp_path / "bundle"
    (bundle / "work").mkdir(parents=True)
    descriptor = os.open(script, os.O_RDONLY | os.O_CLOEXEC | os.O_NOFOLLOW)
    try:
        # When: WorkerClient launches the child process with the declared route environment.
        with WorkerClient.for_route(
            descriptor,
            sha256_bytes(script.read_bytes()),
            bundle,
            LaunchBinding(str(execution["engine_id"]), (str(script),), child_env),
        ) as client:
            client.disable_utilization_for_qualification()
            result = client.execute("work", 10)
    finally:
        os.close(descriptor)

    # Then: the spawned child receives KMP_AFFINITY=disabled unchanged and exits cleanly.
    assert result["status"] == "succeeded" and result["exit_code"] == 0
    assert captured.read_text(encoding="utf-8") == "disabled"


_VISIBILITY_KEYS = ("HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES")
_HIDDEN_VISIBILITY = dict.fromkeys(_VISIBILITY_KEYS, "")


def _observed_visibility(env: dict[str, str]) -> dict[str, str]:
    return {key: env[key] for key in _VISIBILITY_KEYS if key in env}


@pytest.mark.parametrize(
    ("route_name", "is_host_cpu"),
    (
        pytest.param("julia-cpu", True, id="julia-openblas"),
        pytest.param("julia-reactant-cpu", True, id="julia-reactant-cpu"),
        pytest.param("julia-gpu", False, id="julia-reactant-rocm"),
    ),
)
@pytest.mark.parametrize(
    "supplied",
    (
        pytest.param({}, id="all-absent"),
        pytest.param(
            {"HIP_VISIBLE_DEVICES": "-1", "ROCR_VISIBLE_DEVICES": "-1", "CUDA_VISIBLE_DEVICES": ""},
            id="mixed-hidden",
        ),
        pytest.param({"HIP_VISIBLE_DEVICES": "2"}, id="single-nonempty"),
        pytest.param({"CUDA_VISIBLE_DEVICES": ""}, id="single-empty"),
    ),
)
def test_should_normalize_supplied_visibility_masks_on_julia_cpu_routes_when_preparing_env(
    monkeypatch: pytest.MonkeyPatch,
    route_name: str,
    is_host_cpu: bool,
    supplied: dict[str, str],
) -> None:
    # Given: a committed Julia route, a stubbed shared depot lookup, and caller visibility masks.
    execution = _execution(route_name)
    base = {"PATH": "/usr/bin", **supplied}
    base_snapshot = dict(base)
    depot_calls: list[str] = []

    def fake_depot_path(_root: Path, *, reactant_route: str) -> str:
        depot_calls.append(reactant_route)
        return f"/work-{reactant_route}:/shared"

    shared = SimpleNamespace(julia_depot_path=fake_depot_path)
    monkeypatch.setattr(runtime_routes, "import_module", lambda _name: shared)
    # When: runtime_environment prepares the Julia route's child environment.
    child = runtime_routes.runtime_environment(_ROOT, execution, base)
    # Then: host-CPU routes empty all three iff any mask was supplied; GPU routes stay intact.
    assert base == base_snapshot
    assert depot_calls == ["cpu" if is_host_cpu else "rocm"]
    assert child["JULIA_LOAD_PATH"] == "@:@stdlib"
    assert "PYTHONPATH" not in child
    expected = _HIDDEN_VISIBILITY if (is_host_cpu and supplied) else supplied
    assert _observed_visibility(child) == expected


@pytest.mark.parametrize(
    ("route_name", "is_cpu"),
    (
        pytest.param("python-jax-cpu", True, id="jax-cpu"),
        pytest.param("python-jax-gpu", False, id="jax-gpu"),
        pytest.param("python-iree-cpu", True, id="iree-cpu"),
        pytest.param("python-iree-gpu", False, id="iree-gpu"),
    ),
)
@pytest.mark.parametrize(
    "supplied",
    (
        pytest.param({}, id="all-absent"),
        pytest.param(
            {"HIP_VISIBLE_DEVICES": "-1", "ROCR_VISIBLE_DEVICES": "-1", "CUDA_VISIBLE_DEVICES": ""},
            id="mixed-hidden",
        ),
        pytest.param({"ROCR_VISIBLE_DEVICES": "2"}, id="single-nonempty"),
    ),
)
def test_should_keep_python_cpu_unconditionally_hidden_and_gpu_masks_intact_when_preparing_env(
    route_name: str, is_cpu: bool, supplied: dict[str, str]
) -> None:
    # Given: a committed Python route execution and caller visibility masks.
    execution = _execution(route_name)
    base = {"PYTHONPATH": "harness", "PATH": "/usr/bin", **supplied}
    base_snapshot = dict(base)
    # When: runtime_environment prepares the Python route's child environment.
    child = runtime_routes.runtime_environment(_ROOT, execution, base)
    # Then: Python CPU unconditionally empties all three masks; Python GPU preserves caller masks.
    assert base == base_snapshot
    expected = _HIDDEN_VISIBILITY if is_cpu else supplied
    assert _observed_visibility(child) == expected
