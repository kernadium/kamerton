"""SDK collection uses the existing Python adapter, with IREE native execution."""

from __future__ import annotations

import hashlib
import shutil
from pathlib import Path
from typing import cast

import pytest
from kamerton_quality import bootstrap, gate_registry
from kamerton_quality.checker_controls import checker_controls
from kamerton_quality.coverage_core import coverage_artifacts
from kamerton_quality.coverage_core.coverage_gate import CoverageError
from kamerton_quality.coverage_evidence import coverage_observations
from kamerton_quality.coverage_execution import (
    coverage_environment,
    coverage_execution_commands,
    coverage_execution_dependencies,
    coverage_python_runtime,
)


@pytest.mark.parametrize(
    "engine",
    (
        pytest.param("python_jax", id="jax-genuine-fixture"),
        pytest.param("python_iree", id="iree-genuine-fixture"),
    ),
)
def test_should_authenticate_fixture_inventory_when_registered_sdk_storage_is_borrowed(
    tmp_path: Path, engine: str
) -> None:
    # Given: genuine installed hosts, not synthetic execution receipts or mocked admission.
    source = Path(__file__).resolve().parents[4]
    (tmp_path / "spec").mkdir()
    shutil.copy2(source / "spec/engines.json", tmp_path / "spec/engines.json")
    shutil.copy2(source / "spec/quality-gates.json", tmp_path / "spec/quality-gates.json")
    shutil.copy2(source / ".python-version", tmp_path / ".python-version")
    shutil.copy2(source / "pylock.toml", tmp_path / "pylock.toml")
    (tmp_path / "requirements").mkdir()
    for lock in (
        "quality.lock.txt",
        "python_jax-rocm-runtime.lock.txt",
        "python_iree-runtime.lock.txt",
    ):
        shutil.copy2(source / "requirements" / lock, tmp_path / "requirements" / lock)
    original = bootstrap.require_engine_runtime(source, engine)
    checker_controls._copy_dependency_evidence(source, tmp_path)
    # When: normal SDK admission and coverage binding read the test-owned runtime.
    staged = bootstrap.require_engine_runtime(tmp_path, engine)
    fields = coverage_python_runtime.input_fields(tmp_path, (engine,))
    # Then: executable identity is genuine and a tampered test-owned lock is still refused.
    assert staged.read_bytes() == original.read_bytes()
    assert staged.parent.parent.readlink() == original.parent.parent.readlink()
    runtime_inputs = fields["python_sdk_runtime_inputs"]
    assert isinstance(runtime_inputs, dict) and engine in runtime_inputs
    quality_lock = tmp_path / "requirements/quality.lock.txt"
    ruff_version = bootstrap.locked_versions(quality_lock)["ruff"]
    content = quality_lock.read_text(encoding="utf-8")
    assert f"ruff=={ruff_version}" in content
    quality_lock.write_text(
        content.replace(f"ruff=={ruff_version}", "ruff==0.0.0"),
        encoding="utf-8",
    )
    with pytest.raises(CoverageError, match="names an install of other lock files") as refused:
        coverage_python_runtime.input_fields(tmp_path, (engine,))
    assert refused.value.rule_id == "COV001_INVALID_INPUT"
    assert bootstrap.require_engine_runtime(source, engine) == original


@pytest.mark.parametrize(
    "engine,package",
    (
        pytest.param("python_jax", "jax", id="jax"),
        pytest.param("python_iree", "iree", id="iree"),
    ),
)
def test_should_collect_with_authenticated_host_when_sdk_child_is_selected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, engine: str, package: str
) -> None:
    # Given: a closed base and a selected already-installed SDK, plus hostile parent overrides.
    python = tmp_path / f"build/quality/{engine}/runtime/bin/python"
    observations: list[tuple[Path, str]] = []

    def authenticate(root: Path, engine_id: str) -> Path:
        observations.append((root, engine_id))
        return python

    monkeypatch.setattr(bootstrap, "require_engine_runtime", authenticate)
    for name in (
        "PATH",
        "PYTHONPATH",
        "HOME",
        "HIP_VISIBLE_DEVICES",
        "JAX_ENABLE_X64",
        "XLA_PYTHON_CLIENT_PREALLOCATE",
    ):
        monkeypatch.setenv(name, "hostile-parent-value")
    closed = {"TMPDIR": str(tmp_path), "LC_ALL": "C", "PATH": "closed-base-path"}
    device_masks = (
        "CUDA_VISIBLE_DEVICES",
        "HIP_VISIBLE_DEVICES",
        "ROCR_VISIBLE_DEVICES",
        "GPU_DEVICE_ORDINAL",
    )
    closed.update(dict.fromkeys(device_masks, ""))
    closed["XLA_PYTHON_CLIENT_PREALLOCATE"] = "true"
    # When: two SDK children are derived without forwarding the parent environment.
    first = coverage_python_runtime.child_environment(tmp_path, f"{engine}_coverage_child", closed)
    second = coverage_python_runtime.child_environment(tmp_path, f"{engine}_coverage_child", closed)
    # Then: IREE can execute native tests; JAX retains its exact host-only policy.
    assert observations == [(tmp_path, engine), (tmp_path, engine)]
    assert first["PATH"] == str(python.parent)
    assert first["PYTHONPATH"].startswith(f"src/python/{package}/src:")
    assert first["JAX_ENABLE_X64"] == "1" and first["JAX_PLATFORMS"] == "cpu"
    assert first["XLA_PYTHON_CLIENT_PREALLOCATE"] == "false"
    assert (
        all(first[name] == "" for name in device_masks)
        if engine == "python_jax"
        else all(name not in first for name in device_masks)
    )
    # The child is the same on every call, so an ordinary and a covered run compare exactly.
    assert first == second and "HOME" not in first
    assert closed["PATH"] == "closed-base-path"


@pytest.mark.parametrize("engine", ("python_jax", "python_iree"), ids=("jax", "iree"))
def test_should_give_each_run_its_own_scratch_folder_when_an_sdk_test_launches(
    tmp_path: Path, engine: str
) -> None:
    # Given: one SDK child environment and its registered pytest command.
    child = {"TMPDIR": str(tmp_path), "PATH": "sdk-bin", "LC_ALL": "C.UTF-8"}
    argv = ("python", "-m", "pytest", "tests")
    # When: two runs launch, as the ordinary and the covered run each do.
    first, first_argv = coverage_python_runtime.isolated_run(
        f"{engine}_coverage_child", child, argv
    )
    second, second_argv = coverage_python_runtime.isolated_run(
        f"{engine}_coverage_child", child, argv
    )
    # Then: each run has its own writable tmp, home and cache under the authenticated TMPDIR,
    # and pytest writes its basetemp and JUnit file there; nothing else changes.
    scratch = Path(first["HOME"]).parent
    assert scratch.parent == tmp_path and Path(second["HOME"]).parent != scratch
    assert first["TMPDIR"] == str(scratch / "tmp") and first["XDG_CACHE_HOME"] == first["HOME"]
    probe = Path(first["TMPDIR"]) / "write-probe"
    probe.write_text("writable", encoding="utf-8")
    assert probe.read_text(encoding="utf-8") == "writable" and Path(first["HOME"]).is_dir()
    assert first_argv == (
        *argv,
        f"--basetemp={scratch / 'pytest'}",
        f"--junitxml={scratch / 'junit.xml'}",
    )
    assert second_argv != first_argv
    assert {
        name: value
        for name, value in first.items()
        if name not in {"TMPDIR", "HOME", "XDG_CACHE_HOME"}
    } == {
        "PATH": "sdk-bin",
        "LC_ALL": "C.UTF-8",
    }
    assert child["TMPDIR"] == str(tmp_path)


@pytest.mark.parametrize(
    "preallocate",
    (
        pytest.param("false", id="required-value"),
        pytest.param("true", id="allocation-override"),
        pytest.param(None, id="missing-control"),
    ),
)
@pytest.mark.parametrize("engine", ("python_jax", "python_iree"), ids=("jax", "iree"))
def test_should_require_the_allocation_control_when_the_registered_sdk_policy_is_validated(
    preallocate: str | None,
    engine: str,
) -> None:
    # Given: the actual registered child descriptor, not a separately invented test recipe.
    source = Path(__file__).resolve().parents[4]
    decision = gate_registry.load_json_object(source / "spec/decisions/COV-001.json")
    execution = cast(dict[str, object], decision["execution"])
    environment = cast(dict[str, object], execution["environment"])
    child = cast(dict[str, object], environment[f"{engine}_coverage_child"])
    exact_values = cast(dict[str, str], child["exact_values"])
    if preallocate is None:
        exact_values.pop("XLA_PYTHON_CLIENT_PREALLOCATE")
    else:
        exact_values["XLA_PYTHON_CLIENT_PREALLOCATE"] = preallocate
    # When: the existing strict environment-policy check authenticates the selected child.
    assert child["measurement"] == "merged Python coverage database, adapter and declared floors"
    if preallocate == "false":
        coverage_python_runtime.require_child_policy(environment, f"{engine}_coverage_child")
    else:
        with pytest.raises(CoverageError, match="Python SDK child environment differs"):
            coverage_python_runtime.require_child_policy(environment, f"{engine}_coverage_child")
    # Then: the other SDK descriptor is unchanged by the planted mutation.
    other = "python_iree" if engine == "python_jax" else "python_jax"
    coverage_python_runtime.require_child_policy(environment, f"{other}_coverage_child")


@pytest.mark.parametrize(
    "failure",
    (pytest.param("absent", id="absent-sdk"), pytest.param("inventory", id="tampered-inventory")),
)
def test_should_refuse_before_home_creation_when_runtime_authentication_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failure: str
) -> None:
    # Given: an absent or changed installed SDK; no setup fallback is available.
    def refuse(_root: Path, _engine: str) -> Path:
        raise RuntimeError(f"SDK {failure}")

    monkeypatch.setattr(bootstrap, "require_engine_runtime", refuse)
    # When: the coverage child is requested.
    with pytest.raises(CoverageError, match=f"SDK {failure}") as error:
        coverage_python_runtime.child_environment(
            tmp_path, "python_jax_coverage_child", {"TMPDIR": str(tmp_path)}
        )
    # Then: refusal is typed and no replacement runtime or home was created.
    assert error.value.rule_id == "COV001_INVALID_INPUT"
    assert not tuple(tmp_path.iterdir())


def test_should_bind_selected_executable_and_locks_when_collection_input_is_created(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: three actual private input files and an authenticated JAX SDK locator.
    paths = [
        tmp_path / name
        for name in (
            "build/quality/python_jax/runtime/bin/python",
            "requirements/quality.lock.txt",
            "requirements/python_jax-rocm-runtime.lock.txt",
        )
    ]
    for index, path in enumerate(paths):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(f"input-{index}".encode())
    monkeypatch.setattr(bootstrap, "require_engine_runtime", lambda _root, _engine: paths[0])
    # When: only JAX is selected, then its lock changes inside this test's own folder.
    before = coverage_python_runtime.input_fields(tmp_path, ("python_jax",))
    paths[-1].write_bytes(b"changed-lock")
    after = coverage_python_runtime.input_fields(tmp_path, ("python_jax",))
    # Then: the input binding changes and no unselected engine SDK is authenticated.
    records = before["python_sdk_runtime_inputs"]
    assert isinstance(records, dict) and set(records) == {"python_jax"}
    assert (
        records["python_jax"][paths[0].relative_to(tmp_path).as_posix()]["sha256"]
        == hashlib.sha256(b"input-0").hexdigest()
    )
    assert before != after
    assert coverage_python_runtime.input_fields(tmp_path, ("python_triton",)) == {}


def test_should_refuse_collection_input_when_selected_sdk_runtime_is_absent(
    tmp_path: Path,
) -> None:
    # Given: current registry and lock inputs without an installed private SDK runtime.
    source = Path(__file__).resolve().parents[4]
    (tmp_path / "spec").mkdir()
    for name in ("engines.json", "quality-gates.json"):
        shutil.copy2(source / "spec" / name, tmp_path / "spec" / name)
    (tmp_path / "requirements").mkdir()
    for lock in ("quality.lock.txt", "python_jax-rocm-runtime.lock.txt"):
        shutil.copy2(source / "requirements" / lock, tmp_path / "requirements" / lock)
    # When: the collection input authenticates the selected runtime rather than caller facts.
    with pytest.raises(CoverageError, match="SDK runtime is absent") as refused:
        coverage_python_runtime.input_fields(tmp_path, ("python_jax",))
    # Then: absent runtime files cannot be substituted by an identity claim.
    assert refused.value.rule_id == "COV001_INVALID_INPUT"


@pytest.mark.parametrize(
    "missing_index",
    (
        pytest.param(0, id="missing-executable"),
        pytest.param(1, id="missing-quality-lock"),
        pytest.param(2, id="missing-engine-lock"),
    ),
)
def test_should_refuse_current_inputs_when_an_authenticated_sdk_file_is_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, missing_index: int
) -> None:
    # Given: real synthetic SDK inputs with one file missing after locator authentication.
    paths = tuple(
        tmp_path / relative
        for relative in (
            "build/quality/python_jax/runtime/bin/python",
            "requirements/quality.lock.txt",
            "requirements/python_jax-rocm-runtime.lock.txt",
        )
    )
    for path in paths:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(path.name.encode())
    paths[missing_index].unlink()
    monkeypatch.setattr(bootstrap, "require_engine_runtime", lambda _root, _engine: paths[0])
    # When: current collection inputs read the executable and both locks, without historical claims.
    with pytest.raises(CoverageError) as refused:
        coverage_python_runtime.input_fields(tmp_path, ("python_jax",))
    # Then: no absent file can be represented as authenticated current input bytes.
    assert refused.value.rule_id == "COV001_INVALID_INPUT"
    assert str(paths[missing_index]) in str(refused.value)
    assert not paths[missing_index].exists()


def test_should_select_sdk_commands_before_export_when_engines_are_registered() -> None:
    # Given: both SDK collections share the existing database and have exact activation identities.
    commands = [
        {"id": "python_coverage_erase"},
        {"id": "python_jax_coverage_run", "activation_engine_id": "python_jax"},
        {"id": "python_iree_coverage_run", "activation_engine_id": "python_iree"},
        {"id": "python_coverage_json"},
        {"id": "coverage_verify"},
    ]
    # When: JAX alone is active.
    selected = coverage_artifacts.active_commands({"commands": commands}, ("python_jax",))
    dependencies = coverage_execution_dependencies.command_dependencies(
        selected, dotnet_active=False
    )
    # Then: IREE is absent, selection metadata is removed, and export waits for collection.
    assert [command["id"] for command in selected] == [
        "python_coverage_erase",
        "python_jax_coverage_run",
        "python_coverage_json",
        "coverage_verify",
    ]
    assert "activation_engine_id" not in selected[1]
    assert dependencies["python_jax_coverage_run"] == {"python_coverage_erase"}
    assert dependencies["python_coverage_json"] == {"python_jax_coverage_run"}


@pytest.mark.parametrize(
    "mutation",
    (
        pytest.param("foreign-command", id="foreign-command"),
        pytest.param("policy", id="changed-policy"),
        pytest.param("unknown-child", id="unknown-child"),
    ),
)
def test_should_refuse_before_launch_when_sdk_environment_binding_is_changed(mutation: str) -> None:
    # Given: the declared SDK policy and its one owned command.
    environment_id = "python_jax_coverage_child"
    environment = {
        "default_environment_id": "closed_child",
        environment_id: dict(coverage_python_runtime.child_policy(environment_id)),
    }
    command = {"id": "python_jax_coverage_run", "environment_id": environment_id}
    if mutation == "foreign-command":
        command["id"] = "python_iree_coverage_run"
    elif mutation == "unknown-child":
        command["environment_id"] = "unregistered-sdk-child"
    else:
        environment[environment_id] = {"runtime_path": "ambient-python"}
    # When: the existing dispatcher checks every active command before process execution.
    with pytest.raises(CoverageError):
        coverage_execution_commands.require_runner_environments(
            {"environment": environment},
            (command,),
            closed=True,
            require_environment=coverage_execution_commands.require_runner_environment,
        )
    # Then: no host lookup, setup or execution path was invoked.
    assert command["id"] in {"python_jax_coverage_run", "python_iree_coverage_run"}


def test_should_reject_foreign_engine_when_sdk_command_activation_is_changed() -> None:
    # Given: a JAX collection wrongly bound to the other preview engine.
    execution = {
        "commands": [{"id": "python_jax_coverage_run", "activation_engine_id": "python_iree"}]
    }
    # When: command selection authenticates the registered identity.
    with pytest.raises(coverage_artifacts.CoverageArtifactError, match="activation differs"):
        coverage_artifacts.active_commands(execution, ("python_jax", "python_iree"))
    # Then: malformed selection did not become an inactive or silently substituted command.
    assert execution["commands"][0]["activation_engine_id"] == "python_iree"


def test_should_refuse_before_lookup_when_sdk_command_selects_another_host(tmp_path: Path) -> None:
    # Given: a JAX child command trying to use the quality interpreter instead of its SDK.
    closed = {"TMPDIR": str(tmp_path)}
    # When: dispatch resolves the registered SDK host boundary.
    with pytest.raises(CoverageError, match="command host differs"):
        coverage_python_runtime.launch_child(
            tmp_path, "python_jax_coverage_child", (".venv/bin/python", "-m", "pytest"), closed
        )
    # Then: no alternate host was authenticated and no private output was created.
    assert not tuple(tmp_path.iterdir())


def test_should_preserve_rocm_device_environment_when_ordinary_jax_rocm_row_runs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: the two registered JAX test rows (host CPU and ROCm GPU) plus ambient parent noise.
    source = Path(__file__).resolve().parents[4]
    components = gate_registry.load_quality_components(source / "spec/quality-gates.json", source)
    host_row, rocm_row = next(
        component for component in components if component.component_id == "python_jax"
    ).gates["test"]
    python = tmp_path / "build/quality/python_jax/runtime/bin/python"
    closed = {"TMPDIR": str(tmp_path), "LC_ALL": "C.UTF-8", "PATH": str(tmp_path / "empty-path")}
    monkeypatch.setattr(bootstrap, "require_engine_runtime", lambda _root, _engine: python)
    monkeypatch.setattr(coverage_observations, "_closed_test_environment", lambda *_a, **_k: closed)
    monkeypatch.setattr(coverage_environment, "stage_test_git_executable", lambda *_a, **_k: None)
    monkeypatch.setenv("GITHUB_RUN_ID", "hostile-parent-ci")
    monkeypatch.setenv("HIP_VISIBLE_DEVICES", "99")
    monkeypatch.setenv("JAX_PLATFORMS", "cpu")
    device_masks = (
        "CUDA_VISIBLE_DEVICES",
        "GPU_DEVICE_ORDINAL",
        "HIP_VISIBLE_DEVICES",
        "ROCR_VISIBLE_DEVICES",
    )

    # When: ordinary dispatch prepares the host row, the ROCm row (plain, reuse, and prepared),
    # and a masked ROCm command.
    host_argv, host_env = coverage_observations.ordinary_test_command(
        tmp_path, host_row, coverage=False, prepare=False
    )
    rocm_argv, rocm_env = coverage_observations.ordinary_test_command(
        tmp_path, rocm_row, coverage=False, prepare=False
    )
    reuse_argv, reuse_env = coverage_observations.ordinary_test_command(
        tmp_path, rocm_row, coverage=True, prepare=False
    )
    prepared_argv, prepared_env = coverage_observations.ordinary_test_command(
        tmp_path, rocm_row, coverage=False, prepare=True
    )
    platform_index = rocm_row.index("JAX_PLATFORMS=rocm")
    masked_rocm = (*rocm_row[:platform_index], "HIP_VISIBLE_DEVICES=", *rocm_row[platform_index:])
    _, masked_env = coverage_observations.ordinary_test_command(
        tmp_path, masked_rocm, coverage=False, prepare=False
    )

    # Then: the host row stays CPU-only, the ROCm row keeps ROCm unmasked across ordinary,
    # reuse-comparison, and prepared launches without parent noise, and masked commands stay CPU.
    assert host_argv[0] == "build/quality/python_jax/runtime/bin/python"
    assert host_env["JAX_PLATFORMS"] == "cpu"
    assert all(host_env[name] == "" for name in device_masks)
    assert host_env["PATH"] == str(python.parent) and "GITHUB_RUN_ID" not in host_env
    assert rocm_argv[0] == "build/quality/python_jax/runtime/bin/python"
    assert rocm_argv[-3:] == ("-m", "rocm", "src/python/jax/tests")
    assert rocm_env["JAX_PLATFORMS"] == "rocm"
    assert all(name not in rocm_env for name in device_masks)
    assert rocm_env["JAX_ENABLE_X64"] == "1" and rocm_env["OMP_NUM_THREADS"] == "1"
    assert rocm_env["OPENBLAS_NUM_THREADS"] == "1"
    assert rocm_env["XLA_PYTHON_CLIENT_PREALLOCATE"] == "false"
    assert rocm_env["PATH"] == str(python.parent)
    assert rocm_env["PYTHONPATH"].startswith("src/python/jax/src:")
    assert "GITHUB_RUN_ID" not in rocm_env
    assert reuse_argv == rocm_argv and reuse_env["JAX_PLATFORMS"] == "rocm"
    assert all(name not in reuse_env for name in device_masks)
    scratch = Path(prepared_env["HOME"]).parent
    assert scratch.parent == tmp_path and prepared_env["JAX_PLATFORMS"] == "rocm"
    assert all(name not in prepared_env for name in device_masks)
    assert prepared_argv[-2:] == (
        f"--basetemp={scratch / 'pytest'}",
        f"--junitxml={scratch / 'junit.xml'}",
    )
    assert masked_env["JAX_PLATFORMS"] == "cpu" and masked_env["HIP_VISIBLE_DEVICES"] == ""


def test_should_refuse_cpu_coverage_reuse_when_ordinary_jax_command_selects_rocm(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: a real COV-001 closed base, CPU host row, ROCm row tampered to "not rocm", and proof.
    source = Path(__file__).resolve().parents[4]
    components = gate_registry.load_quality_components(source / "spec/quality-gates.json", source)
    host_row, rocm_row = next(
        component for component in components if component.component_id == "python_jax"
    ).gates["test"]
    (tmp_path / "spec/decisions").mkdir(parents=True)
    shutil.copy2(source / "spec/decisions/COV-001.json", tmp_path / "spec/decisions/COV-001.json")
    decision = gate_registry.load_json_object(tmp_path / "spec/decisions/COV-001.json")
    allowlist = cast(
        dict[str, object],
        cast(dict[str, object], cast(dict[str, object], decision["execution"])["environment"])[
            "allowlist"
        ],
    )
    closed = {
        **cast(dict[str, str], allowlist["exact_values"]),
        "TMPDIR": str(tmp_path),
        "PATH": str(tmp_path / "empty-path"),
    }
    python = tmp_path / "build/quality/python_jax/runtime/bin/python"
    python.parent.mkdir(parents=True)
    python.write_bytes(b"fake-jax-sdk-python")
    monkeypatch.setattr(bootstrap, "require_engine_runtime", lambda _root, _engine: python)
    monkeypatch.setattr(coverage_observations, "_closed_test_environment", lambda *_a, **_k: closed)
    host_argv, _ = coverage_observations.ordinary_test_command(
        tmp_path, host_row, coverage=False, prepare=False
    )
    tampered_rocm = (*rocm_row[:-3], "-m", "not rocm", "src/python/jax/tests")
    proof: dict[str, object] = {
        "coverage_input_sha256": "0" * 64,
        "commands": [
            {
                "id": "python_jax_coverage_run",
                "observed_exit": 0,
                "argv": [
                    host_argv[0],
                    "-m",
                    "coverage",
                    "run",
                    "--append",
                    "--rcfile=spec/coverage/python.coveragerc",
                    *host_argv[1:],
                ],
            }
        ],
    }

    # When: coverage reuse checks the genuine CPU row, then the tampered ROCm row, and launch_child
    # starts the coverage collector itself.
    reused = coverage_observations.reuse_observation(
        proof, host_row, "python_jax_coverage_run", repository_root=tmp_path
    )
    with pytest.raises(gate_registry.RegistryError, match="effective environment differs"):
        coverage_observations.reuse_observation(
            proof, tampered_rocm, "python_jax_coverage_run", repository_root=tmp_path
        )
    launched_env, _ = coverage_python_runtime.launch_child(
        tmp_path, "python_jax_coverage_child", (host_argv[0], "-m", "pytest"), closed
    )

    # Then: CPU reuse passes, ROCm reuse fails closed, and launch_child stays host-only CPU.
    assert reused["disposition"] == "reused_successful_coverage"
    assert reused["coverage_command_id"] == "python_jax_coverage_run"
    assert launched_env["JAX_PLATFORMS"] == "cpu"
    assert all(
        launched_env[name] == ""
        for name in (
            "CUDA_VISIBLE_DEVICES",
            "GPU_DEVICE_ORDINAL",
            "HIP_VISIBLE_DEVICES",
            "ROCR_VISIBLE_DEVICES",
        )
    )
