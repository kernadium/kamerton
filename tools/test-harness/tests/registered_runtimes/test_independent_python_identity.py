"""Independent benchmark source-identity and Python runtime contract controls."""

from __future__ import annotations

import ast
import copy
import json
import subprocess
import sys
from pathlib import Path
from typing import cast

import kamerton_smoke.source_inputs as smoke_source_inputs
import pytest
from benchmark_source_support import _git_executable, declare_synthetic_inputs, stage_fixture_git
from benchmark_support import LOAD_SAFE_SUBPROCESS_TIMEOUT_SECONDS, run_git
from kamerton_benchmark.jsonio import (
    BenchmarkError,
    JsonObject,
    JsonValue,
    canonical_json_bytes,
    parse_json_bytes,
    require_array,
    require_object,
    sha256_bytes,
)
from kamerton_benchmark.runtime import interpreted_runtime, runtime_identity, source_binding
from kamerton_benchmark.runtime.interpreted_runtime import (
    capture_runtime_identity,
    query_runtime_identity,
    runtime_query_argv,
    verify_runtime_producer,
    verify_runtime_query_receipt,
)
from kamerton_benchmark.runtime.runtime_identity import RuntimeQuery
from kamerton_smoke.process import CapturedStream, ProcessResult, TerminationStage

_BENCHMARK_SRC = Path(__file__).resolve().parents[2] / "src/kamerton_benchmark"
_SHA1_HEX_LENGTH = 40
_FORBIDDEN_ENGINE_TOKENS = (
    "kamerton_jax",
    "kamerton_iree",
    "kamerton_triton",
    "kamerton_python_shared",
    "kamerton_canonical",
    "producer_facts",
    "current_producer_document",
)
_ENGINE_SPECS: dict[str, dict[str, object]] = {
    "python_jax": {
        "projection_id": "python",
        "source_roots": (
            "canonical-reference/src",
            "src/python/jax/src",
            "src/python/shared/src",
        ),
        "locks": (
            "requirements/python_jax-rocm-runtime.lock.txt",
            "requirements/quality.lock.txt",
        ),
        "packages": (
            "jax",
            "jax-rocm10-pjrt",
            "jax-rocm10-plugin",
            "jaxlib",
            "ml-dtypes",
            "numpy",
            "opt-einsum",
            "rfc8785",
            "scipy",
        ),
        "extra_toolchain": (("CPython", "3.14.0"),),
        "absence_reason": (
            "Interpreted Python application with runtime JAX JIT; "
            "no persisted application build artifact."
        ),
    },
    "python_iree": {
        "projection_id": "stablehlo_iree",
        "source_roots": (
            "canonical-reference/src",
            "src/python/iree/src",
            "src/python/shared/src",
        ),
        "locks": (
            "requirements/python_iree-runtime.lock.txt",
            "requirements/quality.lock.txt",
        ),
        "packages": (
            "iree-base-compiler",
            "iree-base-runtime",
            "ml-dtypes",
            "numpy",
            "rfc8785",
        ),
        "extra_toolchain": (("CPython", "3.14.0"),),
        "absence_reason": (
            "Interpreted private python_iree application; per-invocation StableHLO/VMFB "
            "and actual HAL identities remain in the owned route records."
        ),
    },
    "python_triton": {
        "projection_id": "python",
        "source_roots": (
            "canonical-reference/src",
            "src/python/shared/src",
            "src/python/triton/src",
        ),
        "locks": ("requirements/python_triton-test-support.lock.txt",),
        "packages": (
            "numpy",
            "rfc8785",
            "rocm",
            "rocm-bootstrap",
            "rocm-sdk-core",
            "rocm-sdk-libraries",
            "torch",
            "triton",
        ),
        "extra_toolchain": (
            ("CPython", "3.14.0"),
            ("HIP", "7.14.0"),
            ("amd-torch-device-synthetic", "2.10.0"),
            ("rocm-sdk-device-synthetic", "7.14.0"),
        ),
        "absence_reason": (
            "Interpreted Python application with runtime Triton JIT; "
            "no persisted application build artifact."
        ),
    },
}


def _contract_fixture(root: Path, engine_id: str) -> tuple[JsonObject, list[JsonValue]]:
    spec = _ENGINE_SPECS[engine_id]
    lock_paths = cast(tuple[str, ...], spec["locks"])
    lock_rows: list[JsonValue] = []
    for lock_path in lock_paths:
        target = root / lock_path
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = f"synthetic lock for {lock_path}\n".encode()
        target.write_bytes(payload)
        lock_rows.append({"path": lock_path, "sha256": sha256_bytes(payload)})
    registry = root / "spec/quality-gates.json"
    if not registry.exists():
        registry.parent.mkdir(parents=True, exist_ok=True)
        registry.write_bytes(canonical_json_bytes({"components": []}))
    declare_synthetic_inputs(root, engine_id, lock_paths)
    if not (root / ".git").exists():
        run_git(root, "init", "--quiet")
        run_git(root, "config", "user.name", "Synthetic identity fixture")
        run_git(root, "config", "user.email", "identity@example.invalid")
    stage_fixture_git(root)
    run_git(root, "add", ".")
    run_git(root, "commit", "--quiet", "--allow-empty", "-m", "synthetic python source")
    source = runtime_identity.source_identity(
        root, engine_id=engine_id, git_executable=_git_executable()
    )
    package_names = cast(tuple[str, ...], spec["packages"])
    packages: list[JsonValue] = [{"name": name, "version": "1.0.0"} for name in package_names]
    extras = cast(tuple[tuple[str, str], ...], spec["extra_toolchain"])
    toolchain_map: dict[str, str] = {
        **dict.fromkeys(package_names, "1.0.0"),
        **dict(extras),
    }
    toolchain: list[JsonValue] = [
        {"name": name, "version": version} for name, version in sorted(toolchain_map.items())
    ]
    producer: JsonObject = {
        "implementation": {
            "projection_id": str(spec["projection_id"]),
            "family_id": engine_id,
            "engine_id": engine_id,
            "registered": True,
        },
        "source": {
            "commit": source["source_commit"],
            "tree": source["source_tree"],
            "roots": list(cast(tuple[str, ...], spec["source_roots"])),
        },
        "toolchain": toolchain,
        "dependency_locks": {"files": lock_rows, "absence_reason": None},
        "build_artifacts": {"files": [], "absence_reason": str(spec["absence_reason"])},
    }
    return producer, packages


def test_should_not_import_shared_source_inputs_when_benchmark_package_is_audited() -> None:
    # Given: all production Python source files under kamerton_benchmark.
    violations: list[str] = []
    # When: every module AST is scanned for kamerton_smoke.source_inputs imports.
    for source_file in sorted(_BENCHMARK_SRC.rglob("*.py")):
        tree = ast.parse(source_file.read_text(encoding="utf-8"), filename=str(source_file))
        relative = source_file.relative_to(_BENCHMARK_SRC)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                violations.extend(
                    f"{relative}:{node.lineno}"
                    for alias in node.names
                    if alias.name == "kamerton_smoke.source_inputs"
                    or alias.name.startswith("kamerton_smoke.source_inputs.")
                )
            elif isinstance(node, ast.ImportFrom) and node.module == "kamerton_smoke.source_inputs":
                violations.append(f"{relative}:{node.lineno}")
    # Then: kamerton_benchmark computes source identity without kamerton_smoke.source_inputs.
    assert violations == []


@pytest.mark.parametrize(
    "engine_id",
    ("python_jax", "python_iree", "python_triton"),
    ids=("python-jax", "python-iree", "python-triton"),
)
def test_should_compute_python_source_identity_when_shared_smoke_module_is_poisoned(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, engine_id: str
) -> None:
    # Given: a real Git fixture with all shared kamerton_smoke.source_inputs hooks poisoned.
    _producer, _packages = _contract_fixture(tmp_path, engine_id)

    def forbidden(*_args: object, **_kwargs: object) -> object:
        raise AssertionError("shared kamerton_smoke.source_inputs must not be called")

    for symbol in (
        "python_project_inputs",
        "verified_input_tree",
        "verify_input_tree_object",
        "untracked_input_candidates",
        "project_consumed_versions",
        "input_tree_file",
        "input_tree_paths",
        "tracked_input_paths",
    ):
        monkeypatch.setattr(smoke_source_inputs, symbol, forbidden)
    # When: benchmark source binding captures and replays the Python engine source identity.
    binding = source_binding.capture_source_binding(
        tmp_path, engine_id, git_executable=_git_executable()
    )
    source_binding.verify_source_binding(tmp_path, tmp_path, engine_id, binding)
    # Then: benchmark computes the exact Git tree and consumed versions independently.
    assert (
        isinstance(binding["source_tree"], str) and len(binding["source_tree"]) == _SHA1_HEX_LENGTH
    )
    assert binding["spec_versions"] == {"synthetic_fixture": "TEST_ONLY_synthetic_v1"}


@pytest.mark.parametrize(
    "engine_id",
    ("python_jax", "python_iree", "python_triton"),
    ids=("python-jax", "python-iree", "python-triton"),
)
def test_should_build_engine_free_runtime_query_when_python_engine_is_selected(
    engine_id: str,
) -> None:
    # Given: a runtime query for one admitted Python engine.
    query = RuntimeQuery(
        Path("/synthetic/repo"), Path("/synthetic/python/bin/python"), engine_id, {}
    )
    # When: runtime_query_argv constructs the interpreter probe command.
    argv = runtime_query_argv(query)
    script = argv[-1]
    # Then: the query script uses stdlib metadata and never imports or names any engine module.
    assert argv[-2] == "-c"
    assert "importlib.metadata" in script
    for token in _FORBIDDEN_ENGINE_TOKENS:
        assert token not in script
    for package_name in cast(tuple[str, ...], _ENGINE_SPECS[engine_id]["packages"]):
        assert package_name in script


@pytest.mark.parametrize(
    "engine_id",
    ("python_jax", "python_iree", "python_triton"),
    ids=("python-jax", "python-iree", "python-triton"),
)
def test_should_execute_runtime_query_when_no_engine_packages_exist_on_sys_path(
    tmp_path: Path, engine_id: str
) -> None:
    # Given: a synthetic site directory with only dist-info metadata and minimal jax/torch stubs.
    site_dir = tmp_path / "site"
    site_dir.mkdir()
    spec = _ENGINE_SPECS[engine_id]
    packages = cast(tuple[str, ...], spec["packages"])
    extras = cast(tuple[tuple[str, str], ...], spec["extra_toolchain"])
    dist_versions: dict[str, str] = {
        **dict.fromkeys(packages, "1.2.3"),
        **{
            extra_name: extra_version
            for extra_name, extra_version in extras
            if extra_name not in {"CPython", "HIP"}
        },
    }
    for dist_name, dist_version in dist_versions.items():
        dist_dir = site_dir / f"{dist_name.replace('-', '_')}-{dist_version}.dist-info"
        dist_dir.mkdir()
        (dist_dir / "METADATA").write_text(
            f"Metadata-Version: 2.1\nName: {dist_name}\nVersion: {dist_version}\n",
            encoding="utf-8",
        )
    if engine_id == "python_jax":
        (site_dir / "jax.py").write_text('__version__ = "1.2.3"\n', encoding="utf-8")
    elif engine_id == "python_triton":
        torch_dir = site_dir / "torch"
        torch_dir.mkdir()
        (torch_dir / "__init__.py").write_text(
            'from . import version\n__version__ = "1.2.3"\n', encoding="utf-8"
        )
        (torch_dir / "version.py").write_text('hip = "7.14.0"\n', encoding="utf-8")
    query = RuntimeQuery(tmp_path, Path(sys.executable), engine_id, {"PYTHONPATH": str(site_dir)})
    argv = runtime_query_argv(query)
    # When: running the query command under isolated site-free Python with zero kamerton_* packages.
    completed = subprocess.run(
        [
            sys.executable,
            "-S",
            "-c",
            f"import sys; sys.path.insert(0, {str(site_dir)!r})\n{argv[-1]}",
        ],
        capture_output=True,
        check=False,
        timeout=LOAD_SAFE_SUBPROCESS_TIMEOUT_SECONDS,
    )
    assert completed.returncode == 0, completed.stderr.decode("utf-8", errors="replace")
    observed = parse_json_bytes(completed.stdout, "observed interpreter facts")
    # Then: output contains benchmark-required packages and toolchain without any engine import.
    assert set(observed) == {"packages", "toolchain"}
    observed_packages = [
        require_object(item, "pkg")["name"] for item in require_array(observed["packages"], "pkgs")
    ]
    assert observed_packages == list(packages)


@pytest.mark.parametrize(
    "engine_id",
    ("python_jax", "python_iree", "python_triton"),
    ids=("python-jax", "python-iree", "python-triton"),
)
@pytest.mark.parametrize(
    "fault",
    (
        "omit-package",
        "foreign-package",
        "missing-cpython",
        "wrong-cpython-version",
        "malformed-cpython-version",
        "wrong-lock-path",
        "wrong-implementation",
        "wrong-source-roots",
        "wrong-absence-reason",
    ),
    ids=(
        "omit-package",
        "foreign-package",
        "missing-cpython",
        "wrong-cpython-version",
        "malformed-cpython-version",
        "wrong-lock-path",
        "wrong-implementation",
        "wrong-source-roots",
        "wrong-absence-reason",
    ),
)
def test_should_refuse_python_runtime_contract_violation_when_engine_claims_drift(
    tmp_path: Path, engine_id: str, fault: str
) -> None:
    # Given: a complete benchmark-contract producer fixture mutated in one contract field.
    producer, packages = _contract_fixture(tmp_path, engine_id)
    mutated_producer = copy.deepcopy(producer)
    mutated_packages = copy.deepcopy(packages)
    if fault == "omit-package":
        dropped = require_object(mutated_packages.pop(0), "dropped")["name"]
        mutated_producer["toolchain"] = [
            row
            for row in require_array(mutated_producer["toolchain"], "toolchain")
            if require_object(row, "row")["name"] != dropped
        ]
    elif fault == "foreign-package":
        mutated_packages = [{"name": "test-package", "version": "1.0.0"}]
        mutated_producer["toolchain"] = [
            {"name": "CPython", "version": "3.14.0"},
            {"name": "test-package", "version": "1.0.0"},
        ]
    elif fault == "missing-cpython":
        mutated_producer["toolchain"] = [
            row
            for row in require_array(mutated_producer["toolchain"], "toolchain")
            if require_object(row, "row")["name"] != "CPython"
        ]
    elif fault in {"wrong-cpython-version", "malformed-cpython-version"}:
        bad_version = "3.11.0" if fault == "wrong-cpython-version" else "3.14.x"
        for row in require_array(mutated_producer["toolchain"], "toolchain"):
            item = require_object(row, "row")
            if item["name"] == "CPython":
                item["version"] = bad_version
    elif fault == "wrong-lock-path":
        extra_lock = tmp_path / "requirements/extra.lock.txt"
        extra_lock.write_bytes(b"extra lock\n")
        mutated_producer["dependency_locks"] = {
            "files": [
                {"path": "requirements/extra.lock.txt", "sha256": sha256_bytes(b"extra lock\n")}
            ],
            "absence_reason": None,
        }
    elif fault == "wrong-implementation":
        require_object(mutated_producer["implementation"], "impl")["projection_id"] = "other"
    elif fault == "wrong-source-roots":
        require_object(mutated_producer["source"], "source")["roots"] = ["src/python/other"]
    else:
        require_object(mutated_producer["build_artifacts"], "build")["absence_reason"] = "other"
    # When: capturing the runtime identity against the benchmark contract.
    with pytest.raises(BenchmarkError) as caught:
        capture_runtime_identity(tmp_path, Path(sys.executable), mutated_producer, mutated_packages)
    # Then: capture refuses the drifted engine claim with BENCH_RUNTIME_IDENTITY.
    assert caught.value.code == "BENCH_RUNTIME_IDENTITY"


@pytest.mark.parametrize(
    "missing_entry",
    ("HIP", "amd-torch-device-synthetic", "rocm-sdk-device-synthetic"),
    ids=("missing-hip", "missing-amd-torch-device", "missing-rocm-sdk-device"),
)
def test_should_refuse_triton_toolchain_when_hip_or_device_package_is_missing(
    tmp_path: Path, missing_entry: str
) -> None:
    # Given: a python_triton producer missing HIP or one required ROCm device package prefix.
    producer, packages = _contract_fixture(tmp_path, "python_triton")
    producer["toolchain"] = [
        row
        for row in require_array(producer["toolchain"], "toolchain")
        if require_object(row, "row")["name"] != missing_entry
    ]
    # When: capturing the runtime identity for python_triton.
    with pytest.raises(BenchmarkError) as caught:
        capture_runtime_identity(tmp_path, Path(sys.executable), producer, packages)
    # Then: benchmark capture refuses the incomplete toolchain.
    assert caught.value.code == "BENCH_RUNTIME_IDENTITY"


def test_should_assemble_and_verify_query_receipt_when_only_interpreter_facts_are_returned(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: a child stdout carrying only interpreter-observed packages and toolchain (no producer).
    producer, packages = _contract_fixture(tmp_path, "python_jax")
    payload = canonical_json_bytes({"packages": packages, "toolchain": producer["toolchain"]})
    child_result = ProcessResult(
        321,
        0,
        None,
        False,
        TerminationStage.NONE,
        1,
        True,
        CapturedStream(payload, len(payload), sha256_bytes(payload), False),
        CapturedStream(b"", 0, sha256_bytes(b""), False),
    )
    monkeypatch.setattr(interpreted_runtime, "run_direct_child", lambda *_args: child_result)
    log_dir = tmp_path / "build/runtime-query"
    query = RuntimeQuery(tmp_path, Path(sys.executable), "python_jax", {}, log_dir)
    # When: query_runtime_identity runs and receipt replay authenticates the retained stdout.
    identity = query_runtime_identity(query)
    verify_runtime_producer(identity, producer)
    binding: JsonObject = {
        "repository_root": str(tmp_path),
        "engine_id": "python_jax",
        "argv": [str(Path(sys.executable)), "-m", "kamerton_jax.runner"],
        "environment": {
            "KAMERTON_SOURCE_TREE": str(identity["source_tree"]),
        },
    }
    verify_runtime_query_receipt(log_dir, binding, identity)
    # Then: tampered engine producer with dropped package is refused by verify_runtime_producer.
    tampered = copy.deepcopy(producer)
    tampered["toolchain"] = require_array(tampered["toolchain"], "toolchain")[1:]
    with pytest.raises(BenchmarkError) as caught:
        verify_runtime_producer(identity, tampered)
    assert caught.value.code == "BENCH_RUNTIME_IDENTITY"
    # Verify stdout json has no engine-assembled producer blob.
    assert json.loads((log_dir / "stdout").read_text(encoding="utf-8")) == {
        "packages": packages,
        "toolchain": producer["toolchain"],
    }
