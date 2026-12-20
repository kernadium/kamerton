"""Explicit --standalone-cpu-build isolation, ROCm preflight, replay, and non-publishability."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from contextlib import closing
from pathlib import Path
from typing import cast

import pytest
from kamerton_benchmark import cli as benchmark_cli
from kamerton_benchmark.compiler_inputs.rust import (
    CompilerInputContext,
    verified_native_producer,
)
from kamerton_benchmark.forward_session import route_outputs
from kamerton_benchmark.forward_session.parameters import SESSION_BASIS
from kamerton_benchmark.jsonio import (
    BenchmarkError,
    JsonObject,
    JsonValue,
    canonical_json_bytes,
    validate_public_document,
)
from kamerton_benchmark.measurement.measurement_build import (
    _build_command_environment_matches,
    build_configuration,
    registered_build_commands,
)
from kamerton_benchmark.measurement.measurement_inputs import (
    _verify_build_binding,
    _verify_native_executable,
)
from kamerton_benchmark.measurement.measurement_report import RAW_SCHEMA, REPORT_SCHEMA
from kamerton_benchmark.publication.assessment import (
    assess_documents,
    is_standalone_cpu_build,
    refuse_standalone_cpu_build,
)
from kamerton_benchmark.publication.public_rows.checks import (
    PreviewEligibilityOptions,
    check_preview_eligibility,
)
from kamerton_benchmark.route_runner.runner import RouteRunOptions, run_routes
from kamerton_benchmark.runtime.source_binding import declared_source_inputs
from kamerton_benchmark.runtime.standalone_cpu_build import (
    MOJO_STANDALONE_CPU_OUTPUT,
    STANDALONE_CPU_BUILD_FIELD,
    effective_standalone_cpu_build,
    standalone_cpu_flag,
    verify_standalone_cpu_flag_allowed,
)
from kamerton_benchmark.storage.store import FileStore
from kamerton_build.shared_tools import JULIA_ROCM_WORK_DEPOT, JULIA_WORK_DEPOT
from kamerton_quality.coverage_execution.coverage_environment_hosts import (
    selected_test_executable,
    stage_test_git_executable,
)
from kamerton_smoke.rust_source_inputs import RECEIPT_SCHEMA

_ROOT = Path(__file__).resolve().parents[4]


def _copy_specs(root: Path, *paths: str) -> None:
    for relative in paths:
        destination = root / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(_ROOT / relative, destination)


def _execution_from_plan(plan_name: str) -> JsonObject:
    document = json.loads((_ROOT / "benchmarks/plans" / f"{plan_name}.json").read_bytes())
    return cast(JsonObject, document["requested_execution"])


def _minimal_benchmark_docs(*, standalone_cpu: bool) -> tuple[JsonObject, JsonObject, JsonObject]:
    digests: JsonObject = {"MEAS-001": "a" * 64, "SCEN-001": "b" * 64}
    binding: JsonObject = {
        "engine_id": "rust_burn",
        "build_configuration": {"optimized": True, "instrumented_or_debug": False},
        **({STANDALONE_CPU_BUILD_FIELD: True} if standalone_cpu else {}),
    }
    raw: JsonObject = {
        "schema": RAW_SCHEMA,
        "decision_digests": digests,
        "measurement_parameters": {"fitness": {}, "measurement_basis": SESSION_BASIS},
        "binding": binding,
    }
    report: JsonObject = {
        "schema": REPORT_SCHEMA,
        "report_kind": "benchmark",
        "qualification": "qualified",
        "measured_workload_evidence_bound": True,
        "repeatability": {"status": "matched"},
        "reason": None,
    }
    return raw, report, digests


def test_should_refuse_stale_mixed_binary_and_aliases_when_standalone_cpu_outputs_resolve(
    tmp_path: Path,
) -> None:
    # Given: a repository containing only mixed shipping outputs for rust_burn and mojo.
    root = tmp_path / "repo"
    _copy_specs(
        root,
        "spec/quality-gates.json",
        "spec/mojo-package-layout.json",
        "src/mojo/Makefile",
        "src/mojo/quality-gates.mk",
        "src/rust/Cargo.lock",
    )
    mixed_rust = root / "build/rust/x86_64-unknown-linux-gnu/release/kamerton-engine-rust_burn"
    mixed_rust.parent.mkdir(parents=True)
    mixed_rust.write_bytes(b"mixed-rust")
    mixed_mojo = root / "build/mojo/quality-gates/kamerton-engine-mojo"
    mixed_mojo.parent.mkdir(parents=True)
    mixed_mojo.write_bytes(b"mixed-mojo")
    cpu_rust = (
        root / "build/rust-burn-cpu/x86_64-unknown-linux-gnu/release/kamerton-engine-rust_burn"
    )
    cpu_mojo = root / MOJO_STANDALONE_CPU_OUTPUT
    # When: resolving standalone CPU outputs before distinct binaries exist.
    with pytest.raises(BenchmarkError, match="build the engine"):
        route_outputs.rust_executable(root, "rust_burn", standalone_cpu=True)
    with pytest.raises(BenchmarkError, match="standalone CPU"):
        route_outputs.mojo_outputs(root, standalone_cpu=True)
    # Then: symlink and hardlink aliases refuse while distinct regular binaries resolve cleanly.
    cpu_rust.parent.mkdir(parents=True)
    cpu_mojo.parent.mkdir(parents=True)
    for alias_kind in ("symlink", "hardlink"):
        for candidate, mixed in ((cpu_rust, mixed_rust), (cpu_mojo, mixed_mojo)):
            if candidate.exists() or candidate.is_symlink():
                candidate.unlink()
            if alias_kind == "symlink":
                candidate.symlink_to(mixed)
            else:
                os.link(mixed, candidate)
        with pytest.raises(BenchmarkError) as rust_error:
            route_outputs.rust_executable(root, "rust_burn", standalone_cpu=True)
        with pytest.raises(BenchmarkError) as mojo_error:
            route_outputs.mojo_outputs(root, standalone_cpu=True)
        assert rust_error.value.code == "BENCH_ENGINE_BUILD"
        assert mojo_error.value.code == "BENCH_ENGINE_BUILD"
    # Distinct regular standalone CPU binaries resolve cleanly to their isolated paths.
    cpu_rust.unlink()
    cpu_mojo.unlink()
    cpu_rust.write_bytes(b"standalone-cpu-rust")
    cpu_mojo.write_bytes(b"standalone-cpu-mojo")
    assert route_outputs.rust_executable(root, "rust_burn", standalone_cpu=True) == cpu_rust
    mojo_argv, mojo_outs, mojo_inputs = route_outputs.mojo_outputs(root, standalone_cpu=True)
    assert mojo_argv == [str(cpu_mojo)]
    assert [row["path"] for row in mojo_outs] == [MOJO_STANDALONE_CPU_OUTPUT.as_posix()]
    assert [row["path"] for row in mojo_inputs] == [
        "src/mojo/Makefile",
        "src/mojo/quality-gates.mk",
    ]


def test_should_refuse_swapped_receipts_and_attest_mojo_when_standalone_cpu_verified(
    tmp_path: Path,
) -> None:
    # Given: mixed and standalone CPU build commands for rust_burn and mojo.
    root = tmp_path / "repo"
    _copy_specs(root, "spec/quality-gates.json", "spec/rust-package-layout.json")
    mixed_cmd = registered_build_commands(root, "rust_burn", standalone_cpu=False)[0]
    standalone_cmd = registered_build_commands(root, "rust_burn", standalone_cpu=True)[0]
    receipt_dir = root / "build/rust-source/rust_burn"
    receipt_dir.mkdir(parents=True)

    def write_receipt(path: Path, argv: JsonValue) -> None:
        document: JsonObject = {
            "schema": RECEIPT_SCHEMA,
            "engine_id": "rust_burn",
            "build_index": 0,
            "argv": argv,
            "source_tree": "a" * 40,
            "compiler_inputs": [],
            "files": {},
        }
        path.write_bytes(canonical_json_bytes(document))

    # When: mixed receipt is placed at the standalone CPU path and vice versa.
    write_receipt(receipt_dir / "standalone-cpu-build-0-compiler-inputs.json", mixed_cmd)
    write_receipt(receipt_dir / "build-0-compiler-inputs.json", standalone_cmd)
    # Then: both directions fail closed on receipt argv mismatch.
    with pytest.raises(BenchmarkError) as standalone_error:
        verified_native_producer(root, "rust_burn", CompilerInputContext(standalone_cpu=True))
    with pytest.raises(BenchmarkError) as mixed_error:
        verified_native_producer(root, "rust_burn", CompilerInputContext(standalone_cpu=False))
    assert standalone_error.value.code == "BENCH_MEAS_BUILD"
    assert mixed_error.value.code == "BENCH_MEAS_BUILD"
    # Mojo Release-cpu is attested optimized ONLY when standalone_cpu=True.
    mojo_standalone = registered_build_commands(root, "mojo", standalone_cpu=True)
    configuration = build_configuration(mojo_standalone, measured=True, standalone_cpu=True)
    assert configuration["optimized"] is True and configuration["instrumented_or_debug"] is False
    with pytest.raises(BenchmarkError) as ordinary_error:
        build_configuration(mojo_standalone, measured=True, standalone_cpu=False)
    assert ordinary_error.value.code == "BENCH_MEAS_BUILD"
    mojo_paths, _ = declared_source_inputs(_ROOT, "mojo", standalone_cpu=True)
    assert "src/mojo/quality-gates.mk" in mojo_paths


def test_should_refuse_publication_before_and_after_replay_when_built_with_standalone_cpu() -> None:
    # Given: an otherwise passing benchmark raw/report pair with vs without standalone_cpu_build.
    clean_raw, report, digests = _minimal_benchmark_docs(standalone_cpu=False)
    standalone_raw, _, _ = _minimal_benchmark_docs(standalone_cpu=True)
    # When: assessing both pairs and checking preview eligibility under all override flags.
    clean_assessment = assess_documents(clean_raw, report, digests)
    standalone_assessment = assess_documents(standalone_raw, report, digests)
    clean_pub09 = next(
        row for row in cast(list[JsonObject], clean_assessment["criteria"]) if row["id"] == "PUB-09"
    )
    standalone_pub09 = next(
        row
        for row in cast(list[JsonObject], standalone_assessment["criteria"])
        if row["id"] == "PUB-09"
    )
    # Then: clean passes PUB-09; standalone CPU fails PUB-09 and is refused even with allow_failed.
    assert is_standalone_cpu_build(clean_raw) is False
    assert is_standalone_cpu_build(standalone_raw) is True
    assert clean_pub09["status"] == "passed"
    assert standalone_pub09["status"] == "failed"
    assert standalone_pub09["code"] == "BENCH_STANDALONE_CPU_BUILD"
    assert "--standalone-cpu-build" in str(standalone_pub09["detail"])
    assert standalone_assessment["publishable"] is False
    with pytest.raises(BenchmarkError, match="--standalone-cpu-build") as direct_error:
        refuse_standalone_cpu_build(standalone_raw)
    assert direct_error.value.code == "BENCH_PUBLICATION_INELIGIBLE"
    for allow_failed in (False, True):
        with pytest.raises(BenchmarkError, match="--standalone-cpu-build") as preview_error:
            check_preview_eligibility(
                standalone_assessment,
                standalone_raw,
                report,
                "forward",
                options=PreviewEligibilityOptions(allow_failed_checks=allow_failed),
            )
        assert preview_error.value.code == "BENCH_PUBLICATION_INELIGIBLE"


def test_should_refuse_swapped_commands_outputs_or_julia_depots_when_replaying_build_binding(
    tmp_path: Path,
) -> None:
    # Given: a retained route-inputs tree with spec/quality-gates.json and swapped build bindings.
    bundle = tmp_path / "bundle"
    retained = bundle / "route-inputs"
    _copy_specs(retained, "spec/quality-gates.json")
    mixed_mojo = registered_build_commands(retained, "mojo", standalone_cpu=False)
    standalone_mojo = registered_build_commands(retained, "mojo", standalone_cpu=True)
    base_source: JsonObject = {
        "source_commit": "a" * 40,
        "source_tree": "b" * 40,
        "source_object_format": "sha1",
        "source_input_paths": ["src/mojo/Makefile"],
        "spec_versions": {},
        "file_format_versions": {},
        "protocol_versions": {},
    }
    swapped_standalone: JsonObject = {
        **base_source,
        "engine_id": "mojo",
        "standalone_cpu_build": True,
        "build_commands": mixed_mojo,
        "build_configuration": {**base_source, "optimized": True, "instrumented_or_debug": False},
    }
    swapped_ordinary: JsonObject = {
        **base_source,
        "engine_id": "mojo",
        "build_commands": standalone_mojo,
        "build_configuration": {**base_source, "optimized": True, "instrumented_or_debug": False},
    }
    # When: replaying swapped commands, swapped native outputs, and Julia build depot env.
    for binding in (swapped_standalone, swapped_ordinary):
        with pytest.raises(BenchmarkError, match="build commands differ") as binding_error:
            _verify_build_binding(bundle, binding, measured=True, timeout_seconds=60)
        assert binding_error.value.code == "BENCH_ENGINE_BUILD"
    # Then: mismatched commands, outputs, and ROCm depots are all refused.
    digest = "c" * 64
    for engine_id, standalone_flag, wrong_rel in (
        ("mojo", True, "build/mojo/quality-gates/kamerton-engine-mojo"),
        ("mojo", False, MOJO_STANDALONE_CPU_OUTPUT.as_posix()),
        (
            "rust_burn",
            True,
            "build/rust/x86_64-unknown-linux-gnu/release/kamerton-engine-rust_burn",
        ),
        (
            "rust_burn",
            False,
            "build/rust-burn-cpu/x86_64-unknown-linux-gnu/release/kamerton-engine-rust_burn",
        ),
    ):
        bad_binding: JsonObject = {
            "engine_id": engine_id,
            "repository_root": str(tmp_path),
            "argv": [str(tmp_path / wrong_rel)],
            "build_outputs": [{"path": wrong_rel, "byte_count": 4, "sha256": digest}],
            "executable_byte_count": 4,
            "executable_sha256": digest,
        }
        with pytest.raises(BenchmarkError) as executable_error:
            _verify_native_executable(bad_binding, standalone_cpu=standalone_flag)
        assert executable_error.value.code == "BENCH_ENGINE_EXECUTABLE"
    # Standalone Julia build env records ONLY CPU JULIA_DEPOT_PATH (no ROCm depot variable).
    cpu_depot = f"{tmp_path / JULIA_WORK_DEPOT}:{tmp_path}/shared"
    rocm_depot = f"{tmp_path / JULIA_ROCM_WORK_DEPOT}:{tmp_path}/shared"
    julia_standalone_binding: JsonObject = {
        "engine_id": "julia",
        "repository_root": str(tmp_path),
        "standalone_cpu_build": True,
        "environment": {"JULIA_DEPOT_PATH": cpu_depot, "PATH": "/usr/bin"},
    }
    assert _build_command_environment_matches(
        {"JULIA_DEPOT_PATH": cpu_depot, "PATH": "/usr/bin"}, julia_standalone_binding
    )
    assert not _build_command_environment_matches(
        {
            "JULIA_DEPOT_PATH": cpu_depot,
            "KAMERTON_JULIA_ROCM_DEPOT_PATH": rocm_depot,
            "PATH": "/usr/bin",
        },
        julia_standalone_binding,
    )


def test_should_parse_cli_flags_and_refuse_direct_routes_when_standalone_cpu_requested() -> None:
    # Given: benchmark CLI parser and pure-CPU / GPU route plans.
    parser = benchmark_cli._create_parser()
    prepare_default = parser.parse_args(
        ["prepare-session-plan", "--settings", "s.json", "--lock", "/tmp/l"]
    )
    prepare_flag = parser.parse_args(
        [
            "prepare-session-plan",
            "--settings",
            "s.json",
            "--lock",
            "/tmp/l",
            "--standalone-cpu-build",
        ]
    )
    observe_flag = parser.parse_args(
        [
            "observe-session-runtime",
            "--settings",
            "s.json",
            "--lock",
            "/tmp/l",
            "--standalone-cpu-build",
        ]
    )
    run_flag = parser.parse_args(
        ["run-routes", "--route", "mojo-cpu", "--dry-run", "--standalone-cpu-build"]
    )
    assert prepare_default.standalone_cpu_build is False
    assert prepare_flag.standalone_cpu_build is True
    assert observe_flag.standalone_cpu_build is True
    assert run_flag.standalone_cpu_build is True
    # When: validating GPU, pure-CPU, and malformed standalone_cpu_build flags directly.
    dotnet_execution = _execution_from_plan("dotnet-educational-forward-session")
    gpu_execution = _execution_from_plan("rust-burn-rocm-forward-session")
    with pytest.raises(BenchmarkError, match="no standalone CPU build recipe") as pure_error:
        effective_standalone_cpu_build(
            _ROOT, "dotnet_educational", dotnet_execution, requested=True
        )
    with pytest.raises(BenchmarkError) as gpu_error:
        effective_standalone_cpu_build(_ROOT, "rust_burn", gpu_execution, requested=True)
    with pytest.raises(BenchmarkError) as flag_error:
        standalone_cpu_flag({STANDALONE_CPU_BUILD_FIELD: False})
    with pytest.raises(BenchmarkError) as disallowed_error:
        verify_standalone_cpu_flag_allowed(
            _ROOT, "rust_burn", gpu_execution, {STANDALONE_CPU_BUILD_FIELD: True}
        )
    # Then: every unsupported route or invalid flag fails closed with the expected code.
    assert pure_error.value.code == "BENCH_ARGUMENTS"
    assert gpu_error.value.code == "BENCH_ARGUMENTS"
    assert flag_error.value.code == "BENCH_ROUTE_INPUT"
    assert disallowed_error.value.code == "BENCH_ENGINE_BUILD"


def test_should_mark_valid_routes_and_refuse_invalid_when_run_routes_uses_standalone_cpu(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # Given: a dry-run state store over the live route registry.
    with closing(FileStore(tmp_path / "state")) as store:
        # When: run_routes runs on standalone-capable routes, ordinary routes, and bad selections.
        summary = run_routes(
            _ROOT,
            store,
            RouteRunOptions(
                routes=("mojo-cpu", "rust-burn-cpu"),
                dry_run=True,
                standalone_cpu_build=True,
            ),
        )
        captured = capsys.readouterr()
        # Then: standalone routes warn and mark summary entries; unsupported selections refuse.
        assert "NOT PUBLISHABLE: route mojo-cpu runs with --standalone-cpu-build" in captured.err
        assert (
            "NOT PUBLISHABLE: route rust-burn-cpu runs with --standalone-cpu-build" in captured.err
        )
        assert summary["kind"] == "run_routes"
        entries = cast(list[JsonObject], summary["routes"])
        assert all(entry.get(STANDALONE_CPU_BUILD_FIELD) is True for entry in entries)
        validate_public_document(
            _ROOT,
            "command-envelope.schema.json",
            {
                "schema": benchmark_cli.COMMAND_SCHEMA,
                "command": "run-routes",
                "status": "success",
                "data": summary,
                "errors": [],
            },
        )
        ordinary = run_routes(_ROOT, store, RouteRunOptions(routes=("mojo-cpu",), dry_run=True))
        assert STANDALONE_CPU_BUILD_FIELD not in cast(list[JsonObject], ordinary["routes"])[0]
        with pytest.raises(BenchmarkError, match="GPU routes") as runner_gpu_error:
            run_routes(
                _ROOT, store, RouteRunOptions(device="gpu", dry_run=True, standalone_cpu_build=True)
            )
        assert runner_gpu_error.value.code == "BENCH_ARGUMENTS"
        for bad_routes in ((), ("dotnet-educational",)):
            with pytest.raises(
                BenchmarkError, match="standalone CPU build recipe"
            ) as runner_pure_error:
                run_routes(
                    _ROOT,
                    store,
                    RouteRunOptions(
                        device="cpu",
                        routes=bad_routes,
                        dry_run=True,
                        standalone_cpu_build=True,
                    ),
                )
            assert runner_pure_error.value.code == "BENCH_ARGUMENTS"


def _commit_mojo_replay_tree(repo: Path, message: str, git_executable: str) -> str:
    git_env = {
        **os.environ,
        "GIT_AUTHOR_NAME": "control",
        "GIT_AUTHOR_EMAIL": "control@example.invalid",
        "GIT_COMMITTER_NAME": "control",
        "GIT_COMMITTER_EMAIL": "control@example.invalid",
    }
    subprocess.run(
        [git_executable, "add", "."], cwd=repo, env=git_env, check=True, capture_output=True
    )
    subprocess.run(
        [git_executable, "commit", "-qm", message],
        cwd=repo,
        env=git_env,
        check=True,
        capture_output=True,
    )
    return subprocess.check_output(
        [git_executable, "rev-parse", "HEAD^{tree}"], cwd=repo, env=git_env, text=True
    ).strip()


def test_should_validate_mojo_standalone_and_legacy_layouts_when_replayed_from_git_trees(
    tmp_path: Path,
) -> None:
    # Given: a self-contained Git repository carrying live Mojo shipping and standalone inputs.
    git_executable = Path(selected_test_executable(_ROOT, "git")).resolve(strict=True)
    git_bin = str(git_executable)
    repo = tmp_path / "mojo-replay"
    repo.mkdir()
    subprocess.run([git_bin, "init", "-q"], cwd=repo, check=True, capture_output=True)
    live_shipping, _ = declared_source_inputs(_ROOT, "mojo", standalone_cpu=False)
    live_standalone, _ = declared_source_inputs(_ROOT, "mojo", standalone_cpu=True)
    for relative in sorted({*live_shipping, *live_standalone}):
        destination = repo / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(_ROOT / relative, destination)
    modern_tree = _commit_mojo_replay_tree(repo, "modern-six-key", git_bin)
    layout_path = repo / "spec/mojo-package-layout.json"
    registry_path = repo / "spec/quality-gates.json"
    modern_layout = json.loads(layout_path.read_bytes())
    modern_registry = json.loads(registry_path.read_bytes())
    legacy_layout = json.loads(json.dumps(modern_layout))
    del legacy_layout["consumed_inputs"]["mojo"]["standalone_cpu_static_paths"]
    legacy_registry = json.loads(json.dumps(modern_registry))
    for row in legacy_registry["components"]:
        if row["component_id"] == "mojo":
            row["development"].pop("standalone_cpu_gates", None)
    layout_path.write_bytes(canonical_json_bytes(legacy_layout))
    modern_missing_sixth = _commit_mojo_replay_tree(repo, "modern-missing-sixth", git_bin)
    empty_standalone_registry = json.loads(json.dumps(modern_registry))
    for row in empty_standalone_registry["components"]:
        if row["component_id"] == "mojo":
            row["development"]["standalone_cpu_gates"] = {}
    registry_path.write_bytes(canonical_json_bytes(empty_standalone_registry))
    empty_standalone_five_key = _commit_mojo_replay_tree(repo, "empty-standalone-five-key", git_bin)
    registry_path.write_bytes(canonical_json_bytes(legacy_registry))
    legacy_tree = _commit_mojo_replay_tree(repo, "legacy-five-key", git_bin)
    layout_path.write_bytes(canonical_json_bytes(modern_layout))
    legacy_six_key = _commit_mojo_replay_tree(repo, "legacy-six-key", git_bin)
    stage_test_git_executable(repo, {"PATH": str(git_executable.parent)})
    # When: declared_source_inputs replays modern, legacy, and mismatched Git trees.
    replayed_shipping, _ = declared_source_inputs(
        repo, "mojo", source_tree=modern_tree, standalone_cpu=False
    )
    replayed_standalone, _ = declared_source_inputs(
        repo, "mojo", source_tree=modern_tree, standalone_cpu=True
    )
    replayed_legacy, _ = declared_source_inputs(
        repo, "mojo", source_tree=legacy_tree, standalone_cpu=False
    )
    # Then: modern shipping/standalone and legacy 5-key shipping pass; every mismatch refuses.
    assert replayed_shipping == live_shipping
    assert replayed_standalone == live_standalone
    assert replayed_legacy == live_shipping
    assert "tools/test-harness/src/kamerton_smoke/mojo_standalone_recipe.py" in replayed_standalone
    assert (
        "tools/test-harness/src/kamerton_smoke/mojo_standalone_recipe.py" not in replayed_shipping
    )
    with pytest.raises(ValueError, match="not declared by this tree's quality registry"):
        declared_source_inputs(repo, "mojo", source_tree=legacy_tree, standalone_cpu=True)
    with pytest.raises(ValueError, match="empty or malformed"):
        declared_source_inputs(
            repo, "mojo", source_tree=empty_standalone_five_key, standalone_cpu=False
        )
    with pytest.raises(ValueError, match="actual build meanings"):
        declared_source_inputs(repo, "mojo", source_tree=modern_missing_sixth, standalone_cpu=False)
    with pytest.raises(ValueError, match="actual build meanings"):
        declared_source_inputs(repo, "mojo", source_tree=modern_missing_sixth, standalone_cpu=True)
    with pytest.raises(ValueError, match="actual build meanings"):
        declared_source_inputs(repo, "mojo", source_tree=legacy_six_key, standalone_cpu=False)
