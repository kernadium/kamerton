"""Positive end-to-end prepare -> stage -> job -> manifest -> resume joins for standalone CPU."""

from __future__ import annotations

import hashlib
import os
import shutil
import subprocess
from contextlib import closing
from pathlib import Path
from typing import cast

import pytest
from benchmark_adaptive_worker_support import stub_build
from kamerton_benchmark.forward_session import plan_preparation, route_outputs
from kamerton_benchmark.forward_session.plan_preparation import (
    PreparationOptions,
    prepare_session_plan,
)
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
from kamerton_benchmark.machine.machine_identity import observe_source_checkout
from kamerton_benchmark.measurement import measurement_routes
from kamerton_benchmark.measurement.measurement_build import registered_build_commands
from kamerton_benchmark.models import load_plan
from kamerton_benchmark.publication.assessment import assess_documents
from kamerton_benchmark.results.execution import run_job
from kamerton_benchmark.results.report import (
    CampaignContext,
    campaign_identity,
    expected_result_identity,
)
from kamerton_benchmark.results.verify import verify_result_bundle
from kamerton_benchmark.runtime.benchmark_source_tree import verified_input_tree
from kamerton_benchmark.runtime.runtime_identity import source_identity
from kamerton_benchmark.runtime.source_binding import declared_source_inputs
from kamerton_benchmark.runtime.standalone_cpu_build import (
    MOJO_STANDALONE_CPU_OUTPUT,
    STANDALONE_CPU_BUILD_FIELD,
)
from kamerton_benchmark.storage.store import FileStore
from kamerton_quality.coverage_execution.coverage_environment_hosts import (
    selected_test_executable,
    stage_test_git_executable,
)
from kamerton_smoke.rust_source_inputs import RECEIPT_SCHEMA

_ROOT = Path(__file__).resolve().parents[4]


def _git_executable() -> Path:
    return Path(selected_test_executable(_ROOT, "git")).resolve(strict=True)


def _git(repo: Path, *args: str) -> str:
    result = subprocess.run(
        [str(_git_executable()), "-C", str(repo), *args],
        check=True,
        capture_output=True,
        text=True,
    )
    return result.stdout.strip()


def _copy_into(repo: Path, *paths: str) -> None:
    for relative in paths:
        target = repo / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(_ROOT / relative, target)


def _copy_engine_docs(repo: Path) -> None:
    engines = load_json(repo / "spec/engines.json", "engines")
    for value in require_array(engines["engines"], "engines"):
        docs = require_object(require_object(value, "engine")["documentation"], "docs")
        for ref in docs.values():
            target = repo / require_string(ref, "doc path")
            if not target.exists():
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(_ROOT / require_string(ref, "doc path"), target)


def _init_committed_repo(repo: Path) -> None:
    _git(repo, "init", "-q")
    _git(repo, "config", "user.name", "Test User")
    _git(repo, "config", "user.email", "test@example.com")
    _git(repo, "add", ".")
    _git(repo, "commit", "-q", "-m", "initial")
    stage_test_git_executable(repo, {"PATH": str(_git_executable().parent)})


def _write_rust_receipt(
    repo: Path,
    receipt_rel: str,
    target_and_unit: tuple[str, str],
    argv: JsonValue,
    dep_sources: tuple[str, ...],
) -> tuple[str, tuple[str, ...]]:
    target_dir, unit_rel = target_and_unit
    unit_path = repo / unit_rel
    unit_path.parent.mkdir(parents=True, exist_ok=True)
    dep_content = "target.o: " + " ".join(dep_sources) + "\n"
    unit_path.write_text(dep_content, encoding="utf-8")
    build_inputs = sorted(
        [
            "spec/assets/consumed-versions.json",
            "spec/quality-gates.json",
            "spec/rust-package-layout.json",
        ]
    )
    dep_paths = [f"src/rust/{item}" for item in dep_sources]
    all_paths = tuple(sorted({*build_inputs, *dep_paths}, key=lambda item: item.encode("utf-8")))
    tree = verified_input_tree(repo, all_paths).tree
    files: JsonObject = {}
    for rel in all_paths:
        data = (repo / rel).read_bytes()
        files[rel] = {"byte_count": len(data), "sha256": hashlib.sha256(data).hexdigest()}
    receipt: JsonObject = {
        "schema": RECEIPT_SCHEMA,
        "engine_id": "rust_burn",
        "build_index": 0,
        "argv": argv,
        "repository_root": str(repo.resolve()),
        "workspace_root": "src/rust",
        "target_directory": target_dir,
        "source_tree": tree,
        "compiler_units": [{"path": unit_rel, "content": dep_content}],
        "build_inputs": cast(list[JsonValue], build_inputs),
        "files": files,
    }
    receipt_path = repo / receipt_rel
    receipt_path.parent.mkdir(parents=True, exist_ok=True)
    receipt_path.write_bytes(canonical_json_bytes(receipt))
    return tree, all_paths


def _convert_plan_to_build_kind(repo: Path, plan_rel: str) -> Path:
    """Keep the exact prepared route binding while switching report_kind to build."""
    plan_doc = load_json(repo / plan_rel, "prepared plan", canonical=True)
    plan_doc["report_kind"] = "build"
    build_plan_path = (repo / plan_rel).with_name("build-plan.json")
    build_plan_path.write_bytes(canonical_json_bytes(plan_doc))
    return build_plan_path


def _execute_and_resume_build_plan(
    repo: Path,
    store: FileStore,
    plan_path: Path,
) -> tuple[Path, JsonObject, JsonObject]:
    plan = load_plan(repo, plan_path)
    added, _changed = store.add_job(plan, expected_revision=0, client_request_id="add-standalone")
    job_id = require_string(added["job_id"], "job_id")
    job = next(item for item in store.jobs() if item.get("job_id") == job_id)
    first_attempt = store.begin_attempt(
        job_id, expected_revision=1, client_request_id="run-1", retry_abandoned=False
    )
    first_result = run_job(repo, store, job, first_attempt, retry_abandoned=False)
    bundles = require_array(first_result["result_bundles"], "bundles")
    bundle = store.root.resolve(strict=True) / require_string(bundles[0], "bundle")
    second_attempt = store.begin_attempt(
        job_id,
        expected_revision=int(str(store.load_queue()["revision"])),
        client_request_id="run-2",
        retry_abandoned=False,
    )
    resume_result = run_job(repo, store, job, second_attempt, retry_abandoned=False)
    return bundle, first_result, resume_result


def _stub_prepare_environment(monkeypatch: pytest.MonkeyPatch, *, no_rocm_dir: Path) -> None:
    monkeypatch.setattr(
        plan_preparation,
        "observe_sensor",
        lambda *_args, **_kwargs: {"status": "observed", "value": "performance"},
    )
    monkeypatch.setattr(
        plan_preparation,
        "_child_environment",
        lambda _root: {
            "PATH": "/usr/bin:/bin",
            "ROCM_PATH": str(no_rocm_dir),
            "OPENBLAS_NUM_THREADS": "1",
        },
    )
    monkeypatch.setattr(
        route_outputs,
        "dependency_witness",
        lambda _binary, record, _child: {
            "schema": "kamerton.dependency-witness/v1",
            "no_executable_relative_dependencies": True,
            "executable": record,
            "observations": [],
            "needed_libraries": [],
            "resolved_libraries": [],
        },
    )
    monkeypatch.setattr(measurement_routes, "_registered_build", stub_build)


def _stage_burn_repo(tmp_path: Path, *, with_stale_mixed: bool) -> tuple[Path, Path, str]:
    repo = tmp_path / "burn-repo"
    no_rocm = tmp_path / "absent-rocm"
    no_rocm.mkdir()
    _copy_into(
        repo,
        "spec/engines.json",
        "spec/quality-gates.json",
        "spec/rust-package-layout.json",
        "spec/assets/consumed-versions.json",
        "spec/decisions/MEAS-001.json",
        "spec/decisions/SCEN-001.json",
        "benchmarks/forward-session-settings.json",
        "benchmarks/tuning-choice-roots.json",
        "src/rust/Cargo.lock",
        "benchmarks/plans/rust-burn-cpu-forward-session.json",
        "benchmarks/profiles/network-1-batch1.json",
    )
    _copy_engine_docs(repo)
    (repo / "src/rust/burn/src").mkdir(parents=True)
    (repo / "src/rust/burn/src/lib.rs").write_text(
        "pub fn cpu_only() -> u32 { 1 }\n", encoding="utf-8"
    )
    (repo / "src/rust/burn/src/rocm_only.rs").write_text(
        "pub fn rocm_only() -> u32 { 2 }\n", encoding="utf-8"
    )
    _init_committed_repo(repo)
    standalone_cmd = registered_build_commands(repo, "rust_burn", standalone_cpu=True)[0]
    standalone_tree, _ = _write_rust_receipt(
        repo,
        "build/rust-source/rust_burn/standalone-cpu-build-0-compiler-inputs.json",
        ("build/rust-burn-cpu", "build/rust-burn-cpu/unit.d"),
        standalone_cmd,
        ("burn/src/lib.rs",),
    )
    if with_stale_mixed:
        mixed_cmd = registered_build_commands(repo, "rust_burn", standalone_cpu=False)[0]
        _write_rust_receipt(
            repo,
            "build/rust-source/rust_burn/build-0-compiler-inputs.json",
            ("build/rust", "build/rust/mixed-unit.d"),
            mixed_cmd,
            ("burn/src/lib.rs", "burn/src/rocm_only.rs"),
        )
    binary = repo / "build/rust-burn-cpu/x86_64-unknown-linux-gnu/release/kamerton-engine-rust_burn"
    binary.parent.mkdir(parents=True, exist_ok=True)
    binary.write_bytes(b"#!/bin/sh\n# " + standalone_tree.encode("ascii") + b"\n")
    binary.chmod(0o755)
    os.link(binary, binary.parent / "cargo-hardlink-alias")
    return repo, no_rocm, standalone_tree


@pytest.mark.parametrize(
    "with_stale_mixed",
    [
        pytest.param(False, id="standalone-receipt-only"),
        pytest.param(True, id="with-stale-mixed-receipt"),
    ],
)
def test_should_join_prepare_stage_job_manifest_and_resume_when_burn_uses_standalone_cpu(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    with_stale_mixed: bool,
) -> None:
    # Given: a clean committed Burn repo with NO ROCm, multiply-linked standalone CPU binary,
    # and either ONLY the standalone receipt or an additional stale/different mixed receipt.
    repo, no_rocm, standalone_tree = _stage_burn_repo(tmp_path, with_stale_mixed=with_stale_mixed)
    _stub_prepare_environment(monkeypatch, no_rocm_dir=no_rocm)
    # When: prepare_session_plan stages the multiply-linked output, run_job executes and resumes.
    with closing(FileStore(tmp_path / "state")) as store:
        prepared = prepare_session_plan(
            repo,
            Path("benchmarks/plans/rust-burn-cpu-forward-session.json"),
            (tmp_path / "machine.lock").resolve(),
            store,
            options=PreparationOptions(
                workload_profile=Path("benchmarks/profiles/network-1-batch1.json"),
                standalone_cpu_build=True,
            ),
        )
        plan_rel = require_string(
            require_object(prepared["correctness_plan"], "correctness plan")["path"],
            "correctness plan path",
        )
        build_plan = _convert_plan_to_build_kind(repo, plan_rel)
        bundle, first_result, resume_result = _execute_and_resume_build_plan(
            repo, store, build_plan
        )
    # Then: prepare -> stage -> job -> manifest -> verify -> resume all join on standalone source.
    raw = load_json(bundle / "raw.json", "raw", canonical=True)
    binding = require_object(raw["binding"], "binding")
    assert binding[STANDALONE_CPU_BUILD_FIELD] is True
    assert binding["source_tree"] == standalone_tree
    assert binding["registered_output_staging"]
    assert verify_result_bundle(bundle)["replay_status"] == "verified_byte_exact"
    assert first_result["completed_cell_ids"] and not first_result["skipped_cell_ids"]
    assert not resume_result["completed_cell_ids"] and resume_result["skipped_cell_ids"]
    checkout = observe_source_checkout(repo, "rust_burn", standalone_cpu=True)
    assert checkout["status"] == "observed" and checkout["consumed_tree"] == standalone_tree
    assessment = assess_documents(
        raw,
        load_json(bundle / "report.json", "report", canonical=True),
        require_object(raw["decision_digests"], "digests"),
    )
    assert assessment["publishable"] is False


def _stage_mojo_repo(tmp_path: Path) -> tuple[Path, Path, JsonObject, JsonObject]:
    repo = tmp_path / "mojo-repo"
    no_rocm = tmp_path / "absent-rocm"
    no_rocm.mkdir()
    ordinary_paths, _ = declared_source_inputs(_ROOT, "mojo", standalone_cpu=False)
    standalone_paths, _ = declared_source_inputs(_ROOT, "mojo", standalone_cpu=True)
    _copy_into(
        repo,
        *sorted(
            {
                *ordinary_paths,
                *standalone_paths,
                "spec/decisions/MEAS-001.json",
                "spec/decisions/SCEN-001.json",
                "benchmarks/forward-session-settings.json",
                "benchmarks/tuning-choice-roots.json",
                "benchmarks/plans/mojo-cpu-forward-session.json",
                "benchmarks/profiles/network-1-batch1.json",
            }
        ),
    )
    _copy_engine_docs(repo)
    (repo / ".gitignore").write_text("build/\n", encoding="utf-8")
    _init_committed_repo(repo)
    ordinary_source = source_identity(repo, engine_id="mojo", standalone_cpu=False)
    standalone_source = source_identity(repo, engine_id="mojo", standalone_cpu=True)
    binary = repo / MOJO_STANDALONE_CPU_OUTPUT
    binary.parent.mkdir(parents=True, exist_ok=True)
    binary.write_bytes(b"#!/bin/sh\n# " + str(standalone_source["source_tree"]).encode() + b"\n")
    binary.chmod(0o755)
    return repo, no_rocm, ordinary_source, standalone_source


def _expected_for_source(
    store: FileStore, job_id: str, plan_path: Path, repo: Path, source: JsonObject
) -> JsonObject:
    plan = load_plan(repo, plan_path)
    context = CampaignContext(
        campaign_identity(job_id, plan, store.directory_identity),
        job_id,
        store.directory_identity,
        (plan.cells[0].cell_id,),
        None,
        source,
    )
    return expected_result_identity(context, plan, plan.cells[0])


def test_should_join_source_identity_manifest_and_resume_when_mojo_uses_standalone_cpu(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: a committed temporary Mojo repo with distinct ordinary vs standalone CPU closures,
    # a standalone-built Mojo image at build/mojo/cpu-only/, and no ROCm SDK.
    repo, no_rocm, ordinary_source, standalone_source = _stage_mojo_repo(tmp_path)
    assert ordinary_source["source_tree"] != standalone_source["source_tree"]
    checkout = observe_source_checkout(repo, "mojo", standalone_cpu=True)
    assert checkout["status"] == "observed"
    assert checkout["consumed_tree"] == standalone_source["source_tree"]
    assert checkout["consumed_tree"] != ordinary_source["source_tree"]
    _stub_prepare_environment(monkeypatch, no_rocm_dir=no_rocm)
    # When: prepare_session_plan -> run_job -> verify -> resume executes the Mojo standalone plan.
    with closing(FileStore(tmp_path / "mojo-state")) as store:
        prepared = prepare_session_plan(
            repo,
            Path("benchmarks/plans/mojo-cpu-forward-session.json"),
            (tmp_path / "machine.lock").resolve(),
            store,
            options=PreparationOptions(
                workload_profile=Path("benchmarks/profiles/network-1-batch1.json"),
                standalone_cpu_build=True,
            ),
        )
        plan_rel = require_string(
            require_object(prepared["correctness_plan"], "correctness plan")["path"],
            "correctness plan path",
        )
        build_plan = _convert_plan_to_build_kind(repo, plan_rel)
        bundle, first_result, resume_result = _execute_and_resume_build_plan(
            repo, store, build_plan
        )
        job_id = require_string(first_result["job_id"], "job_id")
        ordinary_expected = _expected_for_source(store, job_id, build_plan, repo, ordinary_source)
        standalone_expected = _expected_for_source(
            store, job_id, build_plan, repo, standalone_source
        )
    # Then: standalone expected identity verifies, ordinary expected identity is refused,
    # and resume skips cleanly on the second attempt.
    assert verify_result_bundle(bundle, expected=standalone_expected)["replay_status"] == (
        "verified_byte_exact"
    )
    with pytest.raises(BenchmarkError) as mismatch:
        verify_result_bundle(bundle, expected=ordinary_expected)
    assert mismatch.value.code == "BENCH_MANIFEST_IDENTITY"
    assert first_result["completed_cell_ids"] and not first_result["skipped_cell_ids"]
    assert not resume_result["completed_cell_ids"] and resume_result["skipped_cell_ids"]
