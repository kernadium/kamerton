"""Real-path reference-check error isolation and summary durability tests for run-routes."""

from __future__ import annotations

import shutil
from contextlib import closing
from pathlib import Path

import numpy as np
import pytest
from kamerton_benchmark.forward_session.distinct_examples import (
    DESCRIPTOR_FIELD,
    DISTINCT_EXAMPLE_COUNT,
    repeated_rows,
)
from kamerton_benchmark.forward_session.parameters import SESSION_BASIS
from kamerton_benchmark.forward_session.plan_preparation import PreparationOptions
from kamerton_benchmark.forward_session.reference.source import reference_source
from kamerton_benchmark.forward_session.reference_answer import (
    ANSWER_FILE,
    ANSWER_SCHEMA,
    COMMITTED_ANSWER_DIRECTORY,
    OUTPUT_NAME,
    answer_folder,
    answer_identity,
    named_file,
)
from kamerton_benchmark.forward_session.reference_check import identified_sessions
from kamerton_benchmark.forward_session.reference_examples import (
    EXAMPLES_SCHEMA,
    network_examples_digest,
)
from kamerton_benchmark.forward_session.reference_record import result_binding
from kamerton_benchmark.forward_session.workload_profile import (
    load_workload_profile,
    materialize_workload_profile,
)
from kamerton_benchmark.jsonio import (
    MAXIMUM_JSON_NODES,
    BenchmarkError,
    JsonObject,
    JsonValue,
    canonical_json_bytes,
    load_json,
    require_array,
    require_object,
    sha256_bytes,
)
from kamerton_benchmark.route_runner import runner as route_runner
from kamerton_benchmark.route_runner import tuning as route_tuning
from kamerton_benchmark.route_runner.runner import SUMMARY_FILENAME
from kamerton_benchmark.storage.store import FileStore
from kamerton_canonical.errors import CanonicalReferenceError
from kamerton_canonical.tensorpack import (
    TensorDType,
    TensorPackFormatError,
    TensorRecord,
    encode_tensorpack,
)

from .route_runner_support import invoke_run_routes, routes_by_id

_REPO_ROOT = Path(__file__).resolve().parents[4]
_EXPECTED_TWO_ROUTES = 2
_PLAN_DIR = Path("build/benchmark/plans/tiny-forward-session")
_PROFILE_REL = Path("benchmarks/profiles/network-1-batch1.json")
_EXECUTION: JsonObject = {"compute_dtype": "bf16", "storage_dtype": "bf16"}


def _stage_bound_network_examples(
    repo: Path,
    examples_digest: JsonObject,
    identity: JsonObject,
    output_record: TensorRecord,
) -> None:
    network_bytes = encode_tensorpack((repeated_rows(output_record, DISTINCT_EXAMPLE_COUNT),))
    network_ref = named_file(network_bytes, ".tpk")
    network_id: JsonObject = {
        "schema": EXAMPLES_SCHEMA,
        "model_configuration": identity["model_configuration"],
        "numeric_mode": identity["numeric_mode"],
        "initialization_input": identity["initialization_input"],
        "weights": identity["weights"],
        "reference_profile": identity["reference_profile"],
        "reference_source": identity["reference_source"],
        "examples": examples_digest,
        "example_count": DISTINCT_EXAMPLE_COUNT,
    }
    network_folder = repo / COMMITTED_ANSWER_DIRECTORY / answer_folder(network_id).name
    network_folder.mkdir(parents=True, exist_ok=True)
    (network_folder / str(network_ref["path"])).write_bytes(network_bytes)
    network_doc: JsonObject = {
        "schema": ANSWER_SCHEMA,
        "identity": network_id,
        "parameters": identity["weights"],
        "output": network_ref,
        "tolerance_asset": None,
        "reference_source": reference_source(),
    }
    (network_folder / ANSWER_FILE).write_bytes(canonical_json_bytes(network_doc))


def _make_answered_isolated_repo(tmp_path: Path) -> tuple[Path, JsonObject, bytes, JsonObject]:
    repo = tmp_path / "repo"
    (repo / ".git").mkdir(parents=True)
    shutil.copytree(_REPO_ROOT / "benchmarks", repo / "benchmarks")
    shutil.copytree(_REPO_ROOT / "spec", repo / "spec")
    profile = load_workload_profile(repo, _PROFILE_REL)
    with closing(FileStore(repo / "build")) as store:
        workload_ref = materialize_workload_profile(repo, store, _PLAN_DIR, profile, step_count=1)
    workload = load_json(repo / str(workload_ref["path"]), "batch1 workload")
    descriptor = load_json(
        repo / str(require_object(workload["scenario_manifest"], "manifest")["path"]),
        "batch1 descriptor",
    )
    assert DESCRIPTOR_FIELD not in descriptor
    examples_digest = network_examples_digest(repo, workload)
    assert examples_digest is not None
    input_ref = require_object(
        require_object(require_array(workload["steps"], "steps")[0], "step 0")["input"], "input"
    )
    weights_ref: JsonObject = {"byte_count": 128, "sha256": "e" * 64}
    identity = answer_identity(repo, workload, _EXECUTION, input_ref, weights_ref)
    bf16_words = np.asarray([0x3F80], dtype="<u2")
    output_record = TensorRecord(
        name=OUTPUT_NAME,
        dtype=TensorDType.BF16,
        shape=(1, 1),
        payload=bf16_words.tobytes(),
    )
    output_bytes = encode_tensorpack((output_record,))
    output_ref = named_file(output_bytes, ".tpk")
    folder = repo / answer_folder(identity)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / str(output_ref["path"])).write_bytes(output_bytes)
    answer_doc: JsonObject = {
        "schema": ANSWER_SCHEMA,
        "identity": identity,
        "parameters": weights_ref,
        "output": output_ref,
        "tolerance_asset": None,
        "reference_source": reference_source(),
    }
    (folder / ANSWER_FILE).write_bytes(canonical_json_bytes(answer_doc))
    _stage_bound_network_examples(repo, examples_digest, identity, output_record)
    return repo, workload, output_bytes, weights_ref


def _write_real_bundle(
    route_store: FileStore,
    repo: Path,
    workload: JsonObject,
    payload: bytes,
    weights_ref: JsonObject,
) -> Path:
    bundle = route_store.root / "results/job-ref/tiny-forward-session/result-tiny"
    bundle.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(repo / _PLAN_DIR / "workload.json", bundle / "profile.json")
    sample_dir = bundle / "samples/sample-0"
    sample_dir.mkdir(parents=True, exist_ok=True)
    (sample_dir / "loss-output").write_bytes(payload)
    (sample_dir / "worker-response.json").write_bytes(canonical_json_bytes({"status": "success"}))
    step_input = require_object(
        require_object(require_array(workload["steps"], "steps")[0], "step")["input"], "input"
    )
    req_inputs: list[JsonValue] = [
        {
            "name": "parameters",
            "byte_count": str(weights_ref["byte_count"]),
            "sha256": weights_ref["sha256"],
        },
        {"name": "step_00000000_input", **step_input},
    ]
    (sample_dir / "request.json").write_bytes(canonical_json_bytes({"inputs": req_inputs}))
    report: JsonObject = {
        "result_identity": "tiny",
        "report_kind": "benchmark",
        "measurement_basis": SESSION_BASIS,
        "requested_execution": _EXECUTION,
        "scored_observations": [
            {
                "sample": {
                    "sample_id": "sample-0",
                    "step_count": 1,
                    "sample_output_loss": {
                        "output": {
                            "byte_count": str(len(payload)),
                            "sha256": sha256_bytes(payload),
                        },
                        "retained_output_path": "loss-output",
                    },
                }
            }
        ],
    }
    (bundle / "report.json").write_bytes(canonical_json_bytes(report))
    return bundle


def _stub_prepare(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_prepare(
        _root: Path,
        settings_path: Path,
        _lock: Path,
        _store: FileStore,
        *,
        options: PreparationOptions | None = None,
    ) -> JsonObject:
        del options
        route_key = settings_path.stem.removesuffix("-forward-session")
        return {
            "plan": {"path": f"plans/{route_key}/plan.json"},
            "correctness_plan": {"path": f"plans/{route_key}/correctness-plan.json"},
        }

    monkeypatch.setattr(route_runner, "prepare_session_plan", fake_prepare)


def _fake_empty_execute(
    _root: Path, _store: FileStore, _plan: Path, *, retry_when_busy: bool
) -> JsonObject:
    del retry_when_busy
    return {"result_bundles": []}


def test_should_isolate_canonical_reference_error_when_real_reference_check_raises(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    # Given: a real answered repository where route 1 emits corrupt TensorPack bytes (triggering a
    # real CanonicalReferenceError inside record_reference_check) and route 2 emits valid bytes.
    repo, workload, valid_output, weights_ref = _make_answered_isolated_repo(tmp_path)
    state_rel = Path("build/benchmark/real-ref-check")
    summary_file = repo / state_rel / SUMMARY_FILENAME
    mid_run_summaries: list[JsonObject] = []
    _stub_prepare(monkeypatch)

    def fake_execute(
        _root: Path, route_store: FileStore, plan_path: Path, *, retry_when_busy: bool
    ) -> JsonObject:
        del retry_when_busy
        route_key = plan_path.parent.name
        if route_key == "dotnet-optimized":
            assert summary_file.is_file()
            mid_run_summaries.append(load_json(summary_file, "mid-run summary"))
            payload = valid_output
        else:
            payload = b"corrupt-tensorpack-bytes"
        bundle = _write_real_bundle(route_store, repo, workload, payload, weights_ref)
        return {"result_bundles": [bundle.relative_to(route_store.root).as_posix()]}

    monkeypatch.setattr(route_tuning, "execute_plan_in_store", fake_execute)

    # When: running both routes through the REAL record_reference_check path without stubbing it.
    code, envelope = invoke_run_routes(
        capsys,
        repo,
        state_rel,
        [
            "--lock",
            str(tmp_path / "machine.lock"),
            "--route",
            "dotnet-educational",
            "--route",
            "dotnet-optimized",
        ],
    )

    # Then: route 1's real TensorPackFormatError (ValueError) is isolated and persisted
    # incrementally before route 2 runs, route 2 succeeds, and CLI returns a valid error envelope.
    assert issubclass(TensorPackFormatError, ValueError)
    assert issubclass(CanonicalReferenceError, ValueError)
    assert code == 1
    assert envelope["status"] == "error"
    error = require_object(require_array(envelope["errors"], "errors")[0], "error")
    assert error["code"] == "BENCH_RUN_ROUTES_FAILED"
    assert "dotnet-educational (TensorPackFormatError)" in str(error["message"])
    assert len(mid_run_summaries) == 1
    mid_routes = require_array(mid_run_summaries[0]["routes"], "mid routes")
    assert len(mid_routes) == 1
    assert require_object(mid_routes[0], "route 1")["error_code"] == "TensorPackFormatError"
    final_summary = load_json(summary_file, "final summary")
    assert (final_summary["selected_count"], final_summary["succeeded_count"]) == (
        _EXPECTED_TWO_ROUTES,
        1,
    )
    assert final_summary["failed_count"] == 1
    by_id = routes_by_id(final_summary)
    assert by_id["dotnet-educational"]["status"] == "failed"
    assert by_id["dotnet-educational"]["error_code"] == "TensorPackFormatError"
    assert by_id["dotnet-optimized"]["status"] == "succeeded"
    check = require_object(by_id["dotnet-optimized"]["reference_check"], "route 2 check")
    assert check["outcome"] == "within_tolerance"


def test_should_refuse_unsafe_summary_and_clean_tmp_when_summary_write_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    # Given: an isolated repo with a symlink summary, an existing summary, and a failing write.
    repo = tmp_path / "repo"
    (repo / ".git").mkdir(parents=True)
    shutil.copytree(_REPO_ROOT / "benchmarks", repo / "benchmarks")
    shutil.copytree(_REPO_ROOT / "spec", repo / "spec")
    _stub_prepare(monkeypatch)
    base_args = ["--lock", str(tmp_path / "machine.lock"), "--route", "dotnet-educational"]

    sym_rel = Path("build/benchmark/sym-state")
    (repo / sym_rel).mkdir(parents=True)
    (repo / sym_rel / SUMMARY_FILENAME).symlink_to(tmp_path / "elsewhere.json")

    exists_rel = Path("build/benchmark/exists-state")
    (repo / exists_rel).mkdir(parents=True)
    (repo / exists_rel / SUMMARY_FILENAME).write_text("{}", encoding="utf-8")

    fail_rel = Path("build/benchmark/fail-state")
    (repo / fail_rel).mkdir(parents=True)

    # When: invoking run-routes against symlink, existing summary, and a failing rename.
    sym_code, sym_env = invoke_run_routes(capsys, repo, sym_rel, base_args)
    exists_code, exists_env = invoke_run_routes(capsys, repo, exists_rel, base_args)

    def fail_replace(self: Path, target: Path) -> Path:
        del self, target
        raise OSError("simulated rename failure")

    monkeypatch.setattr(Path, "replace", fail_replace)
    monkeypatch.setattr(route_tuning, "execute_plan_in_store", _fake_empty_execute)
    fail_code, fail_env = invoke_run_routes(capsys, repo, fail_rel, base_args)

    # Then: unsafe summary targets are refused before execution and temp files are removed.
    assert sym_code == 1
    sym_err = require_object(require_array(sym_env["errors"], "errors")[0], "error")
    assert sym_err["code"] == "BENCH_FILE_CREATE"
    assert "is a symlink" in str(sym_err["message"])

    assert exists_code == 1
    exists_err = require_object(require_array(exists_env["errors"], "errors")[0], "error")
    assert exists_err["code"] == "BENCH_FILE_EXISTS"
    assert "already exists" in str(exists_err["message"])

    assert fail_code == 1
    fail_err = require_object(require_array(fail_env["errors"], "errors")[0], "error")
    assert fail_err["code"] == "BENCH_FILESYSTEM"
    assert "simulated rename failure" in str(fail_err["message"])
    assert list((repo / fail_rel).glob(".*.tmp")) == []


def test_should_read_large_canonical_cell_report_and_refuse_invalid_json_when_checked(
    tmp_path: Path,
) -> None:
    # Given: a canonical cell report exceeding MAXIMUM_JSON_NODES alongside non-canonical and
    # malformed cell report fixtures.
    large_bundle = tmp_path / "large-bundle"
    large_bundle.mkdir()
    large_report: JsonObject = {
        "inference_speed": {"status": "observed", "median_ns": "4242"},
        "observations": [0] * (MAXIMUM_JSON_NODES + 100),
        "result_identity": "res-large",
    }
    large_path = large_bundle / "report.json"
    large_path.write_bytes(canonical_json_bytes(large_report))

    non_canonical_bundle = tmp_path / "non-canonical-bundle"
    non_canonical_bundle.mkdir()
    (non_canonical_bundle / "report.json").write_text(
        '{\n  "inference_speed": {"status": "observed", "median_ns": "4242"}\n}\n',
        encoding="utf-8",
    )

    malformed_bundle = tmp_path / "malformed-bundle"
    malformed_bundle.mkdir()
    (malformed_bundle / "report.json").write_text("{corrupt", encoding="utf-8")

    # When: checking leaf bounds vs aggregate report readers on all three bundles.
    with pytest.raises(BenchmarkError) as leaf_cap:
        load_json(large_path, "cell report", canonical=True)
    median_ns, _report_reason = route_runner._read_report_summary(large_bundle)
    binding = result_binding(large_bundle)
    sessions = identified_sessions(_REPO_ROOT, large_bundle)
    with pytest.raises(BenchmarkError) as non_canonical_err:
        route_runner._read_report_summary(non_canonical_bundle)
    with pytest.raises(BenchmarkError) as binding_non_canonical_err:
        result_binding(non_canonical_bundle)
    with pytest.raises(BenchmarkError) as malformed_err:
        route_runner._read_report_summary(malformed_bundle)

    # Then: aggregate readers accept the large canonical report and refuse invalid inputs.
    assert leaf_cap.value.code == "BENCH_JSON_STRUCTURE"
    assert median_ns == "4242"
    assert binding["result_identity"] == "res-large"
    assert sessions == []
    assert non_canonical_err.value.code == "BENCH_JSON_CANONICAL"
    assert binding_non_canonical_err.value.code == "BENCH_JSON_CANONICAL"
    assert malformed_err.value.code == "BENCH_JSON_INVALID"
