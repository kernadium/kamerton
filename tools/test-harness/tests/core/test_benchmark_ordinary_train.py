"""Ordinary-protocol diagnostics and independent replay; never numerical PASS."""

from __future__ import annotations

import copy
import os
import shutil
from pathlib import Path

import pytest
from benchmark_measurement_support import create_measurement_repository
from benchmark_optimized_fake import optimized_fake_source
from benchmark_source_support import permit_source_git_only
from benchmark_support import (
    benchmark_command,
    command_environment,
    complete_bundle,
    queue_fake_job,
    run_benchmark_command,
)
from benchmark_train_support import (
    _first_short,
    _index,
    _rebind_manifest,
    _run_bound_untimed_smoke,
    coverage_built_runner,
    create_training_repository,
)
from kamerton_benchmark.jsonio import (
    BenchmarkError,
    JsonObject,
    JsonValue,
    canonical_json_bytes,
    load_json,
    require_array,
    require_integer,
    require_object,
    sha256_bytes,
    validate_public_document,
)
from kamerton_benchmark.measurement.measurement_report import (
    derive_measurement_report,
    measurement_campaign,
)
from kamerton_benchmark.models import load_plan
from kamerton_benchmark.ordinary.ordinary_train import INITIAL_ROLES, consume_completion
from kamerton_benchmark.results.report import IDENTITY_FIELDS
from kamerton_benchmark.results.verify import verify_result_bundle
from kamerton_benchmark.runtime.registry import prepare_engine
from kamerton_benchmark.storage.artifacts import MANIFEST_SCHEMA, file_record

_START_COUNT = 3
_INTERVAL_COUNT = 9
_TINY_RMS_EPSILON = 1e-6
# Allow this multi-session campaign fixture 90s under concurrent test load;
# individual engine deadlines and other command budgets stay fixed.
_TRAINING_CAMPAIGN_TIMEOUT_SECONDS = 90


@pytest.fixture(scope="module")
def training_bundle(tmp_path_factory: pytest.TempPathFactory) -> Path:
    fake = create_training_repository(tmp_path_factory.mktemp("ordinary-train"))
    environment = command_environment(fake, block_second=False)
    create_measurement_repository(fake.root.parent, fake=fake, environment=environment)
    job = queue_fake_job(fake, environment, "ordinary-train-job")
    run_benchmark_command(
        benchmark_command(
            fake,
            "run",
            "--job-id",
            job,
            "--expected-revision",
            "1",
            "--client-request-id",
            "ordinary-train-run",
        ),
        fake.root,
        environment,
        timeout_seconds=_TRAINING_CAMPAIGN_TIMEOUT_SECONDS,
    )
    return complete_bundle(fake.root, job, "cell-one")


def test_should_retain_actual_ordinary_transactions_when_train_session_job_completes(
    training_bundle: Path,
) -> None:
    # Given: a completed fake ordinary cyclic train-session diagnostic with no golden authority.
    raw = load_json(training_bundle / "raw.json", "raw", canonical=True)
    profile = load_json(training_bundle / "profile.json", "profile", canonical=True)
    initial = load_json(
        training_bundle / "preparation/outputs/report.json", "init report", canonical=True
    )
    # When: scored train-session requests, retained reports, and metadata are independently read.
    ts = require_object(raw["train_session"], "train_session")
    intervals = require_array(ts["intervals"], "intervals")
    first = require_object(require_object(intervals[0], "interval")["sample"], "sample")
    sample_dir = training_bundle / "samples" / str(first["sample_id"])
    sample_report = load_json(sample_dir / "outputs/report.json", "sample report", canonical=True)
    sample_request = load_json(sample_dir / "request.json", "sample request", canonical=True)
    # Then: cyclic train-session receipts bind authentic initial states and acknowledged steps.
    assert profile["schema"] == "kamerton.benchmark-workload/v1"
    assert (
        require_object(raw["measurement_parameters"], "parameters")["measurement_basis"]
        == "ordinary_train_session_completed_work_v1"
    )
    assert raw["qualification"] == "unqualified"
    assert initial["verb"] == "init" and sample_request["verb"] == "train"
    assert len(intervals) == _START_COUNT
    assert int(
        str(
            require_object(
                require_object(
                    require_object(sample_report["provenance"], "p")["update_evidence"], "ue"
                )["after"],
                "after",
            )["update_count"]
        )
    ) == int(str(first["step_count"]))
    assert (
        derive_measurement_report(raw, policy_root=training_bundle / "route-inputs")[
            "measurement_claim"
        ]
        == "none"
        and raw["publication_eligible"] is False
    )


def test_should_preserve_negative_differences_when_long_sample_is_faster(
    training_bundle: Path,
) -> None:
    # Given: authentic diagnostic metadata with deterministic synthetic interval durations.
    raw = copy.deepcopy(load_json(training_bundle / "raw.json", "raw", canonical=True))
    ts = require_object(raw["train_session"], "train_session")
    # When: each scored start reports 20_000_000 ns across 3 intervals for 4 completed steps.
    for value in require_array(ts["intervals"], "intervals"):
        sample = require_object(require_object(value, "iv")["sample"], "sample")
        require_object(sample["session_time_budget"], "budget").update(
            measured_work_count=4,
            measured_duration_ns=20_000_000,
            measured_intervals_ns=[20_000_000, 20_000_000, 20_000_000],
            measured_interval_count=3,
        )
    report = derive_measurement_report(raw, policy_root=training_bundle / "route-inputs")
    # Then: direct per-step estimates survive unsubtracted with IPC separate.
    assert report["interval_estimates_ns_per_step"] == ["5000000"] * _INTERVAL_COUNT
    assert report["ipc_subtracted"] is False
    assert "aggregate_diagnostic" not in report and "adjacent_pairs" not in report


def test_should_replay_without_engine_or_hardware_when_bundle_is_copied(
    training_bundle: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: only the immutable copied evidence, with live execution disabled.
    copied = tmp_path / training_bundle.name
    shutil.copytree(training_bundle, copied)
    source_queries = permit_source_git_only(monkeypatch)
    # When: the public independent verifier replays every sample and derived report.
    receipt = verify_result_bundle(copied)
    # Then: byte-exact replay is accepted without turning unavailable conformance into PASS.
    assert receipt["replay_status"] == "verified_byte_exact"
    assert source_queries
    assert receipt["engine_executed"] is receipt["hardware_probed"] is False
    assert receipt["real_phase_cell_status"] == "generic_registered_work_completed_unqualified"
    assert receipt["measurement_claim"] == receipt["benchmark_fitness_claim"] == "none"


@pytest.mark.parametrize(
    "field,value,expected",
    [
        pytest.param("step_ordinal", "00000001", "BENCH_TRAIN_COUNT", id="false-step-count"),
        pytest.param(
            "outgoing_parameter_generation_id",
            "0" * 64,
            "BENCH_TRAIN_STATE",
            id="false-outgoing-state",
        ),
        pytest.param(
            "incoming_parameter_generation_id",
            "8" * 64,
            "BENCH_REPORT_REPLAY",
            id="false-incoming-state",
        ),
        pytest.param("input_artifact_identity", {}, "BENCH_TRAIN_COUNT", id="false-input-identity"),
    ],
)
def test_should_reject_false_step_evidence_when_manifest_is_rebound(
    training_bundle: Path, tmp_path: Path, field: str, value: JsonValue, expected: str
) -> None:
    # Given: a copied authentic transaction whose integrity wrapper may be recomputed.
    copied = tmp_path / training_bundle.name
    shutil.copytree(training_bundle, copied)
    sample = _first_short(copied)
    path = copied / "samples" / str(sample["sample_id"]) / "outputs/report.json"
    report = load_json(path, "report", canonical=True)
    # When: the step attestation is falsified but the file manifest is made internally consistent.
    step = require_object(
        require_array(require_object(report["provenance"], "provenance")["train_steps"], "steps")[
            0
        ],
        "step",
    )
    step[field] = value
    path.write_bytes(canonical_json_bytes(report))
    _rebind_manifest(copied)
    # Then: semantic completion/count/state rules reject the fabricated step evidence.
    with pytest.raises(BenchmarkError) as caught:
        verify_result_bundle(copied)
    assert caught.value.code == expected


@pytest.mark.parametrize(
    "role",
    [
        pytest.param("parameters", id="parameters"),
        pytest.param("optimizer_state_tensorpack", id="optimizer-tensors"),
        pytest.param("optimizer_state", id="optimizer-metadata"),
        pytest.param("neuron_reset_ledger", id="neuron-reset-ledger"),
    ],
)
def test_should_reject_false_state_joins_when_update_evidence_is_rebound(
    training_bundle: Path, tmp_path: Path, role: str
) -> None:
    # Given: an independently copied train report and immutable artifact bytes.
    copied = tmp_path / training_bundle.name
    shutil.copytree(training_bundle, copied)
    sample = _first_short(copied)
    path = copied / "samples" / str(sample["sample_id"]) / "outputs/report.json"
    report = load_json(path, "report", canonical=True)
    # When: a before-state SHA is changed without changing the declared starting artifact.
    before = require_object(
        require_object(
            require_object(report["provenance"], "provenance")["update_evidence"], "evidence"
        )["before"],
        "before",
    )
    require_object(before[role], "state identity")["sha256"] = "f" * 64
    path.write_bytes(canonical_json_bytes(report))
    _rebind_manifest(copied)
    # Then: the consumer rejects the false state-to-artifact join, not a numerical tolerance.
    with pytest.raises(BenchmarkError) as caught:
        verify_result_bundle(copied)
    assert caught.value.code == "BENCH_TRAIN_STATE"


@pytest.mark.parametrize(
    "target",
    [
        pytest.param("profile", id="profile"),
        pytest.param("plan", id="plan"),
        pytest.param("readiness", id="readiness"),
        pytest.param("lock", id="lock"),
    ],
)
def test_should_reject_changed_context_when_its_manifest_hash_is_recomputed(
    training_bundle: Path, tmp_path: Path, target: str
) -> None:
    # Given: an authentic copied bundle with plan/profile and telemetry/lock joins.
    copied = tmp_path / training_bundle.name
    shutil.copytree(training_bundle, copied)
    paths = {
        "profile": "profile.json",
        "plan": "plan.json",
        "readiness": "readiness.json",
        "lock": "raw.json",
    }
    path = copied / paths[target]
    document = load_json(path, target)
    # When: one retained context value changes while only the manifest digest is refreshed.
    if target == "profile":
        document["schema"] = "false-profile"
    elif target == "plan":
        document["plan_id"] = "false-plan"
    elif target == "readiness":
        document["orchestration_only"] = False
    else:
        lock = require_object(document["measurement_lock"], "lock")
        lock["inode"] = require_integer(lock["inode"], 1, (1 << 63) - 1, "inode") + 1
    path.write_bytes(canonical_json_bytes(document))
    _rebind_manifest(copied)
    # Then: independent replay rejects changed semantic context despite consistent outer hashes.
    with pytest.raises(BenchmarkError) as caught:
        verify_result_bundle(copied)
    assert caught.value.code in {
        "BENCH_TRAIN_PROFILE",
        "BENCH_TRAIN_PLAN",
        "BENCH_READINESS_REPLAY",
        "BENCH_MEASUREMENT_LOCK",
        "BENCH_ARTIFACT_HASH",
        "BENCH_MEAS_PLAN",
        "BENCH_WORKLOAD_PROFILE",
        "BENCH_ROUTE_INPUT",
        "BENCH_PLAN_DRIFT",
        "BENCH_BINDING_REPLAY",
    }


def test_should_project_signed_training_reports_when_public_report_is_requested(
    training_bundle: Path,
) -> None:
    # Given: an authentic completed bundle whose raw report has been independently replayed.
    report = load_json(training_bundle / "report.json", "report", canonical=True)
    # When: the campaign projection derives its versioned JSON interface.
    campaign = measurement_campaign([report])
    # Then: cell diagnostics survive projection, with no winner or publication claim.
    assert campaign["kind"] == "measurement_report"
    assert campaign["cell_reports"] == [report]
    assert len(require_array(report["scored_observations"], "intervals")) == _START_COUNT
    assert campaign["publication_eligible"] is False


def test_should_use_materialized_wire_values_when_tiny_optimizer_profile_is_loaded() -> None:
    # Given: the committed tiny profile, produced by the existing OPT-STATE-001 value codec.
    root = Path(__file__).resolve().parents[4]
    # When: its ordinary configuration scalars are read without engine execution.
    profile = load_json(
        root / "benchmarks/profiles/dotnet_educational-tiny-ordinary-train.json", "profile"
    )
    # Then: binary32 optimizer identities are widened exactly, while RMS epsilon stays binary64.
    assert profile["optimizer_configuration"] == {
        "beta_one": 0.8999999761581421,
        "beta_two": 0.9900000095367432,
        "learning_rate": 0.009999999776482582,
        "optimizer_epsilon": 9.99999993922529e-9,
        "optimizer_variant": "adamw32",
        "variant_payload": {},
        "weight_decay": 0.10000000149011612,
    }
    assert (
        require_object(profile["model_configuration"], "model")["rms_epsilon"] == _TINY_RMS_EPSILON
    )


@pytest.mark.parametrize(
    "engine_id",
    [
        pytest.param("dotnet_educational", id="dotnet_educational"),
        pytest.param("dotnet_optimized", id="dotnet_optimized"),
    ],
)
def test_should_replay_functional_transactions_when_fake_untimed_smoke_runs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, engine_id: str
) -> None:
    # Given: an explicitly selected fake engine and the exact plan-owned ordinary profile.
    fake = create_training_repository(
        tmp_path,
        engine_id=engine_id,
        source=optimized_fake_source() if engine_id == "dotnet_optimized" else None,
    )
    for key, value in command_environment(fake, block_second=False).items():
        if key.startswith("FAKE_BENCH_") or key in {"PATH", "PYTHONPATH"}:
            monkeypatch.setenv(key, value)
    # When: ordinary init and both prefix-related trains run without invocation clocks.
    bundle = _run_untimed_smoke(fake.root, fake.plan, tmp_path / "smoke")
    # Then: actual retained transactions replay without made-up durations or numerical PASS.
    _assert_untimed_replay(bundle)
    receipt = load_json(bundle / "smoke-receipt.json", "test-only protocol receipt", canonical=True)
    with pytest.raises(BenchmarkError, match="validation failed") as public_refusal:
        validate_public_document(fake.root, "cell-artifact-manifest.schema.json", receipt)
    assert public_refusal.value.code == "BENCH_PUBLIC_SCHEMA"


@pytest.mark.coverage_bound_dotnet_educational_train
def test_should_replay_functional_transactions_when_real_educational_untimed_smoke_runs(
    tmp_path: Path,
) -> None:
    # Given: the current forced-Release family receipt and both registered .NET engine routes.
    root = Path(__file__).resolve().parents[4]
    engines = ("dotnet_educational", "dotnet_optimized")
    # When: each actual family locator reuses that gate build without invoking another build.
    bundles = []
    for engine_id in engines:
        fake = create_training_repository(tmp_path / f"{engine_id}-plan", engine_id=engine_id)
        cell = load_plan(fake.root, fake.plan).cells[0]
        assert cell.engine_id == engine_id
        with coverage_built_runner(root, cell) as executable:
            bundles.append(
                _run_bound_untimed_smoke(
                    root, fake.plan, tmp_path / engine_id, executable, plan_root=fake.root
                )
            )
    # Then: both engines' actual init/train bytes replay; the retained counted case stays singular.
    for bundle in bundles:
        _assert_untimed_replay(bundle)


def _run_untimed_smoke(root: Path, plan_path: Path, state: Path) -> Path:
    cell = load_plan(root, plan_path).cells[0]
    binding = prepare_engine(root, cell)
    try:
        return _run_bound_untimed_smoke(
            root, plan_path, state, (binding.executable_fd, binding.executable_sha256)
        )
    finally:
        os.close(binding.executable_fd)


def _assert_untimed_replay(bundle: Path) -> None:
    receipt = load_json(bundle / "smoke-receipt.json", "untimed receipt", canonical=True)
    initial = consume_completion(bundle / "preparation")
    initial_outputs = _index(initial["outputs"])
    for arm, expected_steps in (("A", 1), ("B", 2)):
        directory = bundle / arm
        report = consume_completion(directory)
        request = load_json(directory / "request.json", "request", canonical=True)
        inputs = _index(request["inputs"])
        for role, initial_role in INITIAL_ROLES.items():
            assert inputs[role]["sha256"] == initial_outputs[initial_role]["sha256"]
        steps = require_array(
            require_object(report["provenance"], "provenance")["train_steps"], "steps"
        )
        assert len(steps) == expected_steps
        response = load_json(directory / "worker-response.json", "worker response", canonical=True)
        assert response["duration_ns"] is None
        assert response["timing_scope"] == "untimed_functional_protocol_smoke"
    init_response = load_json(
        bundle / "preparation/worker-response.json", "init response", canonical=True
    )
    assert init_response["duration_ns"] is None
    assert receipt["conformance_state"] == "no_evidence"
    assert not (bundle / "raw.json").exists() and not (bundle / "report.json").exists()


@pytest.mark.parametrize(
    "schema_name",
    [
        pytest.param("kamerton.benchmark-cell-raw/v1", id="cell-raw-v1"),
        pytest.param("kamerton.benchmark-unknown-raw/v1", id="unknown-raw"),
    ],
)
def test_should_refuse_non_measurement_raw_schema_when_replayed(
    training_bundle: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, schema_name: str
) -> None:
    # Given: a current train-session bundle and a copy carrying a non-measurement raw schema.
    repo_root = Path(__file__).resolve().parents[4]
    current_copy = tmp_path / "current" / training_bundle.name
    shutil.copytree(training_bundle, current_copy)
    current_raw = load_json(current_copy / "raw.json", "current raw", canonical=True)
    permit_source_git_only(monkeypatch)

    identity_values: JsonObject = {
        field: current_raw[field]
        for field in IDENTITY_FIELDS
        if field not in {"declared_cell_ids", "result_identity"}
    }
    result_identity = sha256_bytes(canonical_json_bytes(identity_values))
    rejected_raw: JsonObject = {
        **identity_values,
        "declared_cell_ids": current_raw["declared_cell_ids"],
        "result_identity": result_identity,
        "schema": schema_name,
    }
    rejected_bundle = tmp_path / "rejected" / f"result-{result_identity}"
    rejected_bundle.mkdir(parents=True)
    documents: tuple[tuple[str, JsonValue], ...] = (
        ("binding.json", current_raw["binding"]),
        ("raw.json", rejected_raw),
        ("readiness.json", current_raw["readiness"]),
        ("report.json", {"schema": "kamerton.benchmark-unknown-report/v1"}),
    )
    for name, payload in documents:
        (rejected_bundle / name).write_bytes(canonical_json_bytes(payload))
    records: list[JsonValue] = [
        file_record(rejected_bundle, rejected_bundle / name)
        for name in ("binding.json", "raw.json", "readiness.json", "report.json")
    ]
    manifest: JsonObject = {
        **identity_values,
        "artifact_kind": "cell_result",
        "declared_cell_ids": current_raw["declared_cell_ids"],
        "file_count": len(records),
        "files": records,
        "immutable": True,
        "measurement_claim": "none",
        "orchestration_only": True,
        "publication_eligible": False,
        "result_identity": result_identity,
        "schema": MANIFEST_SCHEMA,
    }
    (rejected_bundle / "manifest.json").write_bytes(canonical_json_bytes(manifest))

    # When: the current session bundle replays while the non-measurement raw bundle is submitted.
    current_report = derive_measurement_report(
        current_raw, policy_root=current_copy / "route-inputs"
    )
    current_receipt = verify_result_bundle(current_copy)

    # Then: genuine session timing replays cleanly, while non-measurement raw schemas are refused.
    assert current_report["measurement_basis"] == "ordinary_train_session_completed_work_v1"
    assert current_report["timing_scope"] == "ordinary_session_completed_work_batch_external_ack"
    assert current_receipt["replay_status"] == "verified_byte_exact"

    with pytest.raises(BenchmarkError, match="measurement observations") as replay_refusal:
        verify_result_bundle(rejected_bundle)
    assert replay_refusal.value.code == "BENCH_RAW_SCHEMA"

    with pytest.raises(BenchmarkError) as schema_refusal:
        validate_public_document(repo_root, "cell-artifact-manifest.schema.json", rejected_raw)
    assert schema_refusal.value.code == "BENCH_PUBLIC_SCHEMA"
