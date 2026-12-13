"""Batch-1 BF16 smoke-line controls on real bf16_nondiscriminating_at_extent refusals."""

from __future__ import annotations

import json
import shutil
from contextlib import closing
from pathlib import Path

import numpy as np
import pytest
from kamerton_benchmark.cli import main
from kamerton_benchmark.forward_session import reference_answer
from kamerton_benchmark.forward_session.reference.asset_refusal import (
    BF16_NONDISCRIMINATING_REASON,
)
from kamerton_benchmark.forward_session.reference.line_judge import evaluate_reference_line
from kamerton_benchmark.forward_session.reference.metrics import median_reference_magnitude
from kamerton_benchmark.forward_session.reference.words import NOT_ASSESSED_AGAINST_TOL001
from kamerton_benchmark.forward_session.reference_answer import (
    ANSWER_DIRECTORY,
    ANSWER_FILE,
    OUTPUT_COMPARISON_ID,
    TOLERANCE_PHASE,
    answer_folder,
    compute_reference_answers,
    load_reference_answer,
)
from kamerton_benchmark.forward_session.reference_record import (
    check_path,
    load_reference_check,
    seal_forward_correctness_bundles,
    summarize_correctness_bundles,
    verify_manifest_correctness,
)
from kamerton_benchmark.jsonio import (
    BenchmarkError,
    canonical_json_bytes,
    load_json,
    require_array,
    require_object,
    sha256_bytes,
    validate_public_document,
)
from kamerton_benchmark.storage.store import FileStore
from kamerton_canonical.configuration import (
    WorkloadConfiguration,
    decode_initialization_input,
    model_sha256,
)
from kamerton_canonical.data_type.bfloat16 import bfloat16_bits_from_float64
from kamerton_canonical.engine import (
    ForwardEvaluationRequest,
    ForwardNumericRequest,
    evaluate_forward,
    initialize_parameters,
)
from kamerton_canonical.errors import CanonicalReferenceError
from kamerton_canonical.runner.tolerance_evidence.tolerance_asset import (
    derive_graph_phase_tolerance_asset,
)
from kamerton_canonical.tensorpack import TensorDType, TensorRecord, encode_tensorpack

from .batch1_smoke_support import (
    model_configuration,
    nondiscriminating_batch1_inputs,
    perturbed_bf16_output,
    stage_refused_network_batch1_repo,
    write_nondiscriminating_batch1_plan,
)
from .reference_support import (
    SOURCE_ROOT,
    run_answer_command,
    weights_directory,
    write_result,
)
from .test_correctness_bundles import _seal_and_publish, _timing_work_bundle

_BETWEEN_THRESHOLDS_DELTA = 0.015625


def test_should_preserve_canonical_output_and_bind_refusal_when_bf16_gate_refuses_batch1(
    tmp_path: Path,
) -> None:
    # Given: a real batch-1 BF16 workload whose canonical tolerance gate refuses at this extent.
    model = model_configuration()
    seed_bytes, _weights_payload, null_input = nondiscriminating_batch1_inputs()
    parameters = initialize_parameters(
        model,
        decode_initialization_input(
            seed_bytes,
            expected_byte_count=len(seed_bytes),
            expected_sha256=sha256_bytes(seed_bytes),
        ),
    )
    batch = WorkloadConfiguration(batch_size=1, loss_identity="mean_squared_error")
    evaluation = evaluate_forward(
        model,
        batch,
        parameters,
        null_input,
        ForwardEvaluationRequest(
            "direct_control", model_sha256(model), ForwardNumericRequest("bf16", True), False
        ),
    )
    assert evaluation.numeric_trace is not None
    with pytest.raises(CanonicalReferenceError, match=r"^bf16_nondiscriminating_at_extent$"):
        derive_graph_phase_tolerance_asset(
            model, batch, TOLERANCE_PHASE, "bf16", evaluation.numeric_trace
        )

    root = tmp_path / "repo"
    plan_path, _weights_digest, identity = write_nondiscriminating_batch1_plan(root)

    # When: the real benchmark reference-answer command builds the stored answer.
    status, envelope = run_answer_command(root, plan_path)

    # Then: canonical output is preserved, no TOL-001 asset is stored, and the exact refusal
    # reason is bound to answer.json while the canonical gate itself stays unchanged.
    assert status == 0, envelope
    validate_public_document(SOURCE_ROOT, "command-envelope.schema.json", envelope)
    loaded = load_reference_answer(root, identity)
    assert loaded is not None
    assert loaded.asset is None
    assert loaded.asset_refusal_reason == BF16_NONDISCRIMINATING_REASON
    assert loaded.document["tolerance_asset"] is None
    assert loaded.document["tolerance_asset_refusal"] == {
        "reason_id": BF16_NONDISCRIMINATING_REASON,
        "phase": TOLERANCE_PHASE,
        "comparison_id": OUTPUT_COMPARISON_ID,
    }
    expected_codes = [
        bfloat16_bits_from_float64(float(item)) for item in evaluation.output.reshape(-1)
    ]
    assert loaded.output.payload == np.asarray(expected_codes, dtype="<u2").tobytes()


@pytest.mark.parametrize(
    ("delta", "passes"),
    [
        pytest.param(0.05, True, id="within-ten-percent-smoke-line"),
        pytest.param(0.20, False, id="beyond-ten-percent-smoke-line"),
    ],
)
def test_should_apply_smoke_line_and_retain_refusal_when_replayed_via_cli_and_bundle(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    delta: float,
    passes: bool,
) -> None:
    # Given: a materialized batch-1 BF16 workload with a bf16_nondiscriminating_at_extent refusal,
    # its 251-example network line, and an output inside or beyond that 10% threshold.
    root = tmp_path / "repo"
    weights_digest, _identity, _examples, batch1_record, network_median = (
        stage_refused_network_batch1_repo(root, example_magnitude=1.0)
    )
    assert evaluate_reference_line(delta, network_median).exceeded is (not passes)
    engine_output = perturbed_bf16_output(batch1_record, delta)

    # When: both CLI reference-check and pre-publication sealed correctness replay run.
    cli_bundle = write_result(root / "build/benchmark", root, [(4, engine_output, weights_digest)])
    cli_exit = main(
        ["reference-check", "--bundle", str(cli_bundle), "--repository-root", str(root), "--json"]
    )
    cli_envelope = require_object(json.loads(capsys.readouterr().out), "cli envelope")
    validate_public_document(SOURCE_ROOT, "command-envelope.schema.json", cli_envelope)
    cli_record = load_reference_check(cli_bundle)

    with closing(FileStore(root / "build/benchmark")) as store:
        work, raw, bundle_identity = _timing_work_bundle(
            store, root, engine_output, weights_digest, cell_id="cell-batch1-bf16"
        )
        entries = seal_forward_correctness_bundles(root, store, work, raw)
        assert entries is not None and len(entries) == 1
        published, manifest, _report = _seal_and_publish(store, work, raw, entries)
        verified = verify_manifest_correctness(published, manifest, bundle_identity, raw)
        replayed_record = load_reference_check(published)

    # Then: passing smoke is labeled "not assessed against TOL-001" (never TOL-001 pass),
    # failing smoke fails closed, and both paths retain bf16_nondiscriminating_at_extent on replay.
    assert cli_record is not None and replayed_record is not None
    assert len(verified) == 1
    expected_tolerance = {
        "status": "no_evidence",
        "reason_id": BF16_NONDISCRIMINATING_REASON,
        "unresolved_requirement_count": 0,
    }
    for record in (cli_record, replayed_record):
        comparison = require_object(
            require_array(record["comparisons"], "comparisons")[0], "comparison"
        )
        assert comparison["tolerance"] == expected_tolerance

    if passes:
        assert cli_exit == 0 and cli_envelope["status"] == "success"
        data = require_object(cli_envelope["data"], "cli data")
        assert "not assessed against TOL-001" in str(data["summary"])
        assert (cli_record["outcome"], cli_record["reason"]) == (
            "within_tolerance",
            NOT_ASSESSED_AGAINST_TOL001,
        )
        assert (
            replayed_record["outcome"],
            replayed_record["reason"],
            replayed_record["status"],
        ) == (
            "within_tolerance",
            NOT_ASSESSED_AGAINST_TOL001,
            "verified",
        )
        assert summarize_correctness_bundles(entries)["status"] == "verified"
    else:
        assert cli_exit == 1 and cli_envelope["status"] == "error"
        error = require_object(require_array(cli_envelope["errors"], "errors")[0], "error")
        assert error["code"] == "BENCH_REFERENCE_OUTSIDE_TOLERANCE"
        assert (cli_record["outcome"], cli_record["reason"]) == (
            "outside_tolerance",
            "smoke_line_exceeded",
        )
        assert (
            replayed_record["outcome"],
            replayed_record["reason"],
            replayed_record["status"],
        ) == (
            "outside_tolerance",
            "smoke_line_exceeded",
            "failed",
        )
        assert summarize_correctness_bundles(entries)["status"] == "failed"


def test_should_enforce_network_smoke_threshold_when_examples_answer_exists_for_batch1(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # Given: a materialized batch-1 BF16 refused-asset answer alongside a committed 251-example
    # answer for the same network whose 10% median threshold (0.01) is tighter than batch-1's 10%.
    root = tmp_path / "repo"
    weights_digest, _identity, _examples, batch1_record, network_median = (
        stage_refused_network_batch1_repo(root, example_magnitude=0.1, batch1_magnitude=1.0)
    )
    batch1_median = median_reference_magnitude(batch1_record)
    assert evaluate_reference_line(_BETWEEN_THRESHOLDS_DELTA, network_median).exceeded is True
    assert evaluate_reference_line(_BETWEEN_THRESHOLDS_DELTA, batch1_median).exceeded is False

    # When: a batch-1 output perturbed between the tighter network threshold and batch-1's 10%
    # is checked against the bound answer.
    perturbed = perturbed_bf16_output(batch1_record, _BETWEEN_THRESHOLDS_DELTA)
    bundle = write_result(root / "build/benchmark", root, [(4, perturbed, weights_digest)])
    exit_code = main(
        ["reference-check", "--bundle", str(bundle), "--repository-root", str(root), "--json"]
    )
    checked_envelope = require_object(json.loads(capsys.readouterr().out), "envelope")
    record = load_reference_check(bundle)

    # Then: the network threshold fails closed rather than silently substituting batch-1's median.
    assert exit_code == 1 and checked_envelope["status"] == "error"
    assert record is not None
    assert (record["outcome"], record["reason"]) == ("outside_tolerance", "smoke_line_exceeded")


def test_should_give_no_verdict_when_network_examples_answer_is_absent_for_batch1(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # Given: a stored batch-1 BF16 refused-asset answer with positive output magnitude and no
    # 251-example network answer (where a single-value fallback would falsely pass exact output).
    root = tmp_path / "repo-no-examples"
    plan_path, weights_digest, identity = write_nondiscriminating_batch1_plan(root)
    status, envelope = run_answer_command(root, plan_path)
    assert status == 0, envelope
    loaded = load_reference_answer(root, identity)
    assert loaded is not None and median_reference_magnitude(loaded.output) > 0.0
    exact_output = encode_tensorpack((loaded.output,))

    # When: CLI reference-check and sealed correctness bundling run without any network answer.
    cli_bundle = write_result(root / "build/benchmark", root, [(4, exact_output, weights_digest)])
    cli_exit = main(
        ["reference-check", "--bundle", str(cli_bundle), "--repository-root", str(root), "--json"]
    )
    cli_envelope = require_object(json.loads(capsys.readouterr().out), "cli envelope")
    cli_record = load_reference_check(cli_bundle)
    with closing(FileStore(root / "build/benchmark")) as store:
        work, raw, _bundle_identity = _timing_work_bundle(
            store, root, exact_output, weights_digest, cell_id="cell-batch1-no-examples"
        )
        entries = seal_forward_correctness_bundles(root, store, work, raw)
        assert entries is not None and len(entries) == 1
        sealed_record = load_json(
            store.root / str(require_object(entries[0], "entry")["path"]) / "record.json",
            "sealed record",
            canonical=True,
        )

    # Then: both paths give no verdict instead of falling back to 10% of the batch-1 value.
    assert cli_exit == 1 and cli_envelope["status"] == "error"
    cli_error = require_object(require_array(cli_envelope["errors"], "errors")[0], "error")
    assert cli_error["code"] == "BENCH_REFERENCE_NOT_ASSESSED"
    assert cli_record is not None
    assert (cli_record["outcome"], cli_record["reason"]) == (
        "not_assessed",
        "no_network_smoke_threshold",
    )
    assert (sealed_record["outcome"], sealed_record["reason"], sealed_record["status"]) == (
        "not_assessed",
        "no_network_smoke_threshold",
        "not_verified",
    )


@pytest.mark.parametrize(
    "raised",
    [
        pytest.param(
            CanonicalReferenceError("unrelated_tolerance_derivation_error"),
            id="unrelated-canonical-error",
        ),
        pytest.param(
            CanonicalReferenceError(BF16_NONDISCRIMINATING_REASON, "extra"),
            id="extra-arg-not-exact-code",
        ),
    ],
)
def test_should_refuse_fail_closed_when_asset_derivation_raises_unrelated_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    raised: CanonicalReferenceError,
) -> None:
    # Given: a batch-1 BF16 plan where tolerance asset derivation raises an unrelated error.
    root = tmp_path / "repo"
    plan_path, _weights_digest, _identity = write_nondiscriminating_batch1_plan(root)
    monkeypatch.setattr(reference_answer, "_admitted_profile", lambda _identity: b"{}")

    def _raise_unrelated(*_args: object, **_kwargs: object) -> object:
        raise raised

    monkeypatch.setattr(reference_answer, "derive_graph_phase_tolerance_asset", _raise_unrelated)

    # When: reference answer derivation runs at the answer-builder boundary.
    with pytest.raises(CanonicalReferenceError) as caught:
        compute_reference_answers(root, plan_path, weights_directory(root))

    # Then: the unrelated error propagates fail-closed and no answer is written.
    assert caught.value is raised
    assert not (root / ANSWER_DIRECTORY).exists()


def test_should_refuse_fail_closed_when_answer_is_missing_or_refusal_reason_is_tampered(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # Given: a prepared batch-1 BF16 plan with no stored reference answer.
    root = tmp_path / "repo"
    plan_path, weights_digest, identity = write_nondiscriminating_batch1_plan(root)
    missing_output = encode_tensorpack(
        (
            TensorRecord(
                name="output",
                dtype=TensorDType.BF16,
                shape=(1, 1),
                payload=np.asarray([0x3F80], dtype="<u2").tobytes(),
            ),
        )
    )
    missing_bundle = write_result(
        root / "build/benchmark", root, [(4, missing_output, weights_digest)]
    )

    # When: reference-check and sealed correctness bundling run without a stored answer.
    missing_exit = main(
        [
            "reference-check",
            "--bundle",
            str(missing_bundle),
            "--repository-root",
            str(root),
            "--json",
        ]
    )
    missing_envelope = require_object(json.loads(capsys.readouterr().out), "missing envelope")
    with closing(FileStore(root / "build/benchmark")) as store:
        work, raw, _bundle_id = _timing_work_bundle(
            store, root, missing_output, weights_digest, cell_id="cell-missing"
        )
        sealed_entries = seal_forward_correctness_bundles(root, store, work, raw)

    # Then: missing answers fail closed and never count as verified.
    assert missing_exit == 1 and missing_envelope["status"] == "error"
    missing_error = require_object(require_array(missing_envelope["errors"], "errors")[0], "error")
    assert missing_error["code"] == "BENCH_REFERENCE_NO_EVIDENCE"
    assert not check_path(missing_bundle).exists()
    assert sealed_entries == []
    assert summarize_correctness_bundles(sealed_entries)["status"] == "not_verified"

    # And: tampering a stored answer's tolerance_asset_refusal to any other reason refuses on load.
    status, answer_envelope = run_answer_command(root, plan_path)
    assert status == 0, answer_envelope
    answer_path = root / answer_folder(identity) / ANSWER_FILE
    tampered = load_json(answer_path, "stored answer", canonical=True)
    require_object(tampered["tolerance_asset_refusal"], "refusal")["reason_id"] = "other_reason"
    answer_path.write_bytes(canonical_json_bytes(tampered))
    with pytest.raises(BenchmarkError) as tampered_error:
        load_reference_answer(root, identity)
    assert tampered_error.value.code == "BENCH_REFERENCE_ANSWER"
    shutil.rmtree(root / ANSWER_DIRECTORY)
