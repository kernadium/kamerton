"""CLI reference-check applies the ten-percent smoke line automatically at untraced batches."""

from __future__ import annotations

import json
import shutil
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest
from kamerton_benchmark.cli import main
from kamerton_benchmark.forward_session import reference_check
from kamerton_benchmark.forward_session.distinct_examples import repeated_rows
from kamerton_benchmark.forward_session.parameters import SESSION_BASIS
from kamerton_benchmark.forward_session.reference.line_judge import (
    evaluate_reference_line,
    validated_maximum_difference,
)
from kamerton_benchmark.forward_session.reference.metrics import (
    median_reference_magnitude,
    output_differences,
)
from kamerton_benchmark.forward_session.reference.words import (
    NOT_ASSESSED_AGAINST_TOL001,
    ZERO_REFERENCE_MEDIAN_REASON,
    reference_reason_words,
)
from kamerton_benchmark.forward_session.reference_record import load_reference_check
from kamerton_benchmark.jsonio import (
    BenchmarkError,
    JsonObject,
    canonical_json_bytes,
    require_array,
    require_object,
    sha256_bytes,
    validate_public_document,
)
from kamerton_benchmark.preview.preview_caveats import reference_text
from kamerton_canonical.data_type.bfloat16 import bfloat16_bits_from_float64
from kamerton_canonical.diagnostics.tolerance_resolution import UNRESOLVED_ENVELOPE_REASON
from kamerton_canonical.tensorpack import TensorDType, TensorRecord, encode_tensorpack

from .reference_support import (
    answer_output,
    answer_weights,
    answered_root,
    moved_word,
    write_result,
)
from .test_smoke_assessment import _NetworkTwoFixture, _setup_network_two_benchmarks

_ROOT = Path(__file__).resolve().parents[5]
_PASSING_DELTA = 0.03125
_FAILING_DELTA = 0.08
_BF16_QNAN_WORD = 0x7FC0


def _write_network_two_cli_bundle(
    fixture: _NetworkTwoFixture,
    *,
    batch_size: int,
    delta: float | None,
    name: str,
) -> Path:
    root = fixture.root
    rep_input = repeated_rows(fixture.examples_rec, batch_size)
    input_bytes = encode_tensorpack((rep_input,))
    input_rel = Path("build/operands") / f"{name}_input.tpk"
    (root / input_rel).write_bytes(input_bytes)
    input_ref: JsonObject = {
        "path": input_rel.as_posix(),
        "byte_count": len(input_bytes),
        "sha256": sha256_bytes(input_bytes),
    }
    workload: JsonObject = {
        "model_configuration": fixture.model_cfg,
        "workload_configuration": {"batch_size": batch_size, "loss_identity": "mean_squared_error"},
        "initialization_input": fixture.init_input_ref,
        "scenario_manifest": fixture.scenario_manifest_ref,
        "steps": [{"input": input_ref}],
    }
    base_rep = repeated_rows(fixture.golden_rec, batch_size)
    base_floats = (np.frombuffer(base_rep.payload, dtype="<u2").astype("<u4") << 16).view("<f4")
    codes = [
        _BF16_QNAN_WORD
        if delta is None and idx == 0
        else bfloat16_bits_from_float64(float(val + (delta or 0.0)))
        for idx, val in enumerate(base_floats)
    ]
    out_rec = TensorRecord(
        name="output",
        dtype=TensorDType.BF16,
        shape=(batch_size, 1),
        payload=np.array(codes, dtype="<u2").tobytes(),
    )
    out_bytes = encode_tensorpack((out_rec,))
    bundle = root / "build/benchmark/results/job-smoke" / name / "result-smoke"
    sample = bundle / "samples/sample-0"
    sample.mkdir(parents=True)
    (bundle / "profile.json").write_bytes(canonical_json_bytes(workload))
    (sample / "loss-output").write_bytes(out_bytes)
    (sample / "request.json").write_bytes(
        canonical_json_bytes(
            {
                "inputs": [
                    {"name": "parameters", **fixture.weights_ref},
                    {"name": "step_00000000_input", **input_ref},
                ]
            }
        )
    )
    (sample / "worker-response.json").write_bytes(
        canonical_json_bytes({"status": "succeeded", "completed_work_count": 4})
    )
    report: JsonObject = {
        "result_identity": f"result-{name}",
        "report_kind": "benchmark",
        "measurement_basis": SESSION_BASIS,
        "requested_execution": fixture.execution,
        "scored_observations": [
            {
                "sample": {
                    "sample_id": "sample-0",
                    "step_count": 4,
                    "sample_output_loss": {
                        "output": {
                            "byte_count": str(len(out_bytes)),
                            "sha256": sha256_bytes(out_bytes),
                        },
                        "retained_output_path": "loss-output",
                    },
                }
            }
        ],
    }
    (bundle / "report.json").write_bytes(canonical_json_bytes(report))
    return bundle


@dataclass(frozen=True, slots=True)
class _ExpectedVerdict:
    exit_code: int
    outcome: str
    reason: str
    error_code: str | None = None


@pytest.mark.parametrize(
    ("name", "delta", "expected"),
    [
        pytest.param(
            "within",
            _PASSING_DELTA,
            _ExpectedVerdict(0, "within_tolerance", NOT_ASSESSED_AGAINST_TOL001),
            id="within-ten-percent",
        ),
        pytest.param(
            "outside",
            _FAILING_DELTA,
            _ExpectedVerdict(
                1,
                "outside_tolerance",
                "smoke_line_exceeded",
                "BENCH_REFERENCE_OUTSIDE_TOLERANCE",
            ),
            id="above-ten-percent",
        ),
        pytest.param(
            "nonfinite",
            None,
            _ExpectedVerdict(
                1,
                "outside_tolerance",
                "nonfinite_output",
                "BENCH_REFERENCE_OUTSIDE_TOLERANCE",
            ),
            id="nan-output",
        ),
    ],
)
def test_should_apply_smoke_line_automatically_when_cli_checks_untraced_batch(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    name: str,
    delta: float | None,
    expected: _ExpectedVerdict,
) -> None:
    # Given: a Network-2 BF16 batch-16 result where TOL-001 derives no tolerance asset
    # and the committed 251-example reference sets the ten-percent smoke line at 0.07265625.
    root = tmp_path / "repo"
    (root / ".git").mkdir(parents=True)
    (root / "spec/decisions").mkdir(parents=True)
    shutil.copyfile(
        _ROOT / "spec/decisions/NUMERICS-001.json",
        root / "spec/decisions/NUMERICS-001.json",
    )
    fixture = _setup_network_two_benchmarks(root)
    bundle = _write_network_two_cli_bundle(fixture, batch_size=16, delta=delta, name=name)

    # When: reference-check runs without extra flags.
    exit_code = main(
        ["reference-check", "--bundle", str(bundle), "--repository-root", str(root), "--json"]
    )
    envelope = require_object(json.loads(capsys.readouterr().out), "envelope")

    # Then: the ten-percent smoke line decides the CLI outcome with a schema-valid record.
    assert exit_code == expected.exit_code, envelope
    validate_public_document(_ROOT, "command-envelope.schema.json", envelope)
    record = load_reference_check(bundle)
    assert record is not None
    assert (record["outcome"], record["reason"]) == (expected.outcome, expected.reason)
    assert "status" not in record
    if expected.error_code is None:
        assert envelope["status"] == "success"
        data = require_object(envelope["data"], "data")
        assert "within the 10% line" in str(data["summary"])
        assert "smoke line" not in str(data["summary"])
    else:
        error = require_object(require_array(envelope["errors"], "errors")[0], "error")
        assert error["code"] == expected.error_code
        message = str(error["message"])
        assert "smoke line" not in message
        if expected.reason == "smoke_line_exceeded":
            assert "exceeded the 10% limit" in message
        elif expected.reason == "nonfinite_output":
            assert "non-finite" in message


@pytest.mark.parametrize(
    ("steps", "expected"),
    [
        pytest.param(
            1,
            _ExpectedVerdict(0, "within_tolerance", NOT_ASSESSED_AGAINST_TOL001),
            id="within",
        ),
        pytest.param(
            12288,
            _ExpectedVerdict(
                1,
                "outside_tolerance",
                "smoke_line_exceeded",
                "BENCH_REFERENCE_OUTSIDE_TOLERANCE",
            ),
            id="exceeded",
        ),
    ],
)
def test_should_apply_smoke_line_automatically_when_asset_is_unresolved(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    steps: int,
    expected: _ExpectedVerdict,
) -> None:
    # Given: a traced small-batch result whose TOL-001 asset leaves elementary requirements open.
    root, _plan = answered_root(tmp_path, batch_size=1, with_network_examples=True)
    bundle = write_result(
        root / "build/benchmark",
        root,
        [(4, moved_word(answer_output(root), steps), answer_weights(root))],
    )

    # When: reference-check applies the network line automatically.
    exit_code = main(
        [
            "reference-check",
            "--bundle",
            str(bundle),
            "--repository-root",
            str(root),
            "--json",
        ]
    )
    envelope = require_object(json.loads(capsys.readouterr().out), "envelope")

    # Then: the smoke line decides pass/fail while keeping the record schema-valid.
    assert exit_code == expected.exit_code, envelope
    validate_public_document(_ROOT, "command-envelope.schema.json", envelope)
    record = load_reference_check(bundle)
    assert record is not None
    assert (record["outcome"], record["reason"]) == (expected.outcome, expected.reason)
    assert "status" not in record
    if expected.error_code is None:
        assert envelope["status"] == "success"
    else:
        error = require_object(require_array(envelope["errors"], "errors")[0], "error")
        assert error["code"] == expected.error_code
        assert "exceeded the 10% limit" in str(error["message"])
        assert "smoke line" not in str(error["message"])


def test_should_keep_derived_tolerance_failure_when_smoke_line_passes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # Given: a small-batch result within the 10% line whose derived TOL-001 verdict fails.
    root, _plan = answered_root(tmp_path, batch_size=1, with_network_examples=True)
    bundle = write_result(
        root / "build/benchmark",
        root,
        [(4, moved_word(answer_output(root), 1), answer_weights(root))],
    )

    def failing_derived_tolerance(_answer: object, _engine: object) -> JsonObject:
        return {
            "status": "derived",
            "passed": False,
            "error_norm": 0.015,
            "effective_limit": 0.0001,
            "failure_reason_ids": ["exceeds_effective_limit"],
        }

    monkeypatch.setattr(reference_check, "output_tolerance", failing_derived_tolerance)
    # When: reference-check applies the network line automatically.
    exit_code = main(
        [
            "reference-check",
            "--bundle",
            str(bundle),
            "--repository-root",
            str(root),
            "--json",
        ]
    )
    envelope = require_object(json.loads(capsys.readouterr().out), "envelope")
    # Then: the network line never overrides a failing derived TOL-001 verdict.
    assert exit_code == 1
    validate_public_document(_ROOT, "command-envelope.schema.json", envelope)
    error = require_object(require_array(envelope["errors"], "errors")[0], "error")
    assert error["code"] == "BENCH_REFERENCE_OUTSIDE_TOLERANCE"
    assert "outside TOL-001 tolerance" in str(error["message"])
    record = load_reference_check(bundle)
    assert record is not None
    assert (record["outcome"], record["reason"], record["tolerance_status"]) == (
        "outside_tolerance",
        "outside_derived_tolerance",
        "failed",
    )


def test_should_fail_closed_on_mixed_derived_and_untraced_rows_when_evaluating_outcome() -> None:
    # Given: comparison rows mixing derived TOL-001 verdicts with an untraced batch row.
    diff: JsonObject = {"element_count": 4, "maximum_absolute_difference": 0.001}
    untraced: JsonObject = {
        "status": "no_evidence",
        "reason_id": "tolerance_asset_not_derived_at_this_batch",
        "unresolved_requirement_count": 0,
    }
    derived_pass: JsonObject = {"status": "derived", "passed": True}
    derived_fail: JsonObject = {"status": "derived", "passed": False}
    mixed_pass: list[JsonObject] = [
        {"differences": diff, "tolerance": derived_pass},
        {"differences": diff, "tolerance": untraced},
    ]
    mixed_fail: list[JsonObject] = [
        {"differences": diff, "tolerance": derived_fail},
        {"differences": diff, "tolerance": untraced},
    ]
    # When: evaluating ordinary and benchmark outcomes with differences inside the 10% line.
    plain_mixed = reference_check.evaluate_check_outcome(
        mixed_pass, reference_check.SmokePolicy(reference_median=10.0)
    )
    sealed_mixed = reference_check.evaluate_check_outcome(
        mixed_pass, reference_check.SmokePolicy(reference_median=10.0, benchmark_verdict=True)
    )
    failed_mixed = reference_check.evaluate_check_outcome(
        mixed_fail, reference_check.SmokePolicy(reference_median=10.0)
    )
    unresolved_row: list[JsonObject] = [
        {
            "differences": diff,
            "tolerance": {
                "status": "no_evidence",
                "reason_id": UNRESOLVED_ENVELOPE_REASON,
                "unresolved_requirement_count": 1,
            },
        }
    ]
    unresolved_direct = reference_check.evaluate_check_outcome(
        unresolved_row, reference_check.SmokePolicy(reference_median=10.0, benchmark_verdict=False)
    )
    unresolved_sealed = reference_check.evaluate_check_outcome(
        unresolved_row, reference_check.SmokePolicy(reference_median=10.0, benchmark_verdict=True)
    )
    # Then: mixed rows never apply the 10% pass rule, and no_evidence rows match across policies.
    expected_no_evidence = "tolerance_no_evidence:tolerance_asset_not_derived_at_this_batch"
    assert plain_mixed["outcome"] == "not_assessed"
    assert plain_mixed["reason"] == expected_no_evidence
    assert (sealed_mixed["outcome"], sealed_mixed["reason"], sealed_mixed["status"]) == (
        "not_assessed",
        expected_no_evidence,
        "not_verified",
    )
    assert (
        (unresolved_direct["outcome"], unresolved_direct["reason"])
        == (
            unresolved_sealed["outcome"],
            unresolved_sealed["reason"],
        )
        == ("within_tolerance", NOT_ASSESSED_AGAINST_TOL001)
    )
    assert (failed_mixed["outcome"], failed_mixed["reason"], failed_mixed["tolerance_status"]) == (
        "outside_tolerance",
        "outside_derived_tolerance",
        "failed",
    )


def test_should_refuse_nan_missing_diff_and_zero_median_when_judging_reference_line() -> None:
    # Given: comparison rows with NaN not first, a missing difference key, and a zero median.
    nan_rows: list[JsonObject] = [
        {"differences": {"maximum_absolute_difference": 0.01}},
        {"differences": {"maximum_absolute_difference": float("nan")}},
    ]
    zero_median_row: list[JsonObject] = [
        {
            "differences": {"element_count": 4, "maximum_absolute_difference": 0.01},
            "tolerance": {
                "status": "no_evidence",
                "reason_id": "tolerance_asset_not_derived_at_this_batch",
                "unresolved_requirement_count": 0,
            },
        }
    ]
    # When: validating differences, evaluating a zero median, and judging the check outcome.
    zero_median_outcome = reference_check.evaluate_check_outcome(
        zero_median_row,
        reference_check.SmokePolicy(reference_median=0.0, benchmark_verdict=True),
    )
    # Then: invalid inputs raise BenchmarkError and zero median yields its own reason code & words.
    with pytest.raises(BenchmarkError, match="finite and nonnegative"):
        validated_maximum_difference(nan_rows)
    with pytest.raises(BenchmarkError, match="lacks maximum_absolute_difference"):
        validated_maximum_difference([{"differences": {}}])
    with pytest.raises(BenchmarkError, match="reference median magnitude must be positive"):
        evaluate_reference_line(0.01, 0.0)
    assert (zero_median_outcome["outcome"], zero_median_outcome["reason"]) == (
        "not_assessed",
        ZERO_REFERENCE_MEDIAN_REASON,
    )
    assert zero_median_outcome["reference_line"] is None
    zero_words = reference_reason_words(ZERO_REFERENCE_MEDIAN_REASON)
    assert "zero median" in zero_words
    assert "no 251-example" not in zero_words


def test_should_refuse_nonfinite_reference_when_computing_smoke_threshold_or_differences() -> None:
    # Given: a reference TensorRecord containing NaN and a finite engine TensorRecord.
    nan_payload = np.array([_BF16_QNAN_WORD, 0x3F80], dtype="<u2").tobytes()
    finite_payload = np.array([0x3F80, 0x3F80], dtype="<u2").tobytes()
    bad_ref = TensorRecord(name="output", dtype=TensorDType.BF16, shape=(2,), payload=nan_payload)
    engine = TensorRecord(name="output", dtype=TensorDType.BF16, shape=(2,), payload=finite_payload)
    # When: computing reference median or output differences against the non-finite reference.
    with pytest.raises(BenchmarkError, match="reference output is not finite") as median_err:
        median_reference_magnitude(bad_ref)
    with pytest.raises(BenchmarkError, match="reference output is not finite") as diff_err:
        output_differences(bad_ref, engine)
    # Then: both helpers fail closed with BENCH_REFERENCE_CHECK.
    assert median_err.value.code == "BENCH_REFERENCE_CHECK"
    assert diff_err.value.code == "BENCH_REFERENCE_CHECK"


def test_should_name_ten_percent_line_without_internal_words_when_rendering_preview() -> None:
    # Given: check records passing or failing the 10% line vs derived TOL-001.
    diff: JsonObject = {"maximum_absolute_difference": "0.001", "maximum_ulp_distance": 1}
    smoke_record: JsonObject = {
        "outcome": "within_tolerance",
        "reason": NOT_ASSESSED_AGAINST_TOL001,
        "compared_value_count": 16,
        "comparisons": [{"differences": diff}],
    }
    failed_line_record: JsonObject = {
        "outcome": "outside_tolerance",
        "reason": "smoke_line_exceeded",
        "compared_value_count": 16,
        "comparisons": [{"differences": diff}],
    }
    derived_record: JsonObject = {
        "outcome": "within_tolerance",
        "reason": None,
        "compared_value_count": 16,
        "comparisons": [{"differences": diff}],
    }
    # When: rendering plain-English preview-page reference text for each record.
    smoke_text = reference_text(smoke_record)
    failed_text = reference_text(failed_line_record)
    derived_text = reference_text(derived_record)
    # Then: 10% line wording appears without internal "smoke line" terminology.
    assert "not assessed against TOL-001" in smoke_text
    assert "within the 10% line" in smoke_text
    assert "smoke line" not in smoke_text
    assert "(16 values compared)" in smoke_text
    assert "exceeded the 10% limit" in failed_text
    assert "smoke line" not in failed_text
    assert derived_text == "matches the reference within tolerance (16 values compared)"
