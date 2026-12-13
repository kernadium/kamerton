"""The benchmark point correctness verdict uses the 10% median |ref| smoke check."""

from __future__ import annotations

import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import numpy as np
import pytest
from kamerton_benchmark.forward_session import reference_check
from kamerton_benchmark.forward_session.distinct_examples import (
    repeated_rows,
)
from kamerton_benchmark.forward_session.reference.line_judge import evaluate_reference_line
from kamerton_benchmark.forward_session.reference.metrics import median_reference_magnitude
from kamerton_benchmark.forward_session.reference.source import reference_source
from kamerton_benchmark.forward_session.reference.words import NOT_ASSESSED_AGAINST_TOL001
from kamerton_benchmark.forward_session.reference_answer import (
    ANSWER_FILE,
    ANSWER_SCHEMA,
    COMMITTED_ANSWER_DIRECTORY,
    answer_identity,
    load_reference_answer,
)
from kamerton_benchmark.forward_session.reference_check import _assess
from kamerton_benchmark.forward_session.reference_examples import network_reference_median
from kamerton_benchmark.forward_session.reference_record import (
    SessionOutput,
    summarize_correctness_bundles,
)
from kamerton_benchmark.forward_session.workload_profile import (
    load_workload_profile,
    materialize_workload_profile,
)
from kamerton_benchmark.jsonio import (
    BenchmarkError,
    JsonObject,
    canonical_json_bytes,
    load_json,
    require_object,
    sha256_bytes,
)
from kamerton_benchmark.storage.store import FileStore
from kamerton_canonical.data_type.bfloat16 import bfloat16_bits_from_float64
from kamerton_canonical.runner.artifacts.artifact_records import stored_tensor_records
from kamerton_canonical.tensorpack import TensorDType, TensorRecord, encode_tensorpack

from .reference_support import (
    answer_output,
    answer_weights,
    answered_root,
    moved_word,
)
from .test_correctness_bundles import _publish_sealed_bundle

_ROOT = Path(__file__).resolve().parents[5]
_EXPECTED_NETWORK_TWO_MEDIAN: Final = 0.7265625
_EXPECTED_BATCH_ONE_DRIFT_MEDIAN: Final = 1.7265625
_EXPECTED_BATCH_SIXTEEN_DRIFT_MEDIAN: Final = 0.87890625
_TEST_FAILING_DELTA: Final = 0.08
_TEST_PASSING_DELTA: Final = 0.06


def test_should_load_reference_answer_from_in_repo_benchmarks_directory_when_committed() -> None:
    # Given: the committed Network-2 BF16 reference answer in benchmarks/reference-answers/.
    golden_dir = _ROOT / "benchmarks/reference-answers/9ebfaf7feb6d9e03024686906308e1e9"
    document = load_json(golden_dir / "answer.json", "reference answer")
    identity = require_object(document["identity"], "identity")

    # When: load_reference_answer resolves the committed identity.
    answer = load_reference_answer(_ROOT, identity)

    # Then: answer is loaded with its reference path pointing to the committed directory.
    assert answer is not None
    assert answer.reference["path"] == str(
        COMMITTED_ANSWER_DIRECTORY / "9ebfaf7feb6d9e03024686906308e1e9" / "answer.json"
    )
    assert answer.output.shape == (251, 1)


def test_should_compute_exact_smoke_threshold_when_given_network_two_reference() -> None:
    # Given: the committed Network-2 BF16 reference output with median 0.7265625.
    golden_dir = _ROOT / "benchmarks/reference-answers/9ebfaf7feb6d9e03024686906308e1e9"
    document = load_json(golden_dir / "answer.json", "reference answer")
    answer = load_reference_answer(_ROOT, require_object(document["identity"], "identity"))
    assert answer is not None

    # When: median_reference_magnitude and evaluate_reference_line judge deltas at 10% of 0.7265625.
    median = median_reference_magnitude(answer.output)
    at_limit = evaluate_reference_line(0.07265625, median)
    above_limit = evaluate_reference_line(_TEST_FAILING_DELTA, median)

    # Then: median is 0.7265625 and evaluate_reference_line enforces the exact 10% boundary.
    assert median == _EXPECTED_NETWORK_TWO_MEDIAN
    assert at_limit.exceeded is False
    assert at_limit.largest_difference_share_of_median == "0.1"
    assert above_limit.exceeded is True


@dataclass(frozen=True, slots=True)
class _NetworkTwoFixture:
    root: Path
    execution: JsonObject
    binding: JsonObject
    model_cfg: JsonObject
    weights_ref: JsonObject
    init_input_ref: JsonObject
    scenario_manifest_ref: JsonObject
    batch1_manifest_ref: JsonObject
    examples_rec: TensorRecord
    golden_rec: TensorRecord


def _setup_network_two_benchmarks(root: Path) -> _NetworkTwoFixture:
    golden_dir = _ROOT / "benchmarks/reference-answers/9ebfaf7feb6d9e03024686906308e1e9"
    doc = load_json(golden_dir / "answer.json", "answer")
    golden_identity = require_object(doc["identity"], "identity")
    live_source = reference_source()
    golden_identity["reference_source"] = live_source
    doc["reference_source"] = live_source
    folder_key = sha256_bytes(canonical_json_bytes(golden_identity))[:32]
    target_golden = root / COMMITTED_ANSWER_DIRECTORY / folder_key
    target_golden.parent.mkdir(parents=True)
    shutil.copytree(golden_dir, target_golden)
    (target_golden / ANSWER_FILE).write_bytes(canonical_json_bytes(doc))

    model_cfg = require_object(golden_identity["model_configuration"], "model")
    weights_ref = require_object(golden_identity["weights"], "weights")
    init_input_ref = require_object(golden_identity["initialization_input"], "init")
    execution: JsonObject = {"compute_dtype": "bf16", "storage_dtype": "bf16"}
    binding: JsonObject = {"execution": execution, "scope": "session"}

    profile_path = Path("benchmarks/profiles/network-2-batch16.json")
    batch1_profile_path = Path("benchmarks/profiles/network-2-batch1.json")
    (root / profile_path).parent.mkdir(parents=True)
    shutil.copyfile(_ROOT / profile_path, root / profile_path)
    shutil.copyfile(_ROOT / batch1_profile_path, root / batch1_profile_path)
    profile = load_workload_profile(root, profile_path)
    batch1_profile = load_workload_profile(root, batch1_profile_path)
    store = FileStore(root / "build")
    mat_ref = materialize_workload_profile(
        root, store, Path("build/operands"), profile, step_count=4
    )
    mat_b1_ref = materialize_workload_profile(
        root, store, Path("build/operands-b1"), batch1_profile, step_count=1
    )
    mat_workload = load_json(root / str(mat_ref["path"]), "workload")
    mat_b1_workload = load_json(root / str(mat_b1_ref["path"]), "batch1 workload")
    scenario_manifest_ref = require_object(mat_workload["scenario_manifest"], "scenario_manifest")
    batch1_manifest_ref = require_object(
        mat_b1_workload["scenario_manifest"], "batch1 scenario_manifest"
    )

    examples_rec = stored_tensor_records((root / "build/operands/examples.tpk").read_bytes())[0]
    golden_rec = stored_tensor_records(
        (
            golden_dir / "88aac7612e79abc952816fdb5287f99dfd407e2868b0b4dcd2985c446a865a01.tpk"
        ).read_bytes()
    )[0]
    return _NetworkTwoFixture(
        root=root,
        execution=execution,
        binding=binding,
        model_cfg=model_cfg,
        weights_ref=weights_ref,
        init_input_ref=init_input_ref,
        scenario_manifest_ref=scenario_manifest_ref,
        batch1_manifest_ref=batch1_manifest_ref,
        examples_rec=examples_rec,
        golden_rec=golden_rec,
    )


def _setup_batch_one_reference(
    fixture: _NetworkTwoFixture,
) -> tuple[JsonObject, JsonObject, JsonObject, TensorRecord]:
    root = fixture.root
    input_b1_rec = TensorRecord(
        name="input",
        dtype=TensorDType.FP32,
        shape=(1, 32),
        payload=fixture.examples_rec.payload[: 32 * 4],
    )
    input_b1_bytes = encode_tensorpack((input_b1_rec,))
    (root / "build/input_b1.tpk").write_bytes(input_b1_bytes)
    input_b1_ref: JsonObject = {
        "path": "build/input_b1.tpk",
        "byte_count": len(input_b1_bytes),
        "sha256": sha256_bytes(input_b1_bytes),
    }
    workload_b1: JsonObject = {
        "model_configuration": fixture.model_cfg,
        "workload_configuration": {"batch_size": 1, "loss_identity": "mean_squared_error"},
        "initialization_input": fixture.init_input_ref,
        "scenario_manifest": fixture.batch1_manifest_ref,
        "steps": [{"input": input_b1_ref}],
    }
    ans_id_b1 = answer_identity(
        root, workload_b1, fixture.execution, input_b1_ref, fixture.weights_ref
    )
    ans_folder_b1 = (
        root / COMMITTED_ANSWER_DIRECTORY / sha256_bytes(canonical_json_bytes(ans_id_b1))[:32]
    )
    ans_folder_b1.mkdir(parents=True)
    row0_rec = TensorRecord(
        name="output", dtype=TensorDType.BF16, shape=(1, 1), payload=fixture.golden_rec.payload[:2]
    )
    row0_tpk = encode_tensorpack((row0_rec,))
    row0_sha = sha256_bytes(row0_tpk)
    (ans_folder_b1 / f"{row0_sha}.tpk").write_bytes(row0_tpk)
    doc_b1: JsonObject = {
        "schema": ANSWER_SCHEMA,
        "identity": ans_id_b1,
        "output": {"path": f"{row0_sha}.tpk", "byte_count": len(row0_tpk), "sha256": row0_sha},
        "parameters": fixture.weights_ref,
        "tolerance_asset": None,
        "reference_source": reference_source(),
    }
    (ans_folder_b1 / ANSWER_FILE).write_bytes(canonical_json_bytes(doc_b1))
    return workload_b1, input_b1_ref, ans_id_b1, row0_rec


def _assess_smoke_perturbation(
    fixture: _NetworkTwoFixture,
    target: tuple[Path, JsonObject, JsonObject],
    base_floats: np.ndarray[tuple[int, ...], np.dtype[np.float32]],
    delta: float,
) -> JsonObject | None:
    bundle, ident, data_ref = target
    batch_size = base_floats.shape[0]
    codes = [
        bfloat16_bits_from_float64(float(sample_value + delta)) for sample_value in base_floats
    ]
    rec = TensorRecord(
        name="output",
        dtype=TensorDType.BF16,
        shape=(batch_size, 1),
        payload=np.array(codes, dtype="<u2").tobytes(),
    )
    sess = SessionOutput(
        parameters=fixture.weights_ref, data=data_ref, output=encode_tensorpack((rec,))
    )
    return _assess(fixture.root, bundle, [(ident, sess)], fixture.binding, benchmark_verdict=True)


def test_should_maintain_same_smoke_threshold_when_batch_size_varies(
    tmp_path: Path,
) -> None:
    # Given: a mock repository holding committed Network-2 BF16 reference answer and profile.
    root = tmp_path / "repo"
    root.mkdir(parents=True)
    (root / ".git").mkdir()
    (root / "spec/decisions").mkdir(parents=True)
    shutil.copyfile(
        _ROOT / "spec/decisions/NUMERICS-001.json",
        root / "spec/decisions/NUMERICS-001.json",
    )

    fixture = _setup_network_two_benchmarks(root)
    golden_words = np.frombuffer(fixture.golden_rec.payload, dtype="<u2")
    golden_floats = (golden_words.astype("<u4") << 16).view("<f4")

    workload_b1, input_b1_ref, ans_id_b1, row0_rec = _setup_batch_one_reference(fixture)

    # Negative controls: verify per-batch medians (1.7265625 at batch 1, 0.87890625 at batch 16)
    # would wrongly pass a 0.08 perturbation under the 10% line.
    per_batch_median_b1 = median_reference_magnitude(row0_rec)
    per_batch_median_b16 = median_reference_magnitude(repeated_rows(fixture.golden_rec, 16))
    assert per_batch_median_b1 == _EXPECTED_BATCH_ONE_DRIFT_MEDIAN
    assert per_batch_median_b16 == _EXPECTED_BATCH_SIXTEEN_DRIFT_MEDIAN
    assert evaluate_reference_line(_TEST_FAILING_DELTA, per_batch_median_b1).exceeded is False
    assert evaluate_reference_line(_TEST_FAILING_DELTA, per_batch_median_b16).exceeded is False
    assert (
        evaluate_reference_line(_TEST_FAILING_DELTA, _EXPECTED_NETWORK_TWO_MEDIAN).exceeded is True
    )

    # When: benchmark correctness is assessed across batch sizes (1, 16, 64) via _assess with
    # perturbations +0.06 (< 0.07265625) and +0.08 (> 0.07265625).
    results: dict[int, tuple[JsonObject | None, JsonObject | None]] = {}
    for batch_size in (1, 16, 64):
        bundle = root / f"bundle_{batch_size}"
        bundle.mkdir()
        data_ref: JsonObject
        ident: JsonObject
        base_floats: np.ndarray[tuple[int, ...], np.dtype[np.float32]]
        if batch_size == 1:
            (bundle / "profile.json").write_bytes(canonical_json_bytes(workload_b1))
            (bundle / "plan.json").write_bytes(
                canonical_json_bytes({"cells": [{"requested_execution": fixture.execution}]})
            )
            data_ref, ident, base_floats = input_b1_ref, ans_id_b1, golden_floats[:1]
        else:
            rep_input = repeated_rows(fixture.examples_rec, batch_size)
            rep_bytes = encode_tensorpack((rep_input,))
            (bundle / "input.tpk").write_bytes(rep_bytes)
            data_ref = {
                "path": str((bundle / "input.tpk").relative_to(root)),
                "byte_count": len(rep_bytes),
                "sha256": sha256_bytes(rep_bytes),
            }
            workload_b: JsonObject = {
                "model_configuration": fixture.model_cfg,
                "workload_configuration": {
                    "batch_size": batch_size,
                    "loss_identity": "mean_squared_error",
                },
                "initialization_input": fixture.init_input_ref,
                "scenario_manifest": fixture.scenario_manifest_ref,
                "steps": [{"input": data_ref}],
            }
            (bundle / "profile.json").write_bytes(canonical_json_bytes(workload_b))
            (bundle / "plan.json").write_bytes(
                canonical_json_bytes({"cells": [{"requested_execution": fixture.execution}]})
            )
            ident = answer_identity(
                root, workload_b, fixture.execution, data_ref, fixture.weights_ref
            )
            base_rep = repeated_rows(fixture.golden_rec, batch_size)
            base_floats = (np.frombuffer(base_rep.payload, dtype="<u2").astype("<u4") << 16).view(
                "<f4"
            )

        target = (bundle, ident, data_ref)
        res_06 = _assess_smoke_perturbation(fixture, target, base_floats, _TEST_PASSING_DELTA)
        res_08 = _assess_smoke_perturbation(fixture, target, base_floats, _TEST_FAILING_DELTA)
        results[batch_size] = (res_06, res_08)

    # Then: all batch sizes enforce the identical 0.07265625 smoke line:
    # +0.06 verifies and +0.08 fails with smoke_line_exceeded across batch 1, 16, and 64.
    for batch_size, (res_06, res_08) in results.items():
        assert res_06 is not None, f"Batch {batch_size} +0.06 assess returned None"
        assert res_06["outcome"] == "within_tolerance"
        assert res_06["status"] == "verified"
        assert res_08 is not None, f"Batch {batch_size} +0.08 assess returned None"
        assert res_08["outcome"] == "outside_tolerance"
        assert res_08["reason"] == "smoke_line_exceeded"
        assert res_08["status"] == "failed"


def test_should_resolve_smoke_threshold_when_network_identity_is_known() -> None:
    # Given: known Network-2 BF16 identity.
    golden_dir = _ROOT / "benchmarks/reference-answers/9ebfaf7feb6d9e03024686906308e1e9"
    document = load_json(golden_dir / "answer.json", "reference answer")
    identity = require_object(document["identity"], "identity")
    examples = require_object(identity["examples"], "examples")

    # When: network_reference_median is called on the known network with its examples digest.
    median = network_reference_median(_ROOT, identity, examples=examples)

    # Then: the bound 251-example median is resolved directly from the committed answer.
    assert median == _EXPECTED_NETWORK_TWO_MEDIAN


def test_should_refuse_when_answer_file_is_damaged(tmp_path: Path) -> None:
    # Given: a corrupted answer.json at the exact bound examples identity folder.
    golden_dir = _ROOT / "benchmarks/reference-answers/9ebfaf7feb6d9e03024686906308e1e9"
    document = load_json(golden_dir / "answer.json", "reference answer")
    identity = require_object(document["identity"], "identity")
    examples = require_object(identity["examples"], "examples")
    corrupt_dir = tmp_path / COMMITTED_ANSWER_DIRECTORY / "9ebfaf7feb6d9e03024686906308e1e9"
    corrupt_dir.mkdir(parents=True)
    (corrupt_dir / "answer.json").write_text("{malformed_json: true", encoding="utf-8")

    # When: network_reference_median attempts to read the corrupted answer.
    with pytest.raises(BenchmarkError) as refusal:
        network_reference_median(tmp_path, identity, examples=examples)

    # Then: it refuses rather than silently picking another median.
    assert isinstance(refusal.value, BenchmarkError)


def test_should_verify_benchmark_point_when_outputs_differ_within_ten_percent_of_median(
    tmp_path: Path,
) -> None:
    # Given: stored answers and engine outputs perturbed by a non-zero delta
    # strictly within the 10% smoke line.
    root, _plan = answered_root(tmp_path, batch_size=1, with_network_examples=True)
    perturbed = moved_word(answer_output(root), 2)
    weights = answer_weights(root)

    # When: correctness sealing runs on outputs perturbed within the smoke line.
    _published, _manifest, _identity, _raw, entries = _publish_sealed_bundle(
        root, perturbed, weights, require_preexisting=True
    )

    # Then: correctness verdict is verified, TOL-001 noted as informational only.
    assert len(entries) == 1
    entry = entries[0]
    assert isinstance(entry, dict)
    assert entry["status"] == "verified"
    assert entry["outcome"] == "within_tolerance"
    record = load_json(root / "build/benchmark" / str(entry["path"]) / "record.json", "record")
    assert record["reason"] == NOT_ASSESSED_AGAINST_TOL001
    summary = summarize_correctness_bundles(entries)
    assert summary["status"] == "verified"


def test_should_fail_benchmark_point_when_derived_tolerance_fails_inside_ten_percent_line(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: stored answers under a judge that resolves a tight TOL-001 floor,
    # and engine outputs perturbed by 2 steps (exceeds tight floor while inside the 10% line).
    root, _plan = answered_root(tmp_path, batch_size=1, with_network_examples=True)
    monkeypatch.setattr(
        reference_check,
        "output_tolerance",
        lambda _ans, _eng: {
            "status": "derived",
            "passed": False,
            "error_norm": 0.015625,
            "effective_limit": 0.001,
            "failure_reason_ids": ["forward_limit_exceeded"],
        },
    )
    perturbed = moved_word(answer_output(root), 2)
    weights = answer_weights(root)

    # When: correctness sealing runs.
    _published, _manifest, _identity, _raw, entries = _publish_sealed_bundle(
        root, perturbed, weights, require_preexisting=True
    )

    # Then: a derived TOL-001 failure is never absorbed into a verified verdict, even inside 10%.
    assert len(entries) == 1
    entry = entries[0]
    assert isinstance(entry, dict)
    assert entry["status"] == "failed"
    assert entry["outcome"] == "outside_tolerance"
    record = load_json(root / "build/benchmark" / str(entry["path"]) / "record.json", "record")
    assert record["reason"] == "outside_derived_tolerance"
    assert record["tolerance_status"] == "failed"
    assert record["tolerance_reason"] is None
    line = require_object(record["reference_line"], "reference_line")
    assert line["exceeded"] is False
    summary = summarize_correctness_bundles(entries)
    assert summary["status"] == "failed"


def test_should_fail_benchmark_point_when_outputs_exceed_smoke_line_threshold(
    tmp_path: Path,
) -> None:
    # Given: stored answers and engine outputs perturbed to exceed the 10% smoke threshold.
    root, _plan = answered_root(tmp_path, batch_size=1, with_network_examples=True)
    base_output = answer_output(root)
    record = stored_tensor_records(base_output)[0]
    words = np.frombuffer(record.payload, dtype="<u2")
    values = (words.astype("<u4") << 16).view("<f4")
    shifted = np.asarray(
        [bfloat16_bits_from_float64(float(item) + 10.0) for item in values], dtype="<u2"
    )
    perturbed = encode_tensorpack(
        (
            TensorRecord(
                name=record.name,
                dtype=record.dtype,
                shape=record.shape,
                payload=shifted.tobytes(),
            ),
        )
    )
    weights = answer_weights(root)

    # When: correctness sealing runs on outputs exceeding the smoke line.
    _published, _manifest, _identity, _raw, entries = _publish_sealed_bundle(
        root, perturbed, weights, require_preexisting=True
    )

    # Then: correctness verdict is failed with outcome outside_tolerance.
    assert len(entries) == 1
    entry = entries[0]
    assert isinstance(entry, dict)
    assert entry["status"] == "failed"
    assert entry["outcome"] == "outside_tolerance"
    summary = summarize_correctness_bundles(entries)
    assert summary["status"] == "failed"


def test_should_fail_benchmark_point_when_outputs_contain_nan_or_inf(
    tmp_path: Path,
) -> None:
    # Given: stored answers and engine outputs containing non-finite NaN values.
    root, _plan = answered_root(tmp_path, batch_size=1, with_network_examples=True)
    base_output = answer_output(root)
    record = stored_tensor_records(base_output)[0]
    words = np.frombuffer(record.payload, dtype="<u2").copy()
    words[0] = 0x7FC0
    nonfinite = encode_tensorpack(
        (
            TensorRecord(
                name=record.name,
                dtype=record.dtype,
                shape=record.shape,
                payload=words.tobytes(),
            ),
        )
    )
    weights = answer_weights(root)

    # When: correctness sealing runs on outputs with NaN.
    _published, _manifest, _identity, _raw, entries = _publish_sealed_bundle(
        root, nonfinite, weights, require_preexisting=True
    )

    # Then: correctness verdict is failed with outside_tolerance outcome.
    assert len(entries) == 1
    entry = entries[0]
    assert isinstance(entry, dict)
    assert entry["status"] == "failed"
    assert entry["outcome"] == "outside_tolerance"
    summary = summarize_correctness_bundles(entries)
    assert summary["status"] == "failed"
