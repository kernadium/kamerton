"""Identity-binding and cold/warm lookup controls for the batch-1 network smoke threshold."""

from __future__ import annotations

import copy
import json
from contextlib import closing
from pathlib import Path

import numpy as np
import pytest
from kamerton_benchmark.cli import main
from kamerton_benchmark.forward_session.distinct_examples import (
    DESCRIPTOR_FIELD,
    DISTINCT_EXAMPLE_COUNT,
)
from kamerton_benchmark.forward_session.reference.asset_refusal import (
    BF16_NONDISCRIMINATING_REASON,
)
from kamerton_benchmark.forward_session.reference.line_judge import evaluate_reference_line
from kamerton_benchmark.forward_session.reference.source import reference_source
from kamerton_benchmark.forward_session.reference.words import ZERO_REFERENCE_MEDIAN_REASON
from kamerton_benchmark.forward_session.reference_answer import (
    ANSWER_FILE,
    ANSWER_SCHEMA,
    COMMITTED_ANSWER_DIRECTORY,
    OUTPUT_COMPARISON_ID,
    TOLERANCE_PHASE,
    answer_folder,
    answer_identity,
)
from kamerton_benchmark.forward_session.reference_examples import (
    EXAMPLES_SCHEMA,
    network_examples_digest,
    network_reference_median,
)
from kamerton_benchmark.forward_session.reference_record import (
    check_path,
    load_reference_check,
    seal_forward_correctness_bundles,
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
    require_array,
    require_object,
    sha256_bytes,
)
from kamerton_benchmark.publication.public_rows.bundle_checks import (
    forward_output_check_from_bundle,
)
from kamerton_benchmark.storage.store import FileStore
from kamerton_canonical.data_type.bfloat16 import bfloat16_bits_from_float64
from kamerton_canonical.tensorpack import TensorDType, TensorRecord, encode_tensorpack

from .batch1_smoke_support import stage_refused_network_batch1_repo
from .reference_support import (
    EXECUTION,
    PLAN_FOLDER,
    SOURCE_ROOT,
    reference,
    write_result,
)
from .test_correctness_bundles import _timing_work_bundle

_EXPECTED_NETWORK_TWO_MEDIAN = 0.7265625
_EXPECTED_NETWORK_TWO_EXAMPLES_SHA256 = (
    "e885892fd28f8e04cbf01a05de03e5f6eba1d35f2e9b16857b18dc8239574f56"
)
_EXPECTED_NETWORK_TWO_EXAMPLES_BYTES = 32256
_EXPECTED_DISTINCT_EXAMPLE_COUNT = 251
_EXPECTED_UNIT_MEDIAN = 1.0


def _mutated_identity(base: JsonObject, field: str) -> JsonObject:
    mutated = copy.deepcopy(base)
    if field == "weights":
        require_object(mutated["weights"], "weights")["sha256"] = "0" * 64
    elif field == "initialization_input":
        require_object(mutated["initialization_input"], "init")["sha256"] = "1" * 64
    elif field == "reference_profile":
        require_object(mutated["reference_profile"], "profile")["canonical_numerics_id"] = (
            "stale_numerics_profile_v0"
        )
    elif field == "reference_source":
        require_object(mutated["reference_source"], "source")["sha256"] = "2" * 64
    elif field == "examples":
        require_object(mutated["examples"], "examples")["sha256"] = "3" * 64
    else:
        raise AssertionError(f"unsupported mutation field: {field}")
    return mutated


@pytest.mark.parametrize(
    "field",
    [
        pytest.param("weights", id="different-weights"),
        pytest.param("initialization_input", id="different-initialization-input"),
        pytest.param("reference_profile", id="stale-numeric-profile"),
        pytest.param("reference_source", id="different-reference-source"),
        pytest.param("examples", id="different-examples-digest"),
    ],
)
def test_should_reject_mismatched_committed_examples_identity_when_looked_up_cold_or_warm(
    field: str,
) -> None:
    # Given: the committed Network-2 251-example answer identity and a single-field mismatch.
    golden = SOURCE_ROOT / COMMITTED_ANSWER_DIRECTORY / "9ebfaf7feb6d9e03024686906308e1e9"
    document = load_json(golden / ANSWER_FILE, "committed answer")
    authentic = require_object(document["identity"], "identity")
    mismatched = _mutated_identity(authentic, field)

    # When: querying cold (mismatched before authentic) and warm (mismatched after authentic).
    mismatched_examples = require_object(mismatched["examples"], "mismatched examples")
    authentic_examples = require_object(authentic["examples"], "authentic examples")
    cold_mismatched = network_reference_median(
        SOURCE_ROOT, mismatched, examples=mismatched_examples
    )
    authentic_median = network_reference_median(SOURCE_ROOT, authentic, examples=authentic_examples)
    warm_mismatched = network_reference_median(
        SOURCE_ROOT, mismatched, examples=mismatched_examples
    )

    # Then: only the exact full identity resolves the 0.7265625 median; mismatches return None.
    assert cold_mismatched is None
    assert authentic_median == _EXPECTED_NETWORK_TWO_MEDIAN
    assert warm_mismatched is None


def _setup_batch1_examples_repo(
    root: Path, *, identity_overrides: JsonObject | None = None
) -> tuple[JsonObject, JsonObject, JsonObject, bytes]:
    weights_digest, identity, examples_digest, batch1_record, _median = (
        stage_refused_network_batch1_repo(
            root, example_magnitude=1.0, identity_overrides=identity_overrides
        )
    )
    return weights_digest, identity, examples_digest, encode_tensorpack((batch1_record,))


@pytest.mark.parametrize(
    ("field", "override_value"),
    [
        pytest.param("weights", {"byte_count": 128, "sha256": "0" * 64}, id="different-weights"),
        pytest.param(
            "reference_profile",
            {"canonical_numerics_id": "stale_profile_v0", "controls": {}},
            id="stale-numeric-profile",
        ),
        pytest.param(
            "reference_source",
            {"package": "kamerton_canonical", "sha256": "2" * 64},
            id="different-reference-source",
        ),
        pytest.param(
            "examples",
            {"byte_count": 32256, "sha256": "3" * 64},
            id="different-examples-digest",
        ),
    ],
)
def test_should_give_no_verdict_when_only_mismatched_examples_answer_exists_for_batch1(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    field: str,
    override_value: JsonObject,
) -> None:
    # Given: a valid batch-1 answer for one identity and a 251-example candidate whose bound field
    # differs, tested in both cold and warm orders alongside a matching repository.
    warm_root = tmp_path / "repo-matching"
    _, warm_identity, warm_examples, _ = _setup_batch1_examples_repo(warm_root)
    mismatch_root = tmp_path / "repo-mismatch"
    weights_digest, identity, mismatch_examples, exact_output = _setup_batch1_examples_repo(
        mismatch_root, identity_overrides={field: override_value}
    )

    # When: checking cold (before any authentic lookup), warming with the matching repository,
    # and checking warm via both CLI reference-check and sealed correctness bundling.
    cold_median = network_reference_median(mismatch_root, identity, examples=mismatch_examples)
    warm_median = network_reference_median(warm_root, warm_identity, examples=warm_examples)
    warm_mismatch_median = network_reference_median(
        mismatch_root, identity, examples=mismatch_examples
    )
    cli_bundle = write_result(
        mismatch_root / "build/benchmark", mismatch_root, [(4, exact_output, weights_digest)]
    )
    cli_exit = main(
        [
            "reference-check",
            "--bundle",
            str(cli_bundle),
            "--repository-root",
            str(mismatch_root),
            "--json",
        ]
    )
    cli_envelope = require_object(json.loads(capsys.readouterr().out), "cli envelope")
    cli_record = load_reference_check(cli_bundle)
    with closing(FileStore(mismatch_root / "build/benchmark")) as store:
        work, raw, _bundle_id = _timing_work_bundle(
            store, mismatch_root, exact_output, weights_digest, cell_id=f"cell-{field}"
        )
        entries = seal_forward_correctness_bundles(mismatch_root, store, work, raw)
        assert entries is not None and len(entries) == 1
        sealed_record = load_json(
            store.root / str(require_object(entries[0], "entry")["path"]) / "record.json",
            "sealed record",
            canonical=True,
        )

    # Then: both cold and warm lookups return None and both check paths give no verdict.
    assert cold_median is None
    assert warm_median == _EXPECTED_UNIT_MEDIAN
    assert warm_mismatch_median is None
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


def test_should_derive_exact_committed_examples_digest_when_network2_batch1_profile_materializes(
    tmp_path: Path,
) -> None:
    # Given: a materialized Network-2 batch-1 diagnostic workload (no distinct_examples field).
    profile_rel = Path("benchmarks/profiles/network-2-batch1.json")
    (tmp_path / profile_rel).parent.mkdir(parents=True)
    (tmp_path / profile_rel).write_bytes((SOURCE_ROOT / profile_rel).read_bytes())
    profile = load_workload_profile(tmp_path, profile_rel)
    with closing(FileStore(tmp_path / "build")) as store:
        workload_ref = materialize_workload_profile(
            tmp_path, store, Path("build/operands-b1"), profile, step_count=4
        )
    workload = load_json(tmp_path / str(workload_ref["path"]), "batch1 workload")

    # When: deriving the expected 251-example digest from the batch-1 diagnostic descriptor, and
    # tampering input_stream_id on a copy of the descriptor.
    derived = network_examples_digest(tmp_path, workload)
    manifest_ref = require_object(workload["scenario_manifest"], "scenario_manifest")
    tampered_desc = load_json(tmp_path / str(manifest_ref["path"]), "descriptor")
    tampered_desc["input_stream_id"] = "999999999"
    tampered_bytes = canonical_json_bytes(tampered_desc)
    tampered_path = tmp_path / "build/operands-b1/tampered-descriptor.json"
    tampered_path.write_bytes(tampered_bytes)
    tampered_workload: JsonObject = {
        **workload,
        "scenario_manifest": {
            "path": tampered_path.relative_to(tmp_path).as_posix(),
            "byte_count": len(tampered_bytes),
            "sha256": sha256_bytes(tampered_bytes),
        },
    }
    tampered_derived = network_examples_digest(tmp_path, tampered_workload)

    # Then: the authentic batch-1 descriptor yields the exact committed 251-example digest, while
    # a mismatched stream id refuses by returning None.
    assert derived == {
        "byte_count": _EXPECTED_NETWORK_TWO_EXAMPLES_BYTES,
        "sha256": _EXPECTED_NETWORK_TWO_EXAMPLES_SHA256,
    }
    assert tampered_derived is None
    assert DISTINCT_EXAMPLE_COUNT == _EXPECTED_DISTINCT_EXAMPLE_COUNT
    golden = SOURCE_ROOT / COMMITTED_ANSWER_DIRECTORY / "9ebfaf7feb6d9e03024686906308e1e9"
    committed_id = require_object(
        load_json(golden / ANSWER_FILE, "committed answer")["identity"], "identity"
    )
    assert answer_folder(committed_id).name == "9ebfaf7feb6d9e03024686906308e1e9"


def _write_bf16_output_answer(
    root: Path,
    identity: JsonObject,
    weights_digest: JsonObject,
    output_bytes: bytes,
    *,
    refusal: JsonObject | None = None,
) -> None:
    out_sha = sha256_bytes(output_bytes)
    folder = root / COMMITTED_ANSWER_DIRECTORY / answer_folder(identity).name
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"{out_sha}.tpk").write_bytes(output_bytes)
    doc: JsonObject = {
        "schema": ANSWER_SCHEMA,
        "identity": identity,
        "parameters": weights_digest,
        "output": {"path": f"{out_sha}.tpk", "byte_count": len(output_bytes), "sha256": out_sha},
        "tolerance_asset": None,
        "reference_source": reference_source(),
    }
    if refusal is not None:
        doc["tolerance_asset_refusal"] = refusal
    (folder / ANSWER_FILE).write_bytes(canonical_json_bytes(doc))


def _bf16_output_tpk(values: list[float]) -> bytes:
    words = [bfloat16_bits_from_float64(value) for value in values]
    return encode_tensorpack(
        (
            TensorRecord(
                name="output",
                dtype=TensorDType.BF16,
                shape=(len(values), 1),
                payload=np.asarray(words, dtype="<u2").tobytes(),
            ),
        )
    )


def _stage_diagnostic_batch1_network_repo(
    root: Path, profile_relative: str, *, median: float = 1.0
) -> tuple[JsonObject, bytes, bytes]:
    """Materialize a real Network 1 or Network 2 batch-1 profile without distinct_examples."""
    (root / ".git").mkdir(parents=True, exist_ok=True)
    for rel in (Path("spec/decisions/NUMERICS-001.json"), Path(profile_relative)):
        reference(root, rel, (SOURCE_ROOT / rel).read_bytes())
    profile = load_workload_profile(root, Path(profile_relative))
    with closing(FileStore(root / "build")) as store:
        workload_ref = materialize_workload_profile(root, store, PLAN_FOLDER, profile, step_count=1)
    workload = load_json(root / str(workload_ref["path"]), "batch1 workload")
    manifest_ref = require_object(workload["scenario_manifest"], "scenario_manifest")
    descriptor = load_json(root / str(manifest_ref["path"]), "batch1 descriptor")
    assert DESCRIPTOR_FIELD not in descriptor
    examples_digest = network_examples_digest(root, workload)
    assert examples_digest is not None
    weights_bytes = encode_tensorpack(
        (TensorRecord(name="w", dtype=TensorDType.BF16, shape=(1,), payload=b"\x80\x3f"),)
    )
    weights_digest: JsonObject = {
        "byte_count": len(weights_bytes),
        "sha256": sha256_bytes(weights_bytes),
    }
    step0 = require_object(require_array(workload["steps"], "steps")[0], "step 0")
    input_ref = require_object(step0["input"], "step 0 input")
    plan_doc: JsonObject = {
        "cells": [{"requested_execution": EXECUTION, "training_profile": workload_ref}]
    }
    reference(root, PLAN_FOLDER / "plan.json", canonical_json_bytes(plan_doc))
    reference(root, PLAN_FOLDER / "workload.json", canonical_json_bytes(workload))
    batch1_id = answer_identity(root, workload, EXECUTION, input_ref, weights_digest)
    _write_bf16_output_answer(
        root,
        batch1_id,
        weights_digest,
        _bf16_output_tpk([1.0]),
        refusal={
            "reason_id": BF16_NONDISCRIMINATING_REASON,
            "phase": TOLERANCE_PHASE,
            "comparison_id": OUTPUT_COMPARISON_ID,
        },
    )
    ex_id: JsonObject = {
        "schema": EXAMPLES_SCHEMA,
        "model_configuration": batch1_id["model_configuration"],
        "numeric_mode": batch1_id["numeric_mode"],
        "initialization_input": batch1_id["initialization_input"],
        "weights": weights_digest,
        "reference_profile": batch1_id["reference_profile"],
        "reference_source": batch1_id["reference_source"],
        "examples": examples_digest,
        "example_count": DISTINCT_EXAMPLE_COUNT,
    }
    _write_bf16_output_answer(
        root, ex_id, weights_digest, _bf16_output_tpk([median] * DISTINCT_EXAMPLE_COUNT)
    )
    return weights_digest, _bf16_output_tpk([1.05]), _bf16_output_tpk([1.2])


@pytest.mark.parametrize(
    "profile_relative",
    [
        pytest.param("benchmarks/profiles/network-1-batch1.json", id="network-1-batch1"),
        pytest.param("benchmarks/profiles/network-2-batch1.json", id="network-2-batch1"),
    ],
)
def test_should_resolve_batch1_line_via_examples_digest_when_checked_end_to_end(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    profile_relative: str,
) -> None:
    # Given: a real materialized Network 1 or Network 2 batch-1 workload with no distinct_examples.
    root = tmp_path / "repo"
    weights_digest, pass_out, fail_out = _stage_diagnostic_batch1_network_repo(
        root, profile_relative
    )

    # When: CLI reference-check and sealed correctness bundling run on passing and failing outputs.
    pass_bundle = write_result(
        root / "build/benchmark", root, [(4, pass_out, weights_digest)], cell="pass"
    )
    fail_bundle = write_result(
        root / "build/benchmark", root, [(4, fail_out, weights_digest)], cell="fail"
    )
    pass_exit = main(
        ["reference-check", "--bundle", str(pass_bundle), "--repository-root", str(root), "--json"]
    )
    capsys.readouterr()
    fail_exit = main(
        ["reference-check", "--bundle", str(fail_bundle), "--repository-root", str(root), "--json"]
    )
    capsys.readouterr()
    pass_cli = load_reference_check(pass_bundle)
    fail_cli = load_reference_check(fail_bundle)
    with closing(FileStore(root / "build/benchmark")) as store:
        pass_work, pass_raw, _ = _timing_work_bundle(
            store, root, pass_out, weights_digest, cell_id="sealed-pass"
        )
        fail_work, fail_raw, _ = _timing_work_bundle(
            store, root, fail_out, weights_digest, cell_id="sealed-fail"
        )
        pass_entries = seal_forward_correctness_bundles(root, store, pass_work, pass_raw)
        fail_entries = seal_forward_correctness_bundles(root, store, fail_work, fail_raw)
        assert pass_entries and fail_entries
        pass_sealed = load_json(
            store.root / str(require_object(pass_entries[0], "entry")["path"]) / "record.json",
            "sealed pass record",
            canonical=True,
        )
        fail_sealed = load_json(
            store.root / str(require_object(fail_entries[0], "entry")["path"]) / "record.json",
            "sealed fail record",
            canonical=True,
        )

    # Then: CLI and sealed paths both resolve the 251-example line via diagnostic_examples_digest.
    assert pass_exit == 0 and fail_exit == 1
    assert pass_cli is not None and fail_cli is not None
    assert (pass_cli["outcome"], pass_cli["tolerance_status"]) == (
        "within_tolerance",
        "no_evidence",
    )
    assert require_object(pass_cli["reference_line"], "line")["exceeded"] is False
    assert (fail_cli["outcome"], fail_cli["reason"]) == ("outside_tolerance", "smoke_line_exceeded")
    assert require_object(fail_cli["reference_line"], "line")["exceeded"] is True
    assert (pass_sealed["outcome"], pass_sealed["status"]) == ("within_tolerance", "verified")
    assert (fail_sealed["outcome"], fail_sealed["status"], fail_sealed["reason"]) == (
        "outside_tolerance",
        "failed",
        "smoke_line_exceeded",
    )
    assert forward_output_check_from_bundle(root, pass_bundle)["outcome"] == "passed"
    assert forward_output_check_from_bundle(root, fail_bundle)["outcome"] == "failed"

    # A coherent line from a different median must not turn the bound check into a pass.
    diff = require_object(require_array(fail_cli["comparisons"], "comparisons")[0], "comparison")
    magnitude = require_object(diff["differences"], "differences")["maximum_absolute_difference"]
    assert isinstance(magnitude, float)
    forged = {
        **fail_cli,
        "outcome": "within_tolerance",
        "reason": None,
        "reference_line": evaluate_reference_line(magnitude, 2.5).as_dict(),
    }
    check_path(fail_bundle).write_bytes(canonical_json_bytes(forged))
    with pytest.raises(BenchmarkError, match="bound answer median"):
        forward_output_check_from_bundle(root, fail_bundle)


def test_should_preserve_the_answer_when_exporting_a_zero_bound_median(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # Given: a committed batch-one answer with a zero median.
    root = tmp_path / "repo"
    weights, output, _ = _stage_diagnostic_batch1_network_repo(
        root, "benchmarks/profiles/network-2-batch1.json", median=0.0
    )
    bundle = write_result(root / "build/benchmark", root, [(4, output, weights)], cell="zero")
    # When: the reference check runs against that answer.
    main(["reference-check", "--bundle", str(bundle), "--repository-root", str(root), "--json"])
    capsys.readouterr()
    retained = load_reference_check(bundle)
    # Then: the retained and exported checks distinguish zero from a missing answer.
    assert retained is not None and retained["reason"] == ZERO_REFERENCE_MEDIAN_REASON
    exported = forward_output_check_from_bundle(root, bundle)
    assert exported["outcome"] == "not_checked"
    assert exported["reason_code"] == ZERO_REFERENCE_MEDIAN_REASON
    assert exported["largest_difference_share_of_median"] is None
