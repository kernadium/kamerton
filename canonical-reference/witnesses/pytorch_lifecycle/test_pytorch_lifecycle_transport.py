"""Direct tests for the shipped H1 CAS writer and fail-closed transport schema walker."""

import struct
from dataclasses import asdict
from pathlib import Path
from typing import Any, cast

import pytest

from kamerton_canonical.runner.artifacts.content_store import (
    ContentAddressedBundle,
    ContentObjectIdentity,
    check_bundle,
)
from kamerton_canonical.runner.protocol.request_records import decode_canonical_selection_json
from kamerton_canonical.tensorpack import TensorDType, TensorRecord, encode_tensorpack
from witnesses.pytorch_lifecycle import pytorch_lifecycle_suite
from witnesses.pytorch_lifecycle.pytorch_lifecycle_evidence import _record
from witnesses.pytorch_lifecycle.pytorch_lifecycle_records import StoredArray
from witnesses.pytorch_lifecycle.pytorch_lifecycle_suite_inputs import InputAuthority
from witnesses.pytorch_lifecycle.pytorch_lifecycle_test_support import (
    distinct_case_document,
    h1_manifest_document,
)
from witnesses.pytorch_lifecycle.pytorch_lifecycle_transport import (
    _collection_reference,
    _decode_graph_record,
    _decode_stored_record,
    collected_payload,
    tensor_reference,
    verify_h1_document,
)
from witnesses.pytorch_witnesses.pytorch_suite import load_current_witness_suite

_WORKSPACE = Path(__file__).resolve().parents[3]
_THREE_KIND_OBJECT_COUNT = 41


def test_should_publish_authenticated_cas_evidence_when_shipped_h1_writer_runs(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # Given: the current authenticated witness suite and a fresh CAS output directory.
    suite = load_current_witness_suite(_WORKSPACE)
    cas_dir = tmp_path / "cas"
    # When: the shipped H1 CLI evaluates BF16 case 1a and publishes tensor/authority objects.
    pytorch_lifecycle_suite.run(
        [
            "--workspace-root",
            str(_WORKSPACE),
            "--expected-suite-sha256",
            suite.suite_manifest_sha256,
            "--objects",
            str(cas_dir),
            "--roster-id",
            "1a",
        ]
    )
    raw = capsys.readouterr().out.encode("utf-8")
    # Then: stdout contains no inline hex blobs and every emitted CAS object authenticates cleanly.
    assert b"payload_hex" not in raw
    assert b"retained_input_payload_hex" not in raw
    document = cast(dict[str, Any], decode_canonical_selection_json(raw))
    assert document["evidence_kind"] == "first_independent_declared_stored_graph_lifecycle"
    assert document["case_count"] == "1"
    assert len(document["cases"]) == 1
    assert document["cases"][0]["roster_id"] == "1a"
    checked = ContentAddressedBundle()

    def verify(reference: ContentObjectIdentity) -> bytes:
        payload = collected_payload(cas_dir, reference)
        checked.add_object(payload)
        return payload

    verify_h1_document(document, verify)
    check_bundle(cas_dir, checked.snapshot())
    assert checked.snapshot()


@pytest.mark.parametrize(
    ("role", "payload", "message"),
    [
        (
            "reset_slice_carrier_identity_only",
            b"secret",
            "carrier identity must not retain undisclosed bytes",
        ),
        ("declared_input", b"", "declared input authority lacks retained bytes"),
    ],
    ids=("carrier-with-bytes", "declared-without-bytes"),
)
def test_should_select_authority_retention_by_role_when_h1_writer_encodes_authority(
    role: str, payload: bytes, message: str
) -> None:
    # Given: an InputAuthority whose payload presence contradicts its declared role.
    bundle = ContentAddressedBundle()
    authority = InputAuthority(role=role, path="input.bin", sha256="0" * 64, payload=payload)
    # When: the shipped H1 writer encodes that input authority into CAS.
    # Then: role-versus-payload mismatches fail closed instead of silently picking None.
    with pytest.raises(ValueError, match=message):
        pytorch_lifecycle_suite._authority(bundle, authority)
    assert not bundle.snapshot()


@pytest.mark.parametrize(
    ("fault", "message"),
    [
        ("fields", "stored record fields differ"),
        ("missing-record-identity", "stored record fields differ"),
        ("unauthenticated-dict", "stored record fields differ"),
        ("empty-pack", "must contain exactly one record"),
        ("name", "stored record identity differs"),
        ("dtype", "stored record identity differs"),
        ("shape-type", "stored record identity differs"),
        ("shape-elem", "stored record identity differs"),
        ("shape-mismatch", "stored record identity differs"),
        ("byte-count", "stored record identity differs"),
        ("payload-sha", "stored record identity differs"),
        ("record-identity", "framed record identity differs"),
    ],
    ids=(
        "extra-field",
        "stripped-record-identity",
        "unauthenticated-dict",
        "empty-tensorpack",
        "wrong-name",
        "wrong-dtype",
        "non-list-shape",
        "boolean-shape-element",
        "wrong-shape",
        "wrong-byte-count",
        "wrong-payload-sha",
        "wrong-record-identity",
    ),
)
def test_should_refuse_every_stored_record_mismatch_when_h1_record_is_decoded(
    tmp_path: Path, fault: str, message: str
) -> None:
    # Given: a published CAS-backed H1 stored record with a single planted contract fault.
    staged = ContentAddressedBundle()
    stored = StoredArray("weight", "fp32", (1,), struct.pack("<f", 0.25))
    row = _record(staged, stored)
    if fault == "empty-pack":
        row["tensorpack"] = asdict(staged.add_object(encode_tensorpack(())))
    cas_dir = tmp_path / "cas"
    staged.publish(cas_dir)
    mutations: dict[str, tuple[str, object]] = {
        "fields": ("unexpected", "1"),
        "name": ("name", "other"),
        "dtype": ("dtype", "bf16"),
        "shape-type": ("shape", "1"),
        "shape-elem": ("shape", [True]),
        "shape-mismatch": ("shape", [2]),
        "byte-count": ("byte_count", "8"),
        "payload-sha": ("payload_sha256", "0" * 64),
        "record-identity": ("record_identity", "0" * 64),
    }
    candidate: object = {"bogus": 1} if fault == "unauthenticated-dict" else row
    if fault == "missing-record-identity":
        row.pop("record_identity")
    elif fault in mutations:
        key, value = mutations[fault]
        row[key] = value
    # When: the stored-record decoder authenticates the mutated record against CAS.
    # Then: empty packs, missing record_identity, and every metadata fault fail closed.
    with pytest.raises(ValueError, match=message):
        _decode_stored_record(candidate, lambda ref: collected_payload(cas_dir, ref))


def test_should_refuse_unexpected_record_identity_when_graph_record_is_decoded(
    tmp_path: Path,
) -> None:
    # Given: a published graph tensor record with an unexpected framed record_identity field.
    staged = ContentAddressedBundle()
    tensor = TensorRecord(name="loss", dtype=TensorDType.BF16, shape=(), payload=b"\x80\x3f")
    row = tensor_reference(staged, tensor)
    cas_dir = tmp_path / "cas"
    staged.publish(cas_dir)
    assert _decode_graph_record(row, lambda ref: collected_payload(cas_dir, ref)) == tensor
    row["record_identity"] = "0" * 64
    # When: the graph-record decoder parses a row carrying a stored-record-only field.
    # Then: unexpected fields on graph records fail closed.
    with pytest.raises(ValueError, match="graph record fields differ"):
        _decode_graph_record(row, lambda ref: collected_payload(cas_dir, ref))


@pytest.mark.parametrize(
    ("fault", "message"),
    [
        ("fields", "reference fields differ"),
        ("byte-count", "reference identity differs"),
        ("renamed-path", "reference identity differs"),
        ("non-hex-digest", "lowercase SHA-256"),
    ],
    ids=("extra-field", "zero-byte-count", "renamed-path", "non-hex-digest"),
)
def test_should_refuse_malformed_cas_reference_when_h1_reference_is_parsed(
    fault: str, message: str
) -> None:
    # Given: a valid CAS reference emitted by tensor_reference with one planted fault.
    staged = ContentAddressedBundle()
    record = TensorRecord(name="loss", dtype=TensorDType.BF16, shape=(), payload=b"\x80\x3f")
    ref = cast(dict[str, object], tensor_reference(staged, record)["tensorpack"])
    if fault == "fields":
        ref = {"path": ref["path"]}
    elif fault == "byte-count":
        ref["byte_count"] = 0
    elif fault == "renamed-path":
        ref["path"] = "objects/00/" + "0" * 64
    elif fault == "non-hex-digest":
        ref["sha256"] = "not-hex"
    # When: _collection_reference parses the mutated CAS locator.
    # Then: malformed keys, non-positive lengths, renamed paths, and non-hex digests refuse.
    with pytest.raises(ValueError, match=message):
        _collection_reference(ref)


@pytest.mark.parametrize(
    ("fault", "message"),
    [
        ("manifest-fields", "H1 manifest fields differ"),
        ("cases", "H1 cases differ"),
        ("case-fields", "H1 case fields differ"),
        ("initial-parameters", "H1 initial parameters differ"),
        ("input-authorities", "H1 input authorities differ"),
        ("state-fields", "H1 state fields differ"),
        ("state-records", "H1 state records differ"),
        ("state-moments", "H1 state moments differ"),
        ("graph-fields", "H1 graph fields differ"),
        ("graph-forward", "H1 graph forward records differ"),
        ("graph-backward", "H1 graph backward records differ"),
        ("steps", "H1 steps differ"),
        ("step-fields", "H1 step fields differ"),
        ("step-forward", "H1 step forward records differ"),
        ("step-backward", "H1 step backward records differ"),
        ("reset-fields", "H1 reset fields differ"),
        ("reset-slices", "H1 reset slices differ"),
        ("reset-slice-fields", "H1 reset slice fields differ"),
        ("reset-slice-records", "H1 reset slice records differ"),
    ],
    ids=(
        "manifest-fields",
        "non-list-cases",
        "case-fields",
        "non-list-initial-parameters",
        "non-list-input-authorities",
        "state-fields",
        "non-list-state-records",
        "non-list-state-moments",
        "graph-fields",
        "non-list-graph-forward",
        "non-list-graph-backward",
        "non-list-steps",
        "step-fields",
        "non-list-step-forward",
        "non-list-step-backward",
        "reset-fields",
        "non-list-reset-slices",
        "reset-slice-fields",
        "non-list-reset-slice-records",
    ),
)
def test_should_refuse_every_schema_fault_when_h1_document_walker_runs(
    tmp_path: Path, fault: str, message: str
) -> None:
    # Given: a real-contract two-case H1 manifest with distinct CAS objects and one planted fault.
    staged = ContentAddressedBundle()
    graph_case = distinct_case_document(staged, "1a", 1, case_kind="graph_only")
    train_case = distinct_case_document(staged, "2b", 40, case_kind="four_apply")
    cas_dir = tmp_path / "cas"
    staged.publish(cas_dir)
    document = h1_manifest_document([graph_case, train_case])
    state = cast(dict[str, Any], train_case["initial_state"])
    graph = cast(dict[str, Any], graph_case["graph_only"])
    step = cast(list[dict[str, Any]], train_case["steps"])[0]
    reset = cast(dict[str, Any], train_case["reset"])
    reset_slice = cast(list[dict[str, Any]], reset["slices"])[0]
    updates: dict[str, tuple[dict[str, Any], str, object]] = {
        "manifest-fields": (document, "unexpected", "1"),
        "cases": (document, "cases", "bad"),
        "case-fields": (graph_case, "unexpected", "1"),
        "initial-parameters": (graph_case, "initial_parameters", "bad"),
        "input-authorities": (graph_case, "input_authorities", "bad"),
        "state-fields": (state, "unexpected", "1"),
        "state-records": (state, "records", "bad"),
        "state-moments": (state, "decoded_logical_moments", "bad"),
        "graph-fields": (graph, "unexpected", "1"),
        "graph-forward": (graph, "forward", "bad"),
        "graph-backward": (graph, "backward", "bad"),
        "steps": (train_case, "steps", "bad"),
        "step-fields": (step, "unexpected", "1"),
        "step-forward": (step, "forward", "bad"),
        "step-backward": (step, "backward", "bad"),
        "reset-fields": (reset, "unexpected", "1"),
        "reset-slices": (reset, "slices", "bad"),
        "reset-slice-fields": (reset_slice, "unexpected", "1"),
        "reset-slice-records": (reset_slice, "records", "bad"),
    }
    target, key, value = updates[fault]
    target[key] = value
    # When: verify_h1_document walks the mutated H1 manifest against published CAS objects.
    # Then: every closed-schema field and list check fails with its specific walker refusal.
    with pytest.raises(ValueError, match=message):
        verify_h1_document(document, lambda ref: collected_payload(cas_dir, ref))


@pytest.mark.parametrize(
    ("fault", "message"),
    [
        ("exact", None),
        ("non-list-phases", "H1 declared phases differ"),
        ("empty-phases", "H1 declared phases differ"),
        ("non-string-phase", "H1 declared phases differ"),
        ("graph-only-two-phases", "graph-only case shape differs"),
        ("graph-only-with-init-state", "graph-only case shape differs"),
        ("graph-only-with-steps", "graph-only case shape differs"),
        ("graph-only-with-reset", "graph-only case shape differs"),
        ("training-missing-init-state", "training case lacks initial state"),
        ("training-empty-steps", "training case step count differs"),
        ("training-step-count-mismatch", "training case step count differs"),
        ("training-two-phases", "training case step count differs"),
        ("four-apply-missing-reset", "reset presence differs from declared phases"),
        ("single-apply-unexpected-reset", "reset presence differs from declared phases"),
        ("graph-state-count-mismatch", "graph state count differs"),
    ],
    ids=(
        "exact-all-three-kinds",
        "non-list-phases",
        "empty-phases",
        "non-string-phase",
        "graph-only-two-phases",
        "graph-only-with-init-state",
        "graph-only-with-steps",
        "graph-only-with-reset",
        "training-missing-init-state",
        "training-empty-steps",
        "training-step-count-mismatch",
        "training-two-phases",
        "four-apply-missing-reset",
        "single-apply-unexpected-reset",
        "graph-state-count-mismatch",
    ),
)
def test_should_enforce_phase_step_and_reset_counts_when_h1_document_is_verified(
    tmp_path: Path, fault: str, message: str | None
) -> None:
    # Given: a complete manifest covering graph-only, single-apply, and four-apply cases.
    staged = ContentAddressedBundle()
    graph_case = distinct_case_document(staged, "1a", 1, case_kind="graph_only")
    single_case = distinct_case_document(staged, "1-adv", 15, case_kind="single_apply")
    four_case = distinct_case_document(staged, "2b", 40, case_kind="four_apply")
    cas_dir = tmp_path / "cas"
    staged.publish(cas_dir)
    document = h1_manifest_document([graph_case, single_case, four_case])
    two_steps = cast(list[object], four_case["steps"])[:2]
    mutations: dict[str, tuple[tuple[dict[str, Any], str, object], ...]] = {
        "non-list-phases": ((graph_case, "declared_phase_ids", "phase01"),),
        "empty-phases": ((graph_case, "declared_phase_ids", []),),
        "non-string-phase": ((graph_case, "declared_phase_ids", [1]),),
        "graph-only-two-phases": ((graph_case, "declared_phase_ids", ["phase01", "phase02"]),),
        "graph-only-with-init-state": (
            (graph_case, "initial_state", single_case["initial_state"]),
        ),
        "graph-only-with-steps": ((graph_case, "steps", single_case["steps"]),),
        "graph-only-with-reset": ((graph_case, "reset", four_case["reset"]),),
        "training-missing-init-state": ((single_case, "initial_state", None),),
        "training-empty-steps": ((single_case, "steps", []),),
        "training-step-count-mismatch": ((four_case, "steps", two_steps),),
        "training-two-phases": (
            (four_case, "declared_phase_ids", ["apply01", "apply02"]),
            (four_case, "steps", two_steps),
        ),
        "four-apply-missing-reset": ((four_case, "reset", None),),
        "single-apply-unexpected-reset": ((single_case, "reset", four_case["reset"]),),
        "graph-state-count-mismatch": ((document, "graph_state_count", "99"),),
    }
    for target, key, value in mutations.get(fault, ()):
        target[key] = value
    # When: verify_h1_document validates phase, step, initial_state, reset, and count invariants.
    # Then: all three valid case kinds pass and every omitted or conflicting lifecycle fails closed.
    if message is None:
        checked = ContentAddressedBundle()

        def read_and_stage(ref: ContentObjectIdentity) -> bytes:
            payload = collected_payload(cas_dir, ref)
            checked.add_object(payload)
            return payload

        verify_h1_document(document, read_and_stage)
        check_bundle(cas_dir, checked.snapshot())
        assert len(checked.snapshot()) == len(staged.snapshot()) == _THREE_KIND_OBJECT_COUNT
        return
    with pytest.raises(ValueError, match=message):
        verify_h1_document(document, lambda ref: collected_payload(cas_dir, ref))
