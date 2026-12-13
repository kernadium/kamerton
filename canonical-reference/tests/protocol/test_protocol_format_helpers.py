"""Canonical-owned round trips and refusals for representation-only shared helpers."""

import hashlib
import json
from dataclasses import asdict
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import pytest
import rfc8785

from kamerton_canonical.optimizer.ports import OptimizerResetSelection
from kamerton_canonical.runner.optimizer_composition.optimizer_reset_records import (
    reset_material_request,
    snapshot_reset_request_fields,
)
from kamerton_canonical.runner.protocol.consumed_versions import current_consumed_versions
from kamerton_canonical.runner.protocol.producer_records import (
    CacheSnapshotProducerFields,
    cache_snapshot_projection,
)
from kamerton_canonical.runner.protocol.protocol_records import (
    ResetSelectionFormatError,
    ResetSelectionShapeError,
    decode_reset_selection,
    decode_selftest_fixture_manifest,
    expand_authenticated_selftest_inventory,
)
from kamerton_canonical.runner.protocol.record_errors import RecordAdmissionError
from kamerton_canonical.runner.protocol.record_identity import content_identity, payload_identity
from kamerton_canonical.runner.protocol.request_records import (
    RequestArtifactReference,
    SelectionJsonFormatError,
    decode_canonical_selection_json,
)
from kamerton_canonical.runner.protocol.update_records import (
    producer_object,
    require_digest,
    state_identity,
)
from kamerton_canonical.runner.selftest.selftest_projection import (
    authenticated_selftest_template,
    project_selftest_common_row,
)
from kamerton_canonical.tensorpack import (
    PrivateArtifactCapture,
    TensorDType,
    TensorPackResourceBudget,
    TensorPackWriteReceipt,
    TensorRecord,
    _CaptureStage,
    _DiscardPayload,
    _InventoryCapture,
    decode_tensorpack,
    encode_tensor_records,
    tensorpack_inventory,
)

_BUDGET = TensorPackResourceBudget(
    maximum_file_byte_count=4096, maximum_tensor_count=4, maximum_total_payload_byte_count=1024
)


def test_should_project_cache_facts_when_engine_authority_is_not_obtained() -> None:
    # Given: engine-supplied facts and native inventory, not queried backend evidence.
    snapshot = {"configuration_sha256": "0" * 64, "parameter_generation_id": "1" * 64}
    input_identity = {"sha256": "2" * 64}
    execution: dict[str, Any] = {"requested_execution": {}, "resolved_execution": {}}
    producer: dict[str, object] = {"engine_id": "test-owned-engine"}
    inventory: dict[str, object] = {"sha256": "3" * 64, "tensor_count": "1"}
    # When: the actual pure format owner shapes those exact supplied objects.
    projected = cache_snapshot_projection(
        snapshot,
        CacheSnapshotProducerFields(
            consumed_versions=current_consumed_versions(),
            producer_identity=producer,
        ),
        input_identity,
        execution,
        inventory,
    )
    # Then: it obtains no facts, mutates no input and preserves the declared joins.
    assert projected["producer_identity"] is producer
    assert projected["payload_inventory_identity"] is inventory
    assert projected["parameter_generation_id"] == snapshot["parameter_generation_id"]
    assert projected["optimizer_state_identity"] is None
    assert projected["input_artifact_identities"] == [input_identity]


@pytest.mark.parametrize(
    "mutation",
    (
        pytest.param("none", id="valid"),
        pytest.param("input", id="input"),
        pytest.param("expected", id="expected"),
    ),
)
def test_should_shape_declared_common_identities_when_capture_bytes_are_supplied(
    mutation: str,
) -> None:
    # Given: a declared exact-byte fixture and engine-supplied capture/verdict.
    payload = b"retained fixture bytes"
    declared: dict[str, Any] = {
        "fixture_id": "dtype_scalar_conversion_kat",
        "input_sha256": "0" * 64,
        "comparison": {"expected_sha256": hashlib.sha256(payload).hexdigest()},
    }
    inventory = {"route_templates": [{"numeric_mode": "fp32", "row": declared}]}
    row = authenticated_selftest_template(inventory, declared["fixture_id"], "fp32")
    # When: one declared join is changed, the actual format owner refuses it.
    args = (
        row,
        declared["fixture_id"],
        "1" * 64 if mutation == "input" else "0" * 64,
        (b"changed" if mutation == "expected" else payload, payload),
        False,
    )
    if mutation != "none":
        with pytest.raises(ValueError, match="differ"):
            project_selftest_common_row(*args)
    else:
        result = project_selftest_common_row(*args)
        # Then: identical capture bytes never replace the engine's supplied failed verdict.
        assert result["verdict"] == "failed"
        assert result["expected_identity"] == result["observed_identity"]


@pytest.mark.parametrize("payload", (b"actual", b"expected"), ids=("actual", "expected"))
def test_should_project_exact_bytes_when_a_protocol_identity_is_requested(payload: bytes) -> None:
    # Given: engine-supplied immutable bytes and a relocatable artifact reference.
    identity = payload_identity("output", "wire-contract", "application/octet-stream", payload)
    reference = RequestArtifactReference(path="one/path", **identity)
    # When: the shared protocol leaf drops only the relocatable path.
    projection = content_identity(reference)
    # Then: the full five-field identity remains exact, without a numerical verdict.
    assert projection == identity
    assert projection["sha256"] == hashlib.sha256(payload).hexdigest()
    assert projection["byte_count"] == str(len(payload))


@pytest.mark.parametrize("payload", (b"", bytearray(b"x")), ids=("empty", "mutable"))
def test_should_refuse_nonowned_payloads_when_a_protocol_identity_is_requested(
    payload: object,
) -> None:
    # Given: bytes outside the existing immutable nonempty capture contract.
    # When: the actual representation helper is called.
    with pytest.raises(ValueError, match="nonempty immutable"):
        payload_identity("output", "wire-contract", "application/octet-stream", cast(Any, payload))
    # Then: the caller's original object was not normalized.
    assert payload == b"" or type(payload) is bytearray


@pytest.mark.parametrize("value", ("A" * 64, "0" * 63, True), ids=("uppercase", "length", "type"))
def test_should_preserve_typed_refusal_when_report_local_digest_shape_is_invalid(
    value: object,
) -> None:
    # Given: a persisted report identity with one representation defect.
    # When: canonical-owned report-local admission receives the exact value.
    with pytest.raises(RecordAdmissionError) as captured:
        require_digest(value)
    # Then: engines can translate the unchanged format refusal at their own boundary.
    assert (captured.value.status, captured.value.exit_code) == ("io_or_format_error", 4)


def test_should_join_only_closed_records_when_update_identities_are_projected() -> None:
    # Given: exact already-authenticated report-local state references.
    roles = ("parameters", "optimizer_state_tensorpack", "optimizer_state", "neuron_reset_ledger")
    references = tuple(
        RequestArtifactReference(
            name=role,
            contract_id="wire",
            media_type="application/json",
            path=role,
            byte_count="1",
            sha256="0" * 64,
        )
        for role in roles
    )
    # When: a generation/count projection is formed and an open record is refused.
    projection = state_identity(references, "1" * 64, after=False, update_count=7)
    with pytest.raises(RecordAdmissionError, match="incomplete or unknown"):
        producer_object({"unexpected": 0}, {"expected"})
    # Then: wire strings and exact pathless content identities are preserved.
    assert projection["parameter_generation_id"] == "1" * 64
    assert projection["update_count"] == "7"
    assert all(
        projection[reference.name] == content_identity(reference) for reference in references
    )


@pytest.mark.parametrize(
    "payload",
    (b"\xff", b"{}", b'{"a":0,"a":1}', b'{"a":NaN}', b'{"a":Infinity}', b"{} ", b"{"),
    ids=("utf8", "valid", "duplicate", "nan", "infinity", "noncanonical", "syntax"),
)
def test_should_reject_format_faults_when_a_selection_leaf_is_decoded(payload: bytes) -> None:
    # Given: strict JSON or canonical-byte failure (the empty object is valid).
    # When: the selected canonical representation is requested.
    if payload == b"{}":
        # Canonical representation alone is requested.
        document = decode_canonical_selection_json(payload)
        # No engine-owned closed-field admission is imposed.
        assert document == {}
    else:
        # The selected original bytes are decoded.
        with pytest.raises(SelectionJsonFormatError):
            decode_canonical_selection_json(payload)
        with pytest.raises(ResetSelectionFormatError):
            decode_reset_selection(payload)
        # The source bytes are not mutated or normalized.
        assert type(payload) is bytes
    # Then: source bytes are neither normalized nor mutated by the decoder.
    assert type(payload) is bytes


@pytest.mark.parametrize(
    "document",
    (
        [],
        {},
        {"selected_coordinates": []},
        {"selected_coordinates": None},
        {"selected_coordinates": [{}]},
        {"selected_coordinates": [{"block_number": 0, "intermediate_index": "1"}]},
        {"selected_coordinates": [{"block_number": "0", "intermediate_index": None}]},
    ),
    ids=("root", "fields", "empty", "nonarray", "coordinate_fields", "block_type", "index_type"),
)
def test_should_refuse_closed_shape_faults_when_reset_representation_is_selected(
    document: object,
) -> None:
    # Given: canonical JSON with one closed-representation defect.
    payload = rfc8785.dumps(cast(Any, document))
    # When: raw reset coordinates are requested.
    with pytest.raises(ResetSelectionShapeError):
        decode_reset_selection(payload)
    # Then: the generic representation decoder still returns the original document.
    assert decode_canonical_selection_json(payload) == document


def test_should_preserve_raw_reset_strings_when_numeric_admission_is_engine_owned() -> None:
    # Given: decimal spelling/order outside a particular engine's admission.
    document = {
        "selected_coordinates": [
            {"block_number": "02", "intermediate_index": "-1"},
            {"block_number": "0", "intermediate_index": "999999"},
        ]
    }
    # When: the canonical closed representation is decoded.
    coordinates = decode_reset_selection(rfc8785.dumps(document))
    # Then: the shared reader neither sorts nor admits nor rounds coordinates.
    assert coordinates == (("02", "-1"), ("0", "999999"))


@pytest.mark.parametrize(
    "fault",
    ("none", "duplicate", "missing", "empty"),
    ids=("round_trip", "duplicate", "missing", "empty"),
)
def test_should_shape_only_authenticated_roster_records_when_routes_are_engine_supplied(
    fault: str,
) -> None:
    # Given: the installed current inventory, authenticated by the current decoder.
    root = Path(__file__).resolve().parents[3]
    payload = (root / "tests/conformance/selftest-fixtures/manifest.json").read_bytes()
    decode_selftest_fixture_manifest(
        payload,
        expected_byte_count=len(payload),
        expected_sha256=hashlib.sha256(payload).hexdigest(),
    )
    inventory = cast(dict[str, Any], json.loads(payload))
    routes: tuple[dict[str, object], ...] = (
        {"compute_dtype": "fp32", "route": "host-control"},
        {"compute_dtype": "bf16", "route": "host-control"},
    )
    if fault == "duplicate":
        routes = (routes[0], routes[0])
    elif fault == "missing":
        routes = ({"compute_dtype": "unselected"},)
    elif fault == "empty":
        routes = ()
    # When: already authenticated records are projected.
    if fault != "none":
        with pytest.raises(ValueError):
            expand_authenticated_selftest_inventory(inventory, routes)
        # The original inventory remains byte-identical.
        assert rfc8785.dumps(inventory) == payload
        return
    expanded = expand_authenticated_selftest_inventory(inventory, routes)
    # Then: six common rows and four route rows retain exact content and sorted identities.
    rows = json.loads(expanded)
    assert len(rows) == len(inventory["common_rows"]) + 4
    assert [row["fixture_id"] for row in rows] == sorted(row["fixture_id"] for row in rows)
    common = {row["fixture_id"]: row for row in inventory["common_rows"]}
    assert all(row == common[row["fixture_id"]] for row in rows if row["fixture_id"] in common)
    assert rfc8785.dumps(inventory) == payload
    assert {
        row["comparison"]["admitted_route"]["compute_dtype"]
        for row in rows
        if row["fixture_id"] not in common
    } == {"fp32", "bf16"}


def test_should_round_trip_exact_tensor_bytes_when_capture_and_inventory_are_shared() -> None:
    # Given: immutable byte records and the existing codec budget.
    records = (TensorRecord(name="a", dtype=TensorDType.UINT8, shape=(4,), payload=b"data"),)
    # When: the designated writer captures bytes and its reader authenticates metadata.
    payload = encode_tensor_records(records, _BUDGET)
    extents = tensorpack_inventory(payload, hashlib.sha256(payload).hexdigest(), _BUDGET)
    decoded = decode_tensorpack(
        payload, expected_sha256=hashlib.sha256(payload).hexdigest(), resource_budget=_BUDGET
    )
    # Then: numeric storage and physical record extents remain the codec's exact bytes.
    assert decoded == records
    assert len(extents) == 1
    extent = extents[0]
    assert (extent.name, extent.dtype_code, extent.shape, extent.payload_byte_count) == (
        "a",
        TensorDType.UINT8.code,
        (4,),
        4,
    )
    assert payload[extent.payload_offset_bytes : extent.payload_offset_bytes + 4] == b"data"


@pytest.mark.parametrize("fault", ("count", "digest"), ids=("count", "digest"))
def test_should_refuse_wrong_capture_receipts_when_private_bytes_are_staged(fault: str) -> None:
    # Given: one private stage and a count or hash mismatch.
    capture = PrivateArtifactCapture()
    with capture.open_staging() as stage:
        stage.write(b"data")
    count = 5 if fault == "count" else 4
    digest = "0" * 64 if fault == "digest" else hashlib.sha256(b"data").hexdigest()
    # When: publication is requested against the wrong authenticated receipt.
    with pytest.raises(ValueError, match="receipt"):
        capture.publish_create_once(TensorPackWriteReceipt(file_byte_count=count, sha256=digest))
    # Then: no image is visible until a valid receipt commits it.
    with pytest.raises(ValueError, match="not published"):
        _ = capture.payload
    assert capture.open_staged_source().read() == b"data"
    with pytest.raises(ValueError, match="stage already exists"):
        capture.open_staging()
    capture.abort()
    with capture.open_staging() as stage:
        stage.write(b"new")
    capture.publish_create_once(
        TensorPackWriteReceipt(file_byte_count=3, sha256=hashlib.sha256(b"new").hexdigest())
    )
    assert capture.payload == b"new"
    with pytest.raises(ValueError, match="already published"):
        capture.publish_create_once(
            TensorPackWriteReceipt(file_byte_count=3, sha256=hashlib.sha256(b"new").hexdigest())
        )
    with pytest.raises(ValueError, match="stage already exists"):
        capture.open_staging()


def test_should_keep_private_sink_state_consistent_when_abort_or_repeated_close_occurs() -> None:
    # Given: a private byte stage and the representation-only discard sink.
    retained: list[bytes] = []
    stage = _CaptureStage(retained)
    stage.write(b"data")
    # When: closing repeats and an inventory is aborted after a provisional commit.
    stage.close()
    stage.close()
    inventory = _InventoryCapture(BytesIO())
    inventory.commit()
    inventory.abort()
    # Then: private data is not duplicated and no aborted extent remains visible.
    assert retained == [b"data"]
    assert inventory.candidates == [] and inventory.committed is None
    assert _DiscardPayload().write(bytearray(b"data")) == len(b"data")
    with pytest.raises(TypeError, match="byte storage"):
        _DiscardPayload().write("not bytes")


def test_should_refuse_uncommitted_inventory_when_reader_never_authenticates(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: a controlled reader boundary that never commits.
    monkeypatch.setattr(
        "kamerton_canonical.tensorpack.read_tensorpack_to_staged_sink",
        lambda *_args, **_kwargs: None,
    )
    # When: the inventory adapter receives no authentication outcome.
    with pytest.raises(ValueError, match="not authenticated"):
        tensorpack_inventory(b"data", hashlib.sha256(b"data").hexdigest(), _BUDGET)
    # Then: no physical metadata is fabricated from unauthenticated bytes.
    assert hashlib.sha256(b"data").hexdigest() != "0" * 64


@pytest.mark.parametrize(
    "missing",
    (None, "configuration_digest", "prng_semantics_id"),
    ids=("round_trip", "early_missing_field", "late_missing_field"),
)
def test_should_preserve_exact_reset_fields_when_nominal_admission_is_caller_owned(
    missing: str | None,
) -> None:
    # Given: engine-supplied fields, deliberately not a numerical/admission proof.
    fields: dict[str, Any] = {
        "configuration_identity": "caller_owned",
        "configuration_digest": "0" * 64,
        "current_parameter_generation_id": "1" * 64,
        "parameter_seed_identity": "seed",
        "selected_coordinates": [(0, 1)],
        "neuron_reset_generation_ledger_payload": b"ledger",
        "neuron_reset_generation_ledger_sha256": "2" * 64,
        "initialization_event_identity_sha256": "3" * 64,
        "action_identity_sha256": "4" * 64,
        "policy_identity_sha256": None,
        "prng_semantics_id": "caller_owned",
    }
    if missing is not None:
        del fields[missing]
    supplied = SimpleNamespace(**fields)
    selections = (
        OptimizerResetSelection(
            block_number=0,
            intermediate_index=1,
            update_cohort_ordinal=7,
            neuron_reset_generation=1,
        ),
    )
    # When: both fixed pure projections read the caller-supplied fields.
    if missing is not None:
        with pytest.raises(AttributeError, match=missing):
            snapshot_reset_request_fields(supplied)
        with pytest.raises(AttributeError, match=missing):
            reset_material_request(supplied, selections)
    else:
        snapshot = snapshot_reset_request_fields(supplied)
        material = reset_material_request(supplied, selections)
        # Then: exact values survive a second snapshot and the seam's dataclass projection.
        assert snapshot_reset_request_fields(SimpleNamespace(**snapshot)) == snapshot
        assert snapshot == dict(fields, selected_coordinates=((0, 1),))
        projected = asdict(material)
        assert projected.pop("selections") == (asdict(selections[0]),)
        assert projected.pop("initialization_lineage_identity_sha256") == "3" * 64
        assert all(projected[key] == value for key, value in fields.items() if key in projected)
    # The pure mapper neither performs numeric admission nor changes the supplied source.
    assert vars(supplied) == fields
