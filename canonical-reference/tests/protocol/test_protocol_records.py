"""Known answers and strict admission for the request-local freeze-selection leaf."""

import hashlib
from dataclasses import replace

import pytest
import rfc8785

from kamerton_canonical.configuration import ModelConfiguration
from kamerton_canonical.errors import CanonicalReferenceError
from kamerton_canonical.optimizer.cohorts import FreezeSelection
from kamerton_canonical.optimizer.ports import OptimizerError
from kamerton_canonical.runner.protocol import producer_records, update_records
from kamerton_canonical.runner.protocol.protocol_records import (
    decode_freeze_selection_json,
    encode_freeze_selection_json,
    freeze_selection_from_json,
    freeze_selection_to_json,
    protocol_json_value,
)
from kamerton_canonical.runner.protocol.record_errors import RecordAdmissionError
from kamerton_canonical.runner.protocol.report_records import (
    ProtocolJsonArray,
    ReportSerializationError,
)
from kamerton_canonical.runner.protocol.request_records import RequestArtifactReference
from tests.protocol.protocol_request_support import (
    UPDATE_TRANSITION_CASES,
    _assert_wire_refusal,
    _cache_report_document,
    _mutate_wire,
    _producer_reference,
    _update_report_document,
)


@pytest.mark.parametrize("mutation", ("depth", "cycle"), ids=("excessive-depth", "container-cycle"))
def test_should_refuse_invalid_frozen_graph_when_public_json_projection_runs(mutation: str) -> None:
    # Given: a frozen graph that exceeds the existing 64-container bound or contains a cycle
    value = ProtocolJsonArray(())
    if mutation == "depth":
        for _ordinal in range(64):
            value = ProtocolJsonArray((value,))
    else:
        object.__setattr__(value, "values", (value,))
    # When: the public value-only API projects the malformed graph
    # Then: callers cannot bypass the existing recursion and cycle checks
    with pytest.raises(ReportSerializationError, match=r"nesting|cycle"):
        protocol_json_value(value)


def _graph() -> ModelConfiguration:
    return ModelConfiguration(
        input_width=2,
        model_width=2,
        intermediate_width=528,
        block_count=1,
        output_width=2,
        rms_epsilon=1.0e-6,
        output_bias=True,
    )


def _decode_with_current_identity(payload: bytes) -> FreezeSelection:
    return decode_freeze_selection_json(
        _graph(),
        payload,
        expected_byte_count=len(payload),
        expected_sha256=hashlib.sha256(payload).hexdigest(),
    )


def _assert_strict_decode_refuses(payload: bytes) -> None:
    with pytest.raises(CanonicalReferenceError):
        _decode_with_current_identity(payload)


@pytest.mark.parametrize(
    "payload,error_type,message",
    (
        (b"[]", OptimizerError, "freeze_selection must be a JSON object"),
        (b"{}", OptimizerError, "freeze_selection fields are incomplete or unknown"),
        (b'{"unknown":[]}', OptimizerError, "freeze_selection fields are incomplete or unknown"),
        (
            b'{"frozen_cohort_ordinals":null}',
            OptimizerError,
            "frozen_cohort_ordinals must be a JSON string array",
        ),
        (
            b'{"frozen_cohort_ordinals":[0]}',
            OptimizerError,
            "frozen_cohort_ordinals must be a JSON string array",
        ),
        (
            b'{"frozen_cohort_ordinals":[],"frozen_cohort_ordinals":[]}',
            OptimizerError,
            "duplicate JSON field: frozen_cohort_ordinals",
        ),
        (b"{", CanonicalReferenceError, "freeze selection payload must be valid JSON"),
        (b"\xff", CanonicalReferenceError, "freeze selection JSON must be strict UTF-8"),
        (
            b'{"frozen_cohort_ordinals":[]} ',
            CanonicalReferenceError,
            "freeze selection bytes must be canonical RFC 8785 JSON",
        ),
    ),
    ids=(
        "root",
        "missing",
        "unknown",
        "nonarray",
        "nonstring",
        "duplicate",
        "json",
        "utf8",
        "canonical",
    ),
)
def test_should_classify_selection_structure_separately_when_authenticated_bytes_are_decoded(
    payload: bytes, error_type: type[CanonicalReferenceError], message: str
) -> None:
    # Given: an independently authenticated selection with one field or byte-format defect.
    # When: the shared codec reaches the defect's owned typed boundary.
    with pytest.raises(error_type) as caught:
        _decode_with_current_identity(payload)
    # Then: the exact class, not only a common base, preserves protocol failure classification.
    assert type(caught.value) is error_type
    assert str(caught.value) == message


@pytest.mark.parametrize(
    ("ordinal_texts", "expected_payload", "expected_byte_count", "expected_sha256"),
    (
        pytest.param(
            (),
            b'{"frozen_cohort_ordinals":[]}',
            29,
            "20b3b05018a860506e098cee417272070852b966e86becb82757ccdb535e2968",
            id="all-active",
        ),
        pytest.param(
            ("531",),
            b'{"frozen_cohort_ordinals":["531"]}',
            34,
            "79a8d161308b66c2bac717e2700c435b46f7145ca8ac42271747782bc75e72de",
            id="scenario-freeze",
        ),
        pytest.param(
            ("2", "10"),
            b'{"frozen_cohort_ordinals":["2","10"]}',
            37,
            "30003719102418ad0195a19188003f96533b034922c28df9fb587632c6d4c8df",
            id="numeric-order",
        ),
    ),
)
def test_should_match_freeze_leaf_known_answers_when_typed_mappings_roundtrip(
    ordinal_texts: tuple[str, ...],
    expected_payload: bytes,
    expected_byte_count: int,
    expected_sha256: str,
) -> None:
    # Given: an independently fixed selection object and leaf wire identity
    graph = _graph()
    selection = FreezeSelection(update_cohort_ordinals=ordinal_texts)
    expected_document: dict[str, object] = {"frozen_cohort_ordinals": list(ordinal_texts)}

    # When: both typed mappings and the authenticated byte codec roundtrip it
    document = freeze_selection_to_json(graph, selection)
    encoded = encode_freeze_selection_json(graph, selection)
    decoded_document = freeze_selection_from_json(graph, expected_document)
    decoded_payload = decode_freeze_selection_json(
        graph,
        expected_payload,
        expected_byte_count=expected_byte_count,
        expected_sha256=expected_sha256,
    )

    # Then: exact RFC 8785 bytes, external identity, and numeric order agree
    assert document == expected_document
    assert encoded == expected_payload
    assert len(encoded) == expected_byte_count
    assert hashlib.sha256(encoded).hexdigest() == expected_sha256
    assert decoded_document == selection
    assert decoded_payload == selection


@pytest.mark.parametrize(
    "payload",
    (
        pytest.param(b"null", id="null-root"),
        pytest.param(b"[]", id="array-root"),
        pytest.param(b"{}", id="field-omission"),
        pytest.param(b'{"unknown":0}', id="unknown-field"),
        pytest.param(b'{"update_cohort_ordinals":[]}', id="unknown-update-cohort-ordinals-key"),
        pytest.param(
            b'{"update_cohort_mask":[]}',
            id="partial-mask-alias",
        ),
        pytest.param(
            b'{"frozen_cohort_ordinals":null}',
            id="non-array",
        ),
        pytest.param(
            b'{"frozen_cohort_ordinals":[1]}',
            id="non-string-element",
        ),
        pytest.param(
            b'{"frozen_cohort_ordinals":["01"]}',
            id="noncanonical-decimal",
        ),
        pytest.param(
            b'{"frozen_cohort_ordinals":["10","2"]}',
            id="lexical-not-numeric-order",
        ),
    ),
)
def test_should_refuse_open_defaulted_or_invalid_objects_when_freeze_bytes_are_decoded(
    payload: bytes,
) -> None:
    # Given: authenticated canonical JSON that is not the exact closed selection object

    # When: the strict decoder admits its typed fields
    # Then: omission, aliases, wrong types, and invalid ordinals refuse without normalization
    with pytest.raises(CanonicalReferenceError):
        _decode_with_current_identity(payload)


def test_should_refuse_invalid_selection_when_writer_normalization_is_attempted() -> None:
    # Given: a typed selection uses lexical rather than required numeric order
    selection = FreezeSelection(update_cohort_ordinals=("10", "2"))

    # When: it reaches the typed writer mapping
    # Then: the writer refuses rather than sorting or deduplicating it
    with pytest.raises(CanonicalReferenceError, match="numerically sorted"):
        freeze_selection_to_json(_graph(), selection)


@pytest.mark.parametrize(
    "payload",
    (
        pytest.param(
            b'{"frozen_cohort_ordinals":[],"frozen_cohort_ordinals":[]}',
            id="duplicate-key",
        ),
        pytest.param(
            b'{"frozen_cohort_ordinals":[NaN]}',
            id="nonfinite-number",
        ),
        pytest.param(
            b'\xef\xbb\xbf{"frozen_cohort_ordinals":[]}',
            id="utf8-bom",
        ),
        pytest.param(b"\xff", id="invalid-utf8"),
        pytest.param(
            b'{"frozen_cohort_ordinals":[]}\n',
            id="noncanonical-newline",
        ),
    ),
)
def test_should_refuse_noncanonical_or_non_strict_json_when_bytes_are_authenticated(
    payload: bytes,
) -> None:
    # Given: bytes have a matching identity but violate one strict JSON admission rule

    # When: the decoder parses and canonicalizes the authenticated payload
    # Then: duplicate keys, nonfinite values, encoding defects, and extra bytes all refuse
    _assert_strict_decode_refuses(payload)


def test_should_authenticate_byte_count_and_digest_when_parsing_has_not_started() -> None:
    # Given: bytes are not JSON and their declared external identity is wrong
    payload = b"\xff"

    # When: byte count or digest authentication fails before UTF-8 and JSON parsing
    # Then: the identity failure is reported first in each case
    with pytest.raises(CanonicalReferenceError, match="byte count mismatch"):
        decode_freeze_selection_json(
            _graph(),
            payload,
            expected_byte_count=2,
            expected_sha256=hashlib.sha256(payload).hexdigest(),
        )
    with pytest.raises(CanonicalReferenceError, match="SHA-256 mismatch"):
        decode_freeze_selection_json(
            _graph(),
            payload,
            expected_byte_count=1,
            expected_sha256="0" * 64,
        )


def test_should_refuse_nonlowercase_external_digest_when_identity_is_validated() -> None:
    # Given: canonical bytes are paired with an uppercase expected SHA-256
    payload = b'{"frozen_cohort_ordinals":[]}'

    # When: the reader validates the external identity representation
    # Then: it refuses before parsing instead of case-folding the digest
    with pytest.raises(CanonicalReferenceError, match="lowercase SHA-256"):
        decode_freeze_selection_json(
            _graph(),
            payload,
            expected_byte_count=29,
            expected_sha256=hashlib.sha256(payload).hexdigest().upper(),
        )


class WhenFreezeSelectionJsonProcessingFails:
    @pytest.mark.parametrize(
        "mutation",
        (
            pytest.param("canonicalization", id="canonicalization"),
            pytest.param("syntax", id="json-syntax"),
        ),
    )
    def should_refuse_without_admitting_a_selection(
        self, mutation: str, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Given: a failing canonicalizer or authenticated invalid JSON syntax
        # When: the selected codec path processes the value
        # Then: it refuses without returning a typed selection
        with pytest.raises(CanonicalReferenceError):
            if mutation == "canonicalization":

                def fail_canonicalization(_document: object) -> bytes:
                    raise rfc8785.CanonicalizationError("injected")

                monkeypatch.setattr(rfc8785, "dumps", fail_canonicalization)
                encode_freeze_selection_json(_graph(), FreezeSelection(update_cohort_ordinals=()))
            else:
                payload = b"{"
                decode_freeze_selection_json(
                    _graph(),
                    payload,
                    expected_byte_count=len(payload),
                    expected_sha256=hashlib.sha256(payload).hexdigest(),
                )


class WhenWireTransitionsMustJoinTheirActualContents:
    @pytest.mark.parametrize(
        "path,value,code,message",
        UPDATE_TRANSITION_CASES,
        ids=(
            "selftest",
            "source-digest",
            "missing-update",
            "count-jump",
            "generation-stall",
            "before-content",
            "empty-train",
            "loss-rounding",
            "loss-overflow",
            "loss-nonfinite",
            "ordinal-gap",
            "step-source",
            "step-stall",
            "final-generation",
        ),
    )
    def should_refuse_rehashed_but_noncontiguous_updates(
        self, path: tuple[str | int, ...], value: object, code: int, message: str
    ) -> None:
        # Given: a well-shaped two-step producer with one counterfeit content/counter assertion
        stalled_outer_generation = path == ("update_evidence", "after", "parameter_generation_id")
        report = _update_report_document("train-step" if stalled_outer_generation else "train")
        _mutate_wire(report["provenance"], path, value)
        if path == ("train_steps",) and value == []:
            # Preserve the exact now-empty train role set so the contiguous-step refusal,
            # rather than the earlier complete-role refusal, is actually discriminated.
            report["inputs"] = [
                item for item in report["inputs"] if not item["name"].startswith("step_")
            ]
        # When: report-local authority authenticates every step against the outer references
        # Then: exact semantic or format refusal survives, without any engine execution
        with pytest.raises(RecordAdmissionError) as refusal:
            update_records.update_authority(report)
        _assert_wire_refusal(refusal.value, code, message)

    @pytest.mark.parametrize(
        "case",
        (
            pytest.param("input-role", id="input-role"),
            pytest.param("output-role", id="output-role"),
            pytest.param("input-format", id="input-format"),
            pytest.param("output-format", id="output-format"),
            pytest.param("ledger", id="ledger"),
            pytest.param("inline-wrong-verb", id="inline-wrong-verb"),
        ),
    )
    def should_refuse_inconsistent_state_routes_and_reset_lineage(self, case: str) -> None:
        # Given: a valid single-step producer with a substituted route or reset-lineage fact
        report = _update_report_document()
        code, message = 2, "producer source-state format differs"
        if case in ("input-role", "output-role"):
            report["inputs" if case == "input-role" else "outputs"].pop()
            code, message = 4, "producer artifact roles do not match its verb and steps"
        elif case in ("input-format", "output-format"):
            report["inputs" if case == "input-format" else "outputs"][0]["media_type"] = "wrong"
            if case == "output-format":
                message = "producer next-state format differs"
        elif case == "ledger":
            report["outputs"][3]["sha256"] = "0" * 64
            message = "optimizer update producer changed reset lineage"
        else:
            report["provenance"]["train_steps"] = _update_report_document("train")["provenance"][
                "train_steps"
            ]
            message = "producer inline steps do not match its verb"
        # When: the wire join checks the complete role set and unchanged reset lineage
        # Then: the counterfeit producer cannot authorize a next-state transition
        with pytest.raises(RecordAdmissionError) as refusal:
            update_records.update_authority(report)
        _assert_wire_refusal(refusal.value, code, message)

    def should_reject_next_state_or_same_generation_snapshot_content_substitution(self) -> None:
        # Given: the original next-state reference and a different current content digest
        produced = RequestArtifactReference(**_producer_reference("next_parameters"))
        supplied = replace(produced, name="parameters", sha256="0" * 64)
        # When: next-state and same-generation snapshot assertions join current content
        # Then: both substitutions refuse, even though their paths and role aliases are valid
        with pytest.raises(RecordAdmissionError) as state:
            producer_records.match_state_outputs(
                (produced,), {"parameters": supplied}, ("parameters",)
            )
        _assert_wire_refusal(
            state.value, 2, "producer next-state output differs from supplied current artifact"
        )
        with pytest.raises(RecordAdmissionError) as snapshot:
            producer_records.require_snapshot_fingerprints(
                _cache_report_document()["provenance"]["snapshots"], "6" * 64, "0" * 64
            )
        _assert_wire_refusal(
            snapshot.value, 2, "producer snapshot fingerprint differs from current parameter bytes"
        )
