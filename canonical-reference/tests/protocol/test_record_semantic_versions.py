"""Current init/reset records authenticate uniform semantic maps without rule hashes."""

import hashlib
import json
from dataclasses import replace
from typing import Any, cast

import pytest
import rfc8785

from kamerton_canonical.configuration import plan_parameter_shapes
from kamerton_canonical.configuration.consumed_versions import (
    consumed_versions_from_document,
    initialization_record_versions,
    neuron_reset_event_versions,
)
from kamerton_canonical.errors import CanonicalReferenceError
from kamerton_canonical.optimizer.cohorts import intermediate_update_cohort_ordinal
from kamerton_canonical.optimizer.neuron_reset.neuron_reset_event import (
    NeuronResetEvent,
    NeuronResetEventSlice,
    decode_neuron_reset_event,
    encode_neuron_reset_event,
)
from kamerton_canonical.optimizer.ports import optimizer_reset_prng_semantics_id
from kamerton_canonical.runner.protocol.initialization_record import (
    decode_initialization_record,
    encode_initialization_record,
)
from tests.optimizer_state.test_initialization_records import _model, _record


def _event() -> NeuronResetEvent:
    ordinal = intermediate_update_cohort_ordinal(plan_parameter_shapes(_model()), 0, 0)
    return NeuronResetEvent(
        action_identity_sha256="1" * 64,
        initialization_event_identity_sha256="2" * 64,
        policy_identity_sha256=None,
        parameter_seed="0x0000000000000123",
        optimizer_variant="adamw32",
        selected_slices=(
            NeuronResetEventSlice(
                block_number=0,
                intermediate_index=0,
                update_cohort_ordinal=ordinal,
                neuron_reset_generation=1,
                up_projection_row_sha256="3" * 64,
                gate_projection_row_sha256="4" * 64,
                down_projection_column_sha256="5" * 64,
            ),
        ),
        pre_parameter_generation_id="6" * 64,
        post_parameter_generation_id="7" * 64,
        pre_neuron_reset_generation_ledger_sha256="8" * 64,
        post_neuron_reset_generation_ledger_sha256="9" * 64,
    )


def _decode(role: str, payload: bytes) -> object:
    digest = hashlib.sha256(payload).hexdigest()
    if role == "initialization":
        return decode_initialization_record(
            payload, expected_byte_count=len(payload), expected_sha256=digest
        )
    return decode_neuron_reset_event(
        _model(),
        payload,
        parameter_seed_identity="0x0000000000000123",
        expected_byte_count=len(payload),
        expected_sha256=digest,
    )


@pytest.mark.parametrize(
    "role",
    [
        pytest.param("initialization", id="initialization"),
        pytest.param("reset", id="reset"),
    ],
)
def test_should_roundtrip_current_records_when_uniform_maps_bind_actual_laws(role: str) -> None:
    # Given: A current ordinary record and the one source-owned semantic declaration.
    value: object
    if role == "initialization":
        value = _record(training=False)
        payload = encode_initialization_record(value)
    else:
        value = _event()
        payload = encode_neuron_reset_event(value)
    expected = (
        initialization_record_versions()
        if role == "initialization"
        else neuron_reset_event_versions()
    )
    # When: The real authenticated current reader decodes the actual canonical bytes.
    restored = _decode(role, payload)
    # Then: The complete record meanings survive without protected-file fingerprints.
    assert restored == value
    document = json.loads(payload)
    assert {key: document[key] for key in expected.document()} == expected.document()
    assert "prng_decision" not in document and "decision_sha256" not in document
    assert (
        optimizer_reset_prng_semantics_id()
        == dict(neuron_reset_event_versions().spec_versions)["neuron_reset_prng"]
    )


@pytest.mark.parametrize(
    "role",
    [
        pytest.param("initialization", id="initialization"),
        pytest.param("reset", id="reset"),
    ],
)
@pytest.mark.parametrize(
    "mutation",
    [
        pytest.param("old", id="fingerprint-rule-shape"),
        pytest.param("missing", id="missing-meaning"),
        pytest.param("unknown", id="unknown-meaning"),
        pytest.param("different", id="different-known-meaning"),
        pytest.param("revision", id="bare-rule-revision"),
        pytest.param("digest", id="opaque-rule-fingerprint"),
    ],
)
def test_should_refuse_records_when_semantic_admission_is_incomplete_or_foreign(
    role: str,
    mutation: str,
) -> None:
    # Given: One honestly byte-authenticated mutation of a current record.
    payload = (
        encode_initialization_record(_record(training=False))
        if role == "initialization"
        else encode_neuron_reset_event(_event())
    )
    document = json.loads(payload)
    if mutation == "old":
        for key in initialization_record_versions().document():
            del document[key]
        document["prng_decision" if role == "initialization" else "decision_sha256"] = {}
    elif mutation == "missing":
        del document["spec_versions"]["graph"]
    elif mutation == "unknown":
        document["spec_versions"]["unknown"] = "unknown_v1"
    else:
        document["spec_versions"]["graph"] = (
            "7"
            if mutation == "revision"
            else "0" * 64
            if mutation == "digest"
            else "foreign_graph_v1"
        )
    mutated = rfc8785.dumps(cast(Any, document))
    # When: The sole current reader reaches closed shape and semantic validation.
    # Then: No rule hash, default, alias or unknown meaning becomes current lineage.
    with pytest.raises(CanonicalReferenceError):
        _decode(role, mutated)


def test_should_refuse_forged_event_versions_when_typed_encoder_is_called() -> None:
    # Given: A well-formed but foreign semantic roster supplied directly to the typed API.
    value = _event()
    document = value.consumed_versions.document()
    document["spec_versions"]["optimizer_age"] = "foreign_age_v1"
    # When: Typed construction snapshots and validates the complete exact record map.
    # Then: Current record creation cannot bypass the same decoder's semantic admission.
    with pytest.raises(CanonicalReferenceError, match="version differs"):
        replace(value, consumed_versions=consumed_versions_from_document(document))
