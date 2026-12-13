"""Refuse mismatched-codec state before contained moment decoding."""

import hashlib
import json
from dataclasses import replace
from typing import Never

import pytest
import rfc8785

from kamerton_canonical.configuration import (
    OptimizerVariant,
    derive_optimizer_state_compatibility,
    plan_parameter_shapes,
)
from kamerton_canonical.errors import CanonicalReferenceError
from kamerton_canonical.optimizer.state_persistence import state_codec
from kamerton_canonical.optimizer.state_persistence.state_codec import (
    OptimizerStateArtifactPayloads,
    load_state,
)
from kamerton_canonical.optimizer.state_persistence.state_records import optimizer_state_records
from kamerton_canonical.optimizer.state_persistence.state_streaming import (
    OptimizerStateArtifactSources,
    load_state_from_sources,
)
from tests.optimizer_state.optimizer_state_codec_support import (
    bindings,
    configuration_record,
    dumped,
    graph,
    optimizer,
    parameters,
    with_state_records,
)
from tests.optimizer_state.test_optimizer_state_authentication import _ClosingSource

_SECOND_MOMENT_RECORD_COUNT = 2


def _positive_scale_payload() -> OptimizerStateArtifactPayloads:
    model, _, _, candidate, payloads = dumped("hybrid_blockwise_adamw8bit")
    records = list(optimizer_state_records(plan_parameter_shapes(model), candidate.optimizer_state))
    selected = 0
    for index, record in enumerate(records):
        if record.name == "input_projection.weight.second_moment.moment_scale":
            payload = bytearray(record.payload)
            payload[:4] = (0x3F80_0000).to_bytes(4, "little")
        elif record.name == "input_projection.weight.second_moment.moment_code":
            payload = bytearray(record.payload)
            payload[255] = 255
            assert payload[0] == 0
        else:
            continue
        records[index] = replace(record, payload=bytes(payload))
        selected += 1
    assert selected == _SECOND_MOMENT_RECORD_COUNT
    return with_state_records(payloads, tuple(records))


def _with_mismatched_codec_identity(
    payloads: OptimizerStateArtifactPayloads,
) -> OptimizerStateArtifactPayloads:
    document = json.loads(payloads.descriptor_bytes)
    projection = document["optimizer_state_compatibility"]
    projection["optimizer_state_codec_id"] = "unknown_q8_codec_a"
    document["optimizer_state_compatibility_sha256"] = hashlib.sha256(
        rfc8785.dumps(projection)
    ).hexdigest()
    return replace(payloads, descriptor_bytes=rfc8785.dumps(document))


def _decode_tripwire(*_arguments: object, **_keywords: object) -> Never:
    raise AssertionError("mismatched codec state reached contained TensorPack decode")


@pytest.mark.parametrize("streaming", (False, True), ids=("buffered", "streaming"))
def test_should_refuse_mismatched_codec_before_decode_when_positive_scale_code_zero_is_saved(
    streaming: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: a complete positive-scale/code-0 payload with self-consistent mismatched-codec hashes
    current = _positive_scale_payload()
    model = graph("hybrid_blockwise_adamw8bit")
    operation = bindings(model, optimizer("hybrid_blockwise_adamw8bit"), parameters(model))
    # The complete current control loads; this is not a rejection of malformed moment bytes.
    admitted = load_state(
        bindings=operation,
        payloads=current,
        descriptor_byte_count=len(current.descriptor_bytes),
        descriptor_sha256=hashlib.sha256(current.descriptor_bytes).hexdigest(),
    )
    assert admitted.optimizer_state.optimizer_variant == "hybrid_blockwise_adamw8bit"
    payloads = _with_mismatched_codec_identity(current)
    state_source = _ClosingSource(
        payloads.state_tensorpack_bytes, len(payloads.state_tensorpack_bytes)
    )
    ledger_source = _ClosingSource(
        payloads.neuron_reset_generation_ledger_bytes,
        len(payloads.neuron_reset_generation_ledger_bytes),
    )
    sources = OptimizerStateArtifactSources(
        descriptor_bytes=payloads.descriptor_bytes,
        state_tensorpack_source=state_source,
        neuron_reset_generation_ledger_source=ledger_source,
    )
    monkeypatch.setattr(state_codec, "decode_tensorpack", _decode_tripwire)

    # When: the actual loader receives the mismatched positive-scale codec identity.
    # Then: it refuses before touching either contained source.
    with pytest.raises(CanonicalReferenceError, match="codec disagrees"):
        if streaming:
            load_state_from_sources(
                bindings=operation,
                sources=sources,
                descriptor_byte_count=len(payloads.descriptor_bytes),
                descriptor_sha256=hashlib.sha256(payloads.descriptor_bytes).hexdigest(),
            )
        else:
            load_state(
                bindings=operation,
                payloads=payloads,
                descriptor_byte_count=len(payloads.descriptor_bytes),
                descriptor_sha256=hashlib.sha256(payloads.descriptor_bytes).hexdigest(),
            )
    assert not state_source.opened and not ledger_source.opened


def test_should_derive_variant_specific_codec_identities_when_state_compatibility_is_derived() -> (
    None
):
    # Given: both live optimizer variants use the same configuration owner.
    variants: tuple[OptimizerVariant, ...] = ("adamw32", "hybrid_blockwise_adamw8bit")
    # When: that owner derives each variant's state compatibility.
    identities = {
        variant: derive_optimizer_state_compatibility(
            configuration_record(graph(variant), optimizer(variant))
        ).optimizer_state_codec_id
        for variant in variants
    }
    # Then: each variant derives its declared codec identity.
    assert identities == {
        "adamw32": "fp32_moment_tensors_v1",
        "hybrid_blockwise_adamw8bit": "dynamic_blockwise_q8_moment_tensors_v1",
    }
