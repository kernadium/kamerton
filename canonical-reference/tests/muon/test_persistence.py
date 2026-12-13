"""Actual buffered persistence, target continuation and exact specified-bound controls."""

import hashlib
import json
from collections.abc import Callable
from copy import replace
from pathlib import Path

import pytest
import rfc8785

from kamerton_canonical.configuration import (
    ConfigurationError,
    OptimizerVariant,
    optimizer_state_compatibility_bytes,
    optimizer_state_compatibility_from_document,
)
from kamerton_canonical.optimizer.state_persistence.state_artifact import (
    DESCRIPTOR_LIMIT_BY_VARIANT,
    MAXIMUM_REGISTERED_OPTIMIZER_STATE_DESCRIPTOR_BYTE_COUNT,
    decode_optimizer_state_artifact,
    registered_descriptor_maximum,
)
from kamerton_canonical.optimizer.state_persistence.state_codec import (
    OptimizerStateArtifactPayloads,
    OptimizerStateBindings,
    dump_state,
    load_state,
)
from kamerton_canonical.optimizer.state_persistence.state_streaming import (
    OptimizerStateArtifactSources,
    load_state_from_sources,
)
from tests.muon.support import muon_configuration, state_bytes
from tests.optimizer_state.optimizer_state_codec_support import (
    bindings,
    candidate,
    graph,
    parameters,
)
from tests.optimizer_state.optimizer_state_codec_support import optimizer as adamw_configuration
from tests.optimizer_state.test_optimizer_state_streaming import _MemorySource


@pytest.mark.parametrize(
    "variant",
    [
        pytest.param("muon_hybrid32", id="fp32"),
        pytest.param("muon_hybrid_blockwise8bit", id="q8"),
    ],
)
def test_should_roundtrip_actual_state_when_shared_rate_changes_compatibly(
    variant: OptimizerVariant,
) -> None:
    # Given: One fresh complete Muon candidate and a compatible target rate/decay change.
    model = graph("adamw32")
    optimizer = muon_configuration(variant)
    values = parameters(model)
    original = candidate(model, optimizer, values)
    payloads = dump_state(bindings=bindings(model, optimizer, values), candidate=original)
    target = replace(optimizer, learning_rate=0.0625, weight_decay=0.0)
    # When: The ordinary authenticated loader compares independently derived target compatibility.
    loaded = load_state(
        bindings=bindings(model, target, values),
        payloads=payloads,
        descriptor_byte_count=len(payloads.descriptor_bytes),
        descriptor_sha256=hashlib.sha256(payloads.descriptor_bytes).hexdigest(),
    )
    # Then: Exact stored state and original source-configuration provenance survive continuation.
    assert state_bytes(model, loaded.optimizer_state) == state_bytes(
        model, original.optimizer_state
    )
    assert loaded.source_configuration_sha256 == original.source_configuration_sha256


@pytest.mark.parametrize(
    "variant",
    [
        pytest.param("muon_hybrid32", id="fp32"),
        pytest.param("muon_hybrid_blockwise8bit", id="q8"),
    ],
)
def test_should_refuse_first_momentum_difference_when_loading_incompatible_target(
    variant: OptimizerVariant,
) -> None:
    # Given: A real saved source and target differing only in materialized momentum.
    model = graph("adamw32")
    optimizer = muon_configuration(variant)
    values = parameters(model)
    original = candidate(model, optimizer, values)
    payloads = dump_state(bindings=bindings(model, optimizer, values), candidate=original)
    # When: The ordinary loader authenticates all bytes then compares the thirteen-field record.
    with pytest.raises(ValueError, match="momentum"):
        load_state(
            bindings=bindings(model, replace(optimizer, momentum=0.25), values),
            payloads=payloads,
            descriptor_byte_count=len(payloads.descriptor_bytes),
            descriptor_sha256=hashlib.sha256(payloads.descriptor_bytes).hexdigest(),
        )
    # Then: The original persisted source still decodes with its exact original identity.
    assert (
        decode_optimizer_state_artifact(
            payloads.descriptor_bytes,
            expected_byte_count=len(payloads.descriptor_bytes),
            expected_sha256=hashlib.sha256(payloads.descriptor_bytes).hexdigest(),
        ).optimizer_variant
        == variant
    )


@pytest.mark.parametrize(
    "variant,projection_bound,descriptor_bound",
    [
        pytest.param("muon_hybrid32", 803, 1487, id="fp32-max"),
        pytest.param("muon_hybrid_blockwise8bit", 819, 1515, id="q8-max"),
    ],
)
def test_should_attain_exact_specified_bounds_when_maximal_records_are_serialized(
    variant: OptimizerVariant, projection_bound: int, descriptor_bound: int
) -> None:
    # Given: The installed specified records, not a run-folder fixture or generated answer.
    path = Path(__file__).resolve().parents[3] / "spec/decisions/OPT-STATE-001.json"
    maximum = json.loads(path.read_bytes())["normative_value"]["muon_hybrid"][
        "maximum_encodings_by_variant"
    ][variant]
    known = maximum["maximal_descriptor_known_answer"]
    descriptor = rfc8785.dumps(known["descriptor"])
    # When: The real typed projection and descriptor codecs process their longest legal record.
    artifact = decode_optimizer_state_artifact(
        descriptor,
        expected_byte_count=len(descriptor),
        expected_sha256=hashlib.sha256(descriptor).hexdigest(),
    )
    projection = optimizer_state_compatibility_bytes(artifact.optimizer_state_compatibility)
    # Then: Physical lengths/hashes attain both bounds and the adjacent byte is refused.
    assert len(projection) == projection_bound
    assert len(descriptor) == descriptor_bound
    assert hashlib.sha256(descriptor).hexdigest() == known["canonical_sha256"]
    over = descriptor + bytes([10])
    with pytest.raises(ValueError, match="limit"):
        decode_optimizer_state_artifact(
            over, expected_byte_count=len(over), expected_sha256=hashlib.sha256(over).hexdigest()
        )


def test_should_derive_the_common_descriptor_cap_when_the_specified_maxima_are_registered() -> None:
    # Given: The four exact descriptor maxima specified per variant by OPT-STATE-001.
    specified = {
        "adamw32": 1404,
        "hybrid_blockwise_adamw8bit": 1404,
        "muon_hybrid32": 1487,
        "muon_hybrid_blockwise8bit": 1515,
    }
    # When: The common initial read cap is derived from the registered maxima.
    cap = registered_descriptor_maximum(DESCRIPTOR_LIMIT_BY_VARIANT)
    # Then: The registry is exactly the specified table, and the cap is its largest entry, the
    # 8-bit Muon maximum of 1,515 bytes.
    assert dict(DESCRIPTOR_LIMIT_BY_VARIANT) == specified
    assert cap == specified["muon_hybrid_blockwise8bit"]
    assert cap == MAXIMUM_REGISTERED_OPTIMIZER_STATE_DESCRIPTOR_BYTE_COUNT


def test_should_follow_a_planted_larger_maximum_when_the_common_cap_is_derived() -> None:
    # Given: The registered maxima plus one planted variant a byte above the largest of them.
    planted_maximum = MAXIMUM_REGISTERED_OPTIMIZER_STATE_DESCRIPTOR_BYTE_COUNT + 1
    planted = {**DESCRIPTOR_LIMIT_BY_VARIANT, "planted_variant": planted_maximum}
    # When: The common read cap is derived from the planted registry.
    cap = registered_descriptor_maximum(planted)
    # Then: The cap follows the planted maximum, so it is derived rather than a fixed literal.
    assert cap == planted_maximum


def _specified_maximal_descriptor(known_answer_path: tuple[str, ...]) -> bytes:
    path = Path(__file__).resolve().parents[3] / "spec/decisions/OPT-STATE-001.json"
    known = json.loads(path.read_bytes())["normative_value"]
    for key in known_answer_path:
        known = known[key]
    return rfc8785.dumps(known["descriptor"])


def _load_whole_bytes(
    live: OptimizerStateBindings, descriptor: bytes, source: _MemorySource
) -> None:
    del source  # The whole-bytes reader takes the payloads themselves, not sources.
    load_state(
        bindings=live,
        payloads=OptimizerStateArtifactPayloads(
            descriptor_bytes=descriptor,
            state_tensorpack_bytes=b"x",
            neuron_reset_generation_ledger_bytes=b"x",
        ),
        descriptor_byte_count=len(descriptor),
        descriptor_sha256=hashlib.sha256(descriptor).hexdigest(),
    )


def _load_streamed(live: OptimizerStateBindings, descriptor: bytes, source: _MemorySource) -> None:
    load_state_from_sources(
        bindings=live,
        sources=OptimizerStateArtifactSources(
            descriptor_bytes=descriptor,
            state_tensorpack_source=source,
            neuron_reset_generation_ledger_source=source,
        ),
        descriptor_byte_count=len(descriptor),
        descriptor_sha256=hashlib.sha256(descriptor).hexdigest(),
    )


_ADAMW_KNOWN_ANSWER = ("state", "descriptor", "maximal_encoding_known_answer")
_MUON_FP32_KNOWN_ANSWER = (
    "muon_hybrid",
    "maximum_encodings_by_variant",
    "muon_hybrid32",
    "maximal_descriptor_known_answer",
)
_MUON_Q8_KNOWN_ANSWER = (
    "muon_hybrid",
    "maximum_encodings_by_variant",
    "muon_hybrid_blockwise8bit",
    "maximal_descriptor_known_answer",
)


@pytest.mark.parametrize(
    "known_answer_path,variant_limit,reader,message",
    [
        pytest.param(
            _ADAMW_KNOWN_ANSWER, 1404, _load_whole_bytes, "selected descriptor", id="adamw-whole"
        ),
        pytest.param(
            _ADAMW_KNOWN_ANSWER, 1404, _load_streamed, "selected descriptor", id="adamw-streamed"
        ),
        pytest.param(
            _MUON_FP32_KNOWN_ANSWER, 1487, _load_whole_bytes, "selected descriptor", id="fp32-whole"
        ),
        pytest.param(
            _MUON_FP32_KNOWN_ANSWER, 1487, _load_streamed, "selected descriptor", id="fp32-streamed"
        ),
        pytest.param(
            _MUON_Q8_KNOWN_ANSWER, 1515, _load_whole_bytes, "whole-bytes adapter", id="q8-whole"
        ),
        pytest.param(
            _MUON_Q8_KNOWN_ANSWER, 1515, _load_streamed, "registered metadata cap", id="q8-streamed"
        ),
    ],
)
def test_should_refuse_one_byte_over_the_variant_limit_when_either_reader_admits_it(
    known_answer_path: tuple[str, ...],
    variant_limit: int,
    reader: Callable[[OptimizerStateBindings, bytes, _MemorySource], None],
    message: str,
) -> None:
    # Given: The variant's specified maximal descriptor plus one trailing whitespace byte, valid
    # live bindings and unopened state sources.
    descriptor = _specified_maximal_descriptor(known_answer_path) + b"\n"
    assert len(descriptor) == variant_limit + 1
    model = graph("adamw32")
    live = bindings(model, adamw_configuration("adamw32"), parameters(model))
    source = _MemorySource(b"x")
    # When: The whole-bytes or the streamed reader admits the descriptor.
    with pytest.raises(ValueError, match=message):
        reader(live, descriptor, source)
    # Then: The variant's own limit refuses it (for the 8-bit Muon variant that limit is also the
    # common read cap), before any state source is opened.
    assert source.open_count == 0


def test_should_refuse_closed_projection_when_momentum_is_omitted() -> None:
    # Given: A genuine new projection with its one required new compatibility field removed.
    model = graph("adamw32")
    optimizer = muon_configuration("muon_hybrid32")
    document = bindings(model, optimizer, parameters(model)).optimizer_state_compatibility
    decoded = json.loads(optimizer_state_compatibility_bytes(document))
    decoded.pop("momentum")
    # When: The strict thirteen-field projection decoder runs.
    with pytest.raises(ConfigurationError, match="fields"):
        optimizer_state_compatibility_from_document(decoded)
    # Then: The original record remains independently serializable with momentum present.
    assert "momentum" in json.loads(optimizer_state_compatibility_bytes(document))
