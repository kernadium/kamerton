"""Known answers and strict refusals for the tagged optimizer-state descriptor."""

import hashlib
import json
from collections.abc import Callable
from copy import deepcopy
from dataclasses import replace
from typing import Any, cast

import pytest
import rfc8785

from kamerton_canonical.configuration import (
    OPTIMIZER_STATE_COMPATIBILITY_PROJECTION_NAME,
    OptimizerStateCompatibility,
    optimizer_state_compatibility_sha256,
)
from kamerton_canonical.errors import CanonicalReferenceError
from kamerton_canonical.optimizer.state_persistence import state_artifact as state_codec
from kamerton_canonical.optimizer.state_persistence.state_artifact import (
    OptimizerStateArtifact,
    PayloadIdentity,
    decode_optimizer_state_artifact,
    encode_optimizer_state_artifact,
    optimizer_state_artifact_sha256,
    payload_identity,
)
from tests.noncanonical_json_cases import noncanonical_json_cases

_SHA_A = "a" * 64
_SHA_B = "b" * 64
_SHA_C = "c" * 64
_SHA_D = "d" * 64
_EXPECTED_BYTE_COUNT = 1359
_MAXIMUM_DESCRIPTOR_BYTE_COUNT = 1404
_PROTECTED_CAP = 1404
_EXPECTED_SHA256 = "efa7b10e8043ceab80e4e162b2c0d4b3f7edfd0cd2e73be9c5cae40e71d6cee5"
_MAXIMUM_DESCRIPTOR_SHA256 = "be18a6e3aa8343191a2059bc4a3b617d2bf01b25b4ae211e70372c48c926c28d"


def _compatibility() -> OptimizerStateCompatibility:
    return OptimizerStateCompatibility(
        projection_name=OPTIMIZER_STATE_COMPATIBILITY_PROJECTION_NAME,
        model_sha256=_SHA_A,
        optimizer_algorithm_id="adamw_with_cohort_products_v1",
        optimizer_variant="hybrid_blockwise_adamw8bit",
        optimizer_state_encoding_id="optimizer_state_tensorpack_and_ledger_v1",
        optimizer_state_codec_id="dynamic_blockwise_q8_moment_tensors_v1",
        parameter_role_assignment_id="residual_swiglu_mlp_parameter_roles_v1",
        parameter_cohort_layout_id="residual_swiglu_mlp_update_cohorts_v1",
        master_dtype="fp32",
        beta_one=0.9,
        beta_two=0.99,
        bias_correction_freeze_reset_semantics_id=("cohort_bias_correction_freeze_reset_v1"),
    )


def _artifact() -> OptimizerStateArtifact:
    compatibility = _compatibility()
    return OptimizerStateArtifact(
        configuration_sha256=_SHA_A,
        optimizer_state_compatibility=compatibility,
        optimizer_state_compatibility_sha256=optimizer_state_compatibility_sha256(compatibility),
        optimizer_variant="hybrid_blockwise_adamw8bit",
        parameter_generation_id=_SHA_B,
        state_tensorpack=PayloadIdentity(byte_count=1234, sha256=_SHA_C),
        neuron_reset_generation_ledger=PayloadIdentity(byte_count=321, sha256=_SHA_D),
    )


def _payload() -> bytes:
    return encode_optimizer_state_artifact(_artifact())


def _decode(payload: bytes) -> OptimizerStateArtifact:
    return decode_optimizer_state_artifact(
        payload,
        expected_byte_count=len(payload),
        expected_sha256=hashlib.sha256(payload).hexdigest(),
    )


class WhenOptimizerStateIsDescribed:
    def should_match_the_independent_canonical_identity_when_encoded(self) -> None:
        # Given: the outer tag and exact state TensorPack/ledger identities
        artifact = _artifact()

        # When: the current descriptor is encoded
        payload = encode_optimizer_state_artifact(artifact)

        # Then: it has one frozen canonical identity and no duplicated numeric state
        assert len(payload) == _EXPECTED_BYTE_COUNT
        assert optimizer_state_artifact_sha256(payload) == _EXPECTED_SHA256
        assert payload.startswith(b'{"configuration_sha256"')
        assert b'"contract_id":"kamerton:optimizer_state:1.0"' in payload
        assert b'"first_moment"' not in payload
        assert not payload.endswith(b"\n")

    def should_roundtrip_every_tag_and_contained_identity_when_decoded(self) -> None:
        # Given: authenticated canonical descriptor bytes
        payload = _payload()

        # When: the strict reader decodes them
        decoded = _decode(payload)

        # Then: all typed values and bytes remain exact
        assert decoded == _artifact()
        assert encode_optimizer_state_artifact(decoded) == payload

    def should_derive_a_payload_identity_when_nonempty_bytes_are_supplied(self) -> None:
        # Given: one contained state payload
        payload = b"OTHERTPK\x00state"

        # When: its descriptor identity is derived
        identity = payload_identity(payload)

        # Then: byte count and digest bind exactly those immutable bytes
        assert identity == PayloadIdentity(
            byte_count=len(payload), sha256=hashlib.sha256(payload).hexdigest()
        )

    def should_attain_the_exact_maximal_descriptor_known_answer(self) -> None:
        # Given: every field uses its longest valid closed representation
        compatibility = replace(
            _compatibility(),
            model_sha256="f" * 64,
            beta_one=0.0000010000497923101648,
            beta_two=0.0000010000497923101648,
        )
        artifact = OptimizerStateArtifact(
            configuration_sha256="f" * 64,
            optimizer_state_compatibility=compatibility,
            optimizer_state_compatibility_sha256=optimizer_state_compatibility_sha256(
                compatibility
            ),
            optimizer_variant="hybrid_blockwise_adamw8bit",
            parameter_generation_id="f" * 64,
            state_tensorpack=PayloadIdentity(byte_count=(1 << 64) - 1, sha256="f" * 64),
            neuron_reset_generation_ledger=PayloadIdentity(
                byte_count=(1 << 64) - 1, sha256="f" * 64
            ),
        )

        # When: the complete descriptor is encoded
        payload = encode_optimizer_state_artifact(artifact)

        # Then: the exact maximum is accepted and its adjacent byte count is refused
        assert len(payload) == _MAXIMUM_DESCRIPTOR_BYTE_COUNT
        assert state_codec.MAXIMUM_OPTIMIZER_STATE_DESCRIPTOR_BYTE_COUNT == _PROTECTED_CAP
        assert len(payload) == state_codec.MAXIMUM_OPTIMIZER_STATE_DESCRIPTOR_BYTE_COUNT
        assert optimizer_state_artifact_sha256(payload) == _MAXIMUM_DESCRIPTOR_SHA256
        assert _decode(payload) == artifact
        oversized = payload + b" "
        assert len(oversized) == _PROTECTED_CAP + 1
        with pytest.raises(CanonicalReferenceError, match="expected_byte_count"):
            _decode(oversized)

    @pytest.mark.parametrize(
        "mutation",
        ("compatibility-digest", "outer-variant", "compatibility-field"),
        ids=("compatibility-digest", "outer-variant", "compatibility-field"),
    )
    def should_refuse_internally_inconsistent_persisted_compatibility(self, mutation: str) -> None:
        # Given: authenticated descriptor bytes with one persisted-record inconsistency
        document = cast(dict[str, Any], json.loads(_payload()))
        if mutation == "compatibility-digest":
            document["optimizer_state_compatibility_sha256"] = "f" * 64
        elif mutation == "outer-variant":
            document["optimizer_variant"] = "adamw32"
        else:
            compatibility = cast(dict[str, Any], document["optimizer_state_compatibility"])
            compatibility["unknown"] = None
        payload = rfc8785.dumps(document)

        # When: persisted compatibility is authenticated before live comparison
        # Then: record/digest/outer-tag inconsistency is an artifact refusal
        with pytest.raises(CanonicalReferenceError):
            _decode(payload)


@pytest.mark.parametrize(
    ("path", "replacement"),
    (
        pytest.param(("contract_id",), "kamerton:optimizer_state:2.0", id="contract"),
        pytest.param(("configuration_sha256",), "A" * 64, id="configuration"),
        pytest.param(("optimizer_variant",), "adam", id="variant"),
        pytest.param(("parameter_generation_id",), "", id="generation"),
        pytest.param(("state_tensorpack", "byte_count"), "01234", id="leading-zero"),
        pytest.param(("state_tensorpack", "byte_count"), 1234, id="numeric-count"),
        pytest.param(("state_tensorpack", "sha256"), "e" * 63, id="state-digest"),
        pytest.param(("neuron_reset_generation_ledger", "byte_count"), "0", id="empty-ledger"),
    ),
)
def test_should_refuse_an_invalid_field_when_state_descriptor_is_decoded(
    path: tuple[str, ...], replacement: object
) -> None:
    # Given: authenticated canonical bytes containing one invalid closed value
    document = cast(dict[str, Any], json.loads(_payload()))
    owner = document
    for field in path[:-1]:
        owner = cast(dict[str, Any], owner[field])
    owner[path[-1]] = replacement
    payload = rfc8785.dumps(document)

    # When: the descriptor is decoded
    # Then: no variant, digest, or count is inferred or normalized
    with pytest.raises(CanonicalReferenceError):
        _decode(payload)


@pytest.mark.parametrize(
    "location",
    (
        pytest.param("top-extra", id="top-extra"),
        pytest.param("top-missing", id="top-missing"),
        pytest.param("state", id="state"),
        pytest.param("ledger", id="ledger"),
    ),
)
def test_should_refuse_an_open_or_incomplete_descriptor_when_fields_are_checked(
    location: str,
) -> None:
    # Given: one field-set mutation in an otherwise canonical descriptor
    document = cast(dict[str, Any], json.loads(_payload()))
    mutated = deepcopy(document)
    if location == "top-extra":
        mutated["unknown"] = None
    elif location == "top-missing":
        del mutated["optimizer_variant"]
    elif location == "state":
        cast(dict[str, Any], mutated["state_tensorpack"])["unknown"] = 0
    else:
        del cast(dict[str, Any], mutated["neuron_reset_generation_ledger"])["sha256"]
    payload = rfc8785.dumps(mutated)

    # When: the exact field denominator is validated
    # Then: additions and omissions both fail closed
    with pytest.raises(CanonicalReferenceError, match="fields"):
        _decode(payload)


@noncanonical_json_cases(_payload())
def test_should_refuse_noncanonical_bytes_when_outer_identity_matches(payload: bytes) -> None:
    # Given: the outer identity accurately describes malformed descriptor bytes

    # When: strict decoding reaches the persisted representation
    # Then: duplicate, nonfinite, BOM, UTF-8, and canonical-byte rules fail
    with pytest.raises(CanonicalReferenceError):
        _decode(payload)


def test_should_authenticate_the_outer_identity_before_parsing_when_it_is_wrong() -> None:
    # Given: valid descriptor bytes and invalid external identities
    payload = _payload()

    # When: count and digest admission runs
    # Then: malformed metadata and mismatches refuse before parsing
    with pytest.raises(CanonicalReferenceError, match="expected_byte_count"):
        decode_optimizer_state_artifact(payload, expected_byte_count=True, expected_sha256=_SHA_A)
    with pytest.raises(CanonicalReferenceError, match="byte count mismatch"):
        decode_optimizer_state_artifact(
            payload, expected_byte_count=len(payload) + 1, expected_sha256=_SHA_A
        )
    with pytest.raises(CanonicalReferenceError, match="expected optimizer state artifact"):
        decode_optimizer_state_artifact(
            payload,
            expected_byte_count=len(payload),
            expected_sha256=_SHA_A.upper(),
        )
    with pytest.raises(CanonicalReferenceError, match="SHA-256 mismatch"):
        decode_optimizer_state_artifact(
            payload, expected_byte_count=len(payload), expected_sha256=_SHA_A
        )


def test_should_refuse_foreign_types_or_empty_payloads_when_constructed() -> None:
    # Given: values that cannot carry an exact outer state identity

    # When: construction or encoding is attempted
    # Then: every exact type and nonempty-payload boundary is enforced
    with pytest.raises(CanonicalReferenceError, match="state_tensorpack"):
        replace(_artifact(), state_tensorpack=cast(PayloadIdentity, object()))
    with pytest.raises(CanonicalReferenceError, match="nonempty exact bytes"):
        payload_identity(b"")
    with pytest.raises(CanonicalReferenceError, match="exact type"):
        encode_optimizer_state_artifact(cast(OptimizerStateArtifact, object()))


@pytest.mark.parametrize(
    ("operation", "message"),
    (
        pytest.param(
            lambda: PayloadIdentity(byte_count=True, sha256=_SHA_A),
            "positive non-boolean",
            id="boolean-payload-count",
        ),
        pytest.param(
            lambda: replace(
                _artifact(),
                neuron_reset_generation_ledger=cast(PayloadIdentity, object()),
            ),
            "exact payload identity",
            id="foreign-ledger-identity",
        ),
        pytest.param(
            lambda: state_codec._canonical_bytes({"wide": 10**400}),
            "RFC 8785",
            id="unrepresentable-canonical-integer",
        ),
        pytest.param(
            lambda: optimizer_state_artifact_sha256(cast(bytes, object())),
            "exact bytes",
            id="foreign-digest-payload",
        ),
        pytest.param(
            lambda: decode_optimizer_state_artifact(
                cast(bytes, object()), expected_byte_count=1, expected_sha256=_SHA_A
            ),
            "exact bytes",
            id="foreign-decoder-payload",
        ),
    ),
)
def test_should_refuse_an_invalid_state_edge_when_exact_domains_are_enforced(
    operation: Callable[[], object], message: str
) -> None:
    # Given: one value outside a closed optimizer-state artifact domain
    # When: its exact boundary is invoked
    # Then: the invalid value is refused without normalization
    with pytest.raises(CanonicalReferenceError, match=message):
        operation()


def test_should_refuse_a_typed_roundtrip_mismatch_when_decoded_bytes_change(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: valid authenticated bytes whose typed re-encoder is made inconsistent
    payload = _payload()

    def mismatched_encoding(_artifact_value: OptimizerStateArtifact) -> bytes:
        return b"mismatch"

    monkeypatch.setattr(state_codec, "encode_optimizer_state_artifact", mismatched_encoding)

    # When: the decoder completes typed reconstruction
    # Then: its final exact-byte agreement guard refuses the mismatch
    with pytest.raises(CanonicalReferenceError, match="disagrees with typed values"):
        _decode(payload)
