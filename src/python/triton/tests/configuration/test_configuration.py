"""Behavior tests for authenticated frozen configuration admission."""

from __future__ import annotations

import hashlib
import struct
import sys

import pytest

from kamerton_triton.configuration import (
    AdmittedConfiguration,
    ConfigurationError,
    ModelConfiguration,
    OptimizerVariant,
    parse_configuration,
    serialize_configuration,
    validate_configuration,
)
from tests.configuration.current_configuration_test_support import configuration_bytes

_GRAPH_ONLY_BYTES = configuration_bytes(training=False)
_GRAPH_ONLY_SHA256 = hashlib.sha256(_GRAPH_ONLY_BYTES).hexdigest()
_TRAINING_BYTES = configuration_bytes(training=True)
_TRAINING_SHA256 = hashlib.sha256(_TRAINING_BYTES).hexdigest()


def _admit_with_observed_identity(payload: bytes | bytearray) -> AdmittedConfiguration:
    return parse_configuration(
        payload,
        expected_byte_count=len(payload),
        expected_sha256=hashlib.sha256(payload).hexdigest(),
    )


def _replace_once(payload: bytes, before: bytes, after: bytes) -> bytes:
    assert payload.count(before) == 1
    return payload.replace(before, after, 1)


class WhenCurrentConfigurationsAreAdmitted:
    def should_match_typed_values_when_both_optimizer_branches_are_used(self) -> None:
        # Given: current graph-only and training configuration objects
        graph_bytes = _GRAPH_ONLY_BYTES
        training_bytes = _TRAINING_BYTES

        # When: both configuration branches are admitted with their current identities
        graph = parse_configuration(
            graph_bytes,
            expected_byte_count=len(graph_bytes),
            expected_sha256=_GRAPH_ONLY_SHA256,
        )
        training = parse_configuration(
            training_bytes,
            expected_byte_count=len(training_bytes),
            expected_sha256=_TRAINING_SHA256,
        )

        # Then: typed values and exact canonical bytes match the current objects
        assert graph.optimizer_configuration is None
        assert graph.model_configuration.model_width == 64
        assert graph.model_configuration.output_bias
        assert graph.serialize() == graph_bytes

        optimizer = training.optimizer_configuration
        assert optimizer is not None
        assert optimizer.optimizer_variant is OptimizerVariant.ADAMW32
        assert struct.unpack("<I", struct.pack("<f", optimizer.learning_rate))[0] == 0x3C23_D70A
        assert (
            training.execution_configuration.configuration_id == "scen001_adamw32_mse_biasless_fp32"
        )
        assert training.configuration_sha256 == _TRAINING_SHA256
        assert training.serialize() == training_bytes

    def should_accept_ecmascript_spelling_when_binary64_boundaries_are_used(self) -> None:
        # Given: current configuration bytes and canonical binary64 boundary spellings
        current = _GRAPH_ONLY_BYTES
        decimal_boundary = _replace_once(
            current,
            b"9.5367431640625e-7",
            b"0.000001",
        )
        minimum_subnormal = _replace_once(
            current,
            b"9.5367431640625e-7",
            b"5e-324",
        )

        # When: configurations containing both boundary values are admitted
        decimal = _admit_with_observed_identity(decimal_boundary)
        subnormal = _admit_with_observed_identity(minimum_subnormal)

        # Then: the values and exact canonical spellings survive admission
        assert decimal.model_configuration.rms_epsilon == 1.0e-6
        assert decimal.serialize() == decimal_boundary
        assert subnormal.model_configuration.rms_epsilon == float.fromhex("0x0.0000000000001p-1022")
        assert subnormal.serialize() == minimum_subnormal


class WhenOuterConfigurationIdentityIsInvalid:
    def should_reject_before_parsing_when_count_or_digest_is_wrong(self) -> None:
        # Given: one current configuration and incorrect observed identities
        current = _TRAINING_BYTES

        # When: admission is attempted with each incorrect identity
        # Then: count and digest authentication fail closed before parsing
        with pytest.raises(ConfigurationError, match="byte count"):
            parse_configuration(
                current,
                expected_byte_count=len(current) + 1,
                expected_sha256=_TRAINING_SHA256,
            )
        with pytest.raises(ConfigurationError, match="lowercase SHA-256"):
            parse_configuration(
                current,
                expected_byte_count=len(current),
                expected_sha256=_TRAINING_SHA256.upper(),
            )
        with pytest.raises(ConfigurationError, match="SHA-256 mismatch"):
            parse_configuration(
                current,
                expected_byte_count=len(current),
                expected_sha256="0" * 64,
            )


class WhenCanonicalConfigurationStructureIsViolated:
    def should_reject_when_whitespace_duplicate_or_branch_crossing_is_present(self) -> None:
        # Given: a current configuration and three noncanonical structural mutations
        current = _GRAPH_ONLY_BYTES
        duplicate = _replace_once(
            current,
            b'{"contract_id":',
            b'{"contract_id":"kamerton:configuration:1.0","contract_id":',
        )
        branch_crossing = _replace_once(
            current,
            b'"optimizer_configuration":null',
            b'"optimizer_configuration":{"optimizer_variant":"adamw32"}',
        )

        # When: each structurally invalid document is presented for admission
        # Then: whitespace, duplicate keys, and crossed branches are rejected
        with pytest.raises(ConfigurationError):
            _admit_with_observed_identity(current + b"\n")
        with pytest.raises(ConfigurationError):
            _admit_with_observed_identity(duplicate)
        with pytest.raises(ConfigurationError):
            _admit_with_observed_identity(branch_crossing)

    def should_reject_when_a_number_has_noncanonical_spelling(self) -> None:
        # Given: a numerically equivalent but noncanonical number spelling
        current = _GRAPH_ONLY_BYTES
        noncanonical = _replace_once(
            current,
            b"9.5367431640625e-7",
            b"0.00000095367431640625",
        )

        # When: the altered document is presented for admission
        # Then: canonical reserialization detects and rejects the spelling
        with pytest.raises(ConfigurationError, match="canonical"):
            _admit_with_observed_identity(noncanonical)


class WhenTypedConfigurationLeavesItsClosedDomain:
    def should_reject_when_primary_dtype_or_parameter_inventory_is_invalid(self) -> None:
        # Given: an invalid master dtype and dimensions that overflow the parameter inventory
        current = _TRAINING_BYTES
        wrong_master = _replace_once(
            current,
            b'"master_dtype":"fp32"',
            b'"master_dtype":"fp64"',
        )

        # When: admission and typed construction are attempted
        # Then: both closed-domain violations are rejected
        with pytest.raises(ConfigurationError, match="master_dtype"):
            _admit_with_observed_identity(wrong_master)

        muon_variant = _replace_once(
            _replace_once(
                current,
                b'"optimizer_epsilon":',
                b'"momentum":0.5,"optimizer_epsilon":',
            ),
            b'"optimizer_variant":"adamw32"',
            b'"optimizer_variant":"muon_hybrid32"',
        )
        with pytest.raises(ConfigurationError, match="optimizer_variant is outside the closed"):
            _admit_with_observed_identity(muon_variant)

        with pytest.raises(ConfigurationError, match="overflows"):
            ModelConfiguration(
                sys.maxsize if sys.maxsize < (1 << 31) else (1 << 31) - 1,
                (1 << 31) - 1,
                (1 << 31) - 1,
                100_000_000,
                (1 << 31) - 1,
                True,
                1.0e-6,
            )


class WhenCallerOwnedConfigurationBuffersAreMutated:
    def should_preserve_authenticated_bytes_when_inputs_and_results_change(self) -> None:
        # Given: an admitted configuration sourced from a caller-owned bytearray
        payload = bytearray(_TRAINING_BYTES)
        expected = bytes(payload)
        admitted = parse_configuration(
            payload,
            expected_byte_count=len(payload),
            expected_sha256=_TRAINING_SHA256,
        )

        # When: both the source and a returned serialization are mutated
        payload[0] = ord("[")
        first_result = bytearray(admitted.serialize())
        first_result[0] = ord("[")

        # Then: the admitted object still owns the authenticated bytes
        assert admitted.serialize() == expected


class WhenAParsedConfigurationIsValidated:
    def should_publish_a_fresh_record_when_authenticated_state_is_supplied(self) -> None:
        # Given: an authenticated parsed configuration retaining exact canonical bytes
        parsed = parse_configuration(
            _TRAINING_BYTES,
            expected_byte_count=len(_TRAINING_BYTES),
            expected_sha256=_TRAINING_SHA256,
        )

        # When: validation publishes a typed record through the exact facade operation
        first = validate_configuration(parsed)
        second = validate_configuration(parsed)

        # Then: both fresh records serialize to the authenticated source identity
        assert first == second
        assert first is not second
        assert serialize_configuration(first) == parsed.serialize()

    def should_refuse_when_the_value_did_not_come_from_public_parsing(self) -> None:
        # Given: an unrelated object without configuration admission authority

        # When: validation authenticates the exact parsed value type
        def validate() -> object:
            return validate_configuration(object())

        # Then: no partial typed record is published
        with pytest.raises(ConfigurationError, match="parse_configuration"):
            validate()
