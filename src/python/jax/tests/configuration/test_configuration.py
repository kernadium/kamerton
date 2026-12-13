"""Given/When/Then coverage for python_jax's shared configuration admission."""

from __future__ import annotations

import hashlib
from typing import cast

import pytest
from kamerton_canonical.configuration import ConfigurationError as SharedConfigurationError
from kamerton_canonical.configuration import ConfigurationRecord as SharedConfigurationRecord
from kamerton_canonical.configuration import parse_configuration as shared_parse_configuration
from kamerton_canonical.configuration import (
    serialize_configuration as shared_serialize_configuration,
)
from kamerton_canonical.configuration import (
    validate_configuration as shared_validate_configuration,
)

from kamerton_jax import configuration
from kamerton_jax.configuration import (
    ConfigurationError,
    ConfigurationRecord,
    parse_configuration,
    serialize_configuration,
    validate_configuration,
)

_GRAPH_ONLY_CONFIGURATION = (
    b'{"contract_id":"kamerton:configuration:1.0","execution_configuration":'
    b'{"accumulation_dtype":"fp64","backend_id":"none","compute_dtype":"bf16",'
    b'"configuration_id":"case1a_bf16","device_id":"none","engine_id":"none",'
    b'"master_dtype":"fp32","materialization_permission":"none",'
    b'"provider_id":"none","storage_dtype":"bf16","target_id":"none"},'
    b'"model_configuration":{"block_count":2,"input_width":8,'
    b'"intermediate_width":11,"model_width":8,'
    b'"output_bias":false,"output_width":7,'
    b'"rms_epsilon":9.5367431640625e-7},"optimizer_configuration":null,'
    b'"workload_configuration":{"batch_size":4,"loss_identity":"softmax_cross_entropy"}}'
)
_GRAPH_ONLY_BYTE_COUNT = 614
_GRAPH_ONLY_SHA256 = "caa1fe6dac4256bbc668082aaace6d1c8a38cba5ca9ae79ebe93d088ff90a7ec"


def _sha256(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _attempt_attribute_mutation(value: object, name: str, replacement: object) -> None:
    setattr(value, name, replacement)


def _parse(payload: bytes = _GRAPH_ONLY_CONFIGURATION) -> object:
    return parse_configuration(
        payload,
        expected_byte_count=len(payload),
        expected_sha256=_sha256(payload),
    )


class WhenTheConfigurationFacadeIsObserved:
    def should_expose_only_the_shared_operations_when_the_facade_is_imported(self) -> None:
        # Given: the first two config operations and their value and refusal types
        expected_names = (
            "ConfigurationError",
            "ConfigurationRecord",
            "ModelConfiguration",
            "ModelConfigurationError",
            "OptimizerConfiguration",
            "OptimizerVariant",
            "ParameterShapeDescriptor",
            "ParameterShapePlan",
            "TensorShape",
            "WorkloadConfiguration",
            "parse_configuration",
            "plan_parameter_shapes",
            "serialize_configuration",
            "validate_configuration",
        )

        # When: python_jax's public configuration facade is inspected
        observed_names = tuple(configuration.__all__)

        # Then: it aliases the shared leaves and introduces no engine-local codec logic
        assert observed_names == expected_names
        assert parse_configuration is shared_parse_configuration
        assert serialize_configuration is shared_serialize_configuration
        assert validate_configuration is shared_validate_configuration
        assert ConfigurationRecord is SharedConfigurationRecord
        assert ConfigurationError is SharedConfigurationError


class WhenConfigurationBytesAreParsed:
    def should_return_an_opaque_immutable_snapshot_when_the_exact_identity_matches(self) -> None:
        # Given: one frozen complete graph-only configuration and its exact outer identity
        assert len(_GRAPH_ONLY_CONFIGURATION) == _GRAPH_ONLY_BYTE_COUNT
        assert _sha256(_GRAPH_ONLY_CONFIGURATION) == _GRAPH_ONLY_SHA256

        # When: python_jax authenticates and parses the bytes through the shared Python-family leaf
        parsed = parse_configuration(
            _GRAPH_ONLY_CONFIGURATION,
            expected_byte_count=_GRAPH_ONLY_BYTE_COUNT,
            expected_sha256=_GRAPH_ONLY_SHA256,
        )

        # Then: only a distinct opaque immutable snapshot is published
        second = parse_configuration(
            _GRAPH_ONLY_CONFIGURATION,
            expected_byte_count=_GRAPH_ONLY_BYTE_COUNT,
            expected_sha256=_GRAPH_ONLY_SHA256,
        )
        assert parsed is not second
        assert not isinstance(parsed, (bytes, bytearray, dict, tuple))
        with pytest.raises(AttributeError, match="immutable"):
            _attempt_attribute_mutation(parsed, "_canonical_bytes", b"changed")

    @pytest.mark.parametrize(
        ("expected_byte_count", "expected_sha256", "message"),
        (
            pytest.param(True, _GRAPH_ONLY_SHA256, "expected_byte_count", id="boolean_count"),
            pytest.param(
                _GRAPH_ONLY_BYTE_COUNT + 1,
                _GRAPH_ONLY_SHA256,
                "byte count mismatch",
                id="wrong_count",
            ),
            pytest.param(
                _GRAPH_ONLY_BYTE_COUNT,
                _GRAPH_ONLY_SHA256.upper(),
                "expected_sha256",
                id="uppercase_sha256",
            ),
            pytest.param(
                _GRAPH_ONLY_BYTE_COUNT,
                "0" * 64,
                "SHA-256 mismatch",
                id="wrong_sha256",
            ),
        ),
    )
    def should_refuse_with_the_shared_type_when_outer_identity_is_invalid(
        self,
        expected_byte_count: object,
        expected_sha256: str,
        message: str,
    ) -> None:
        # Given: canonical bytes paired with invalid outer identity metadata

        # When: python_jax authenticates the envelope before parsing any document fields
        with pytest.raises(ConfigurationError, match=message) as captured:
            parse_configuration(
                _GRAPH_ONLY_CONFIGURATION,
                expected_byte_count=cast(int, expected_byte_count),
                expected_sha256=expected_sha256,
            )

        # Then: no partial snapshot or engine-local refusal is published
        assert type(captured.value) is SharedConfigurationError

    @pytest.mark.parametrize(
        ("payload", "message"),
        (
            pytest.param(
                b' {"contract_id":"kamerton:configuration:1.0"}',
                "canonical RFC 8785 JSON",
                id="leading_space",
            ),
            pytest.param(
                b'{"contract_id":"kamerton:configuration:1.1"}',
                "contract_id is unsupported",
                id="unsupported_contract",
            ),
            pytest.param(
                b'{"contract_id":"kamerton:configuration:1.0",'
                b'"contract_id":"kamerton:configuration:1.0"}',
                "duplicate configuration field",
                id="duplicate_field",
            ),
            pytest.param(b"\xef\xbb\xbf{}", "UTF-8 BOM", id="byte_order_mark"),
            pytest.param(b"\xff", "strict UTF-8 JSON", id="invalid_utf8"),
        ),
    )
    def should_refuse_with_the_shared_type_when_payload_bytes_are_not_admissible(
        self,
        payload: bytes,
        message: str,
    ) -> None:
        # Given: malformed, noncanonical, or unsupported bytes with an honest outer identity

        # When: python_jax delegates strict parsing to the shared Python-family leaf
        with pytest.raises(ConfigurationError, match=message) as captured:
            parse_configuration(
                payload,
                expected_byte_count=len(payload),
                expected_sha256=_sha256(payload),
            )

        # Then: no partial snapshot or engine-local refusal is published
        assert type(captured.value) is SharedConfigurationError

    def should_refuse_with_the_shared_type_when_payload_is_not_exact_bytes(self) -> None:
        # Given: a mutable bytearray carrying otherwise canonical configuration bytes
        payload = bytearray(_GRAPH_ONLY_CONFIGURATION)

        # When: python_jax authenticates the payload type before reading any bytes
        with pytest.raises(ConfigurationError, match="payload must be exact bytes") as captured:
            parse_configuration(
                cast(bytes, payload),
                expected_byte_count=len(payload),
                expected_sha256=_GRAPH_ONLY_SHA256,
            )

        # Then: no mutable source or engine-local refusal is retained
        assert type(captured.value) is SharedConfigurationError


class WhenAParsedConfigurationIsValidated:
    def should_publish_a_fresh_exact_record_when_the_authenticated_snapshot_is_valid(self) -> None:
        # Given: two independently parsed snapshots of the same complete graph-only bytes
        first_parsed = _parse()
        second_parsed = _parse()

        # When: python_jax materializes both through the shared Python-family validator
        first_record = validate_configuration(first_parsed)
        second_record = validate_configuration(second_parsed)

        # Then: each result is a fresh immutable record carrying every exact typed value
        assert type(first_record) is SharedConfigurationRecord
        assert first_record == second_record
        assert first_record is not second_record
        assert first_record.contract_id == "kamerton:configuration:1.0"
        assert first_record.optimizer_configuration is None
        assert (
            first_record.model_configuration.input_width,
            first_record.model_configuration.model_width,
            first_record.model_configuration.intermediate_width,
            first_record.model_configuration.block_count,
            first_record.model_configuration.output_width,
            first_record.model_configuration.output_bias,
            first_record.model_configuration.rms_epsilon,
        ) == (8, 8, 11, 2, 7, False, 2.0**-20)
        workload = first_record.workload_configuration
        assert workload is not None
        assert (workload.loss_identity, workload.batch_size) == ("softmax_cross_entropy", 4)
        with pytest.raises(AttributeError):
            _attempt_attribute_mutation(first_record, "contract_id", "changed")

    @pytest.mark.parametrize(
        ("field_bytes", "replacement_bytes", "message"),
        (
            pytest.param(
                b'"master_dtype":"fp32"',
                b'"master_dtype":"bf16"',
                "master_dtype must be fp32",
                id="non_fp32_master",
            ),
            pytest.param(
                b'"master_dtype":"fp32"',
                b'"extra_mode_key":"unknown_mode_a","master_dtype":"fp32"',
                "execution_configuration fields are incomplete or unknown",
                id="unknown_mode_key",
            ),
            pytest.param(
                b'"batch_size":4',
                b'"batch_size":true',
                "batch_size must be an integer",
                id="boolean_batch_size",
            ),
        ),
    )
    def should_refuse_with_the_shared_type_when_typed_semantics_are_invalid(
        self,
        field_bytes: bytes,
        replacement_bytes: bytes,
        message: str,
    ) -> None:
        # Given: authenticated canonical bytes with one invalid closed semantic value
        payload = _GRAPH_ONLY_CONFIGURATION.replace(field_bytes, replacement_bytes)
        parsed = _parse(payload)

        # When: python_jax validates the parsed snapshot into typed configuration values
        with pytest.raises(ConfigurationError, match=message) as captured:
            validate_configuration(parsed)

        # Then: no partial record or engine-local refusal is published
        assert isinstance(captured.value, SharedConfigurationError)

    @pytest.mark.parametrize(
        ("invalid_kind", "message"),
        (
            pytest.param("foreign_object", "must come from parse_configuration", id="foreign"),
            pytest.param("incomplete_document", "fields are incomplete", id="incomplete"),
            pytest.param("forged_snapshot", "incomplete forged state", id="forged"),
            pytest.param("tampered_snapshot", "byte count mismatch", id="tampered"),
        ),
    )
    def should_refuse_with_the_shared_type_when_snapshot_authority_is_invalid(
        self,
        invalid_kind: str,
        message: str,
    ) -> None:
        # Given: an unparsed, incomplete, forged, or hostilely mutated snapshot
        if invalid_kind == "foreign_object":
            candidate = object()
        elif invalid_kind == "incomplete_document":
            candidate = _parse(b'{"contract_id":"kamerton:configuration:1.0"}')
        else:
            legitimate = _parse()
            candidate = (
                object.__new__(type(legitimate))
                if invalid_kind == "forged_snapshot"
                else legitimate
            )
            if invalid_kind == "tampered_snapshot":
                object.__setattr__(candidate, "_canonical_bytes", b"changed")

        # When: python_jax authenticates authority before publishing a typed record
        with pytest.raises(ConfigurationError, match=message) as captured:
            validate_configuration(candidate)

        # Then: no partial record or engine-local refusal is published
        assert type(captured.value) is SharedConfigurationError


class WhenAConfigurationRecordIsSerialized:
    def should_publish_fresh_canonical_bytes_when_an_exact_record_is_supplied(self) -> None:
        # Given: one fully validated immutable graph-only configuration record
        record = validate_configuration(_parse())

        # When: python_jax serializes the same record twice through the shared Python-family leaf
        first_payload = serialize_configuration(record)
        second_payload = serialize_configuration(record)

        # Then: both fresh immutable results reproduce the exact authenticated source bytes
        assert first_payload == second_payload == _GRAPH_ONLY_CONFIGURATION
        assert first_payload is not second_payload
        assert len(first_payload) == _GRAPH_ONLY_BYTE_COUNT
        assert _sha256(first_payload) == _GRAPH_ONLY_SHA256
        assert not first_payload.startswith(b"\xef\xbb\xbf")
        assert not first_payload.endswith(b"\n")

    @pytest.mark.parametrize(
        ("invalid_kind", "message"),
        (
            pytest.param("foreign_object", "exact type", id="foreign"),
            pytest.param("forged_record", "incomplete forged", id="forged"),
            pytest.param("tampered_contract", "contract_id", id="contract"),
            pytest.param("tampered_workload", "batch_size must be an integer", id="workload"),
        ),
    )
    def should_refuse_with_the_shared_type_when_record_authority_is_invalid(
        self,
        invalid_kind: str,
        message: str,
    ) -> None:
        # Given: a foreign, forged, or hostilely mutated configuration record
        if invalid_kind == "foreign_object":
            candidate = cast(ConfigurationRecord, object())
        elif invalid_kind == "forged_record":
            candidate = object.__new__(ConfigurationRecord)
        else:
            candidate = validate_configuration(_parse())
            if invalid_kind == "tampered_contract":
                object.__setattr__(candidate, "contract_id", "kamerton:configuration:1.1")
            else:
                object.__setattr__(candidate.workload_configuration, "batch_size", True)

        # When: python_jax revalidates every current value before creating output bytes
        with pytest.raises(ConfigurationError, match=message) as captured:
            serialize_configuration(candidate)

        # Then: no partial bytes or engine-local refusal is published
        assert isinstance(captured.value, SharedConfigurationError)
