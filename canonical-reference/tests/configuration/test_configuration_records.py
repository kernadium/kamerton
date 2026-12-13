"""NAMESPACE-001 configuration facade known answers and strict refusals."""

import hashlib
import json
from collections.abc import Callable
from copy import deepcopy
from dataclasses import FrozenInstanceError, fields, replace
from typing import Any, cast

import pytest
import rfc8785

from kamerton_canonical.configuration import (
    CONFIGURATION_CONTRACT_ID,
    ConfigurationError,
    ConfigurationRecord,
    ExecutionConfiguration,
    ModelConfiguration,
    OptimizerConfiguration,
    OptimizerVariantPayload,
    WorkloadConfiguration,
    configuration_sha256,
    parse_configuration,
    serialize_configuration,
    validate_configuration,
)
from tests.noncanonical_json_cases import noncanonical_json_cases

_TRAINING_BYTES = 834
_TRAINING_SHA = "2a57f098542976304cef4febc2c941bb74475be48126605f6f49007622ea95e5"
_GRAPH_ONLY_BYTES = 562
_GRAPH_ONLY_SHA = "760e4aa329c0ac1bbb89d3cdb5a3faa2b4a1490a7cb32ca4bfeff7ac153733f6"


def _record() -> ConfigurationRecord:
    return ConfigurationRecord(
        contract_id=CONFIGURATION_CONTRACT_ID,
        model_configuration=ModelConfiguration(
            input_width=8,
            model_width=8,
            intermediate_width=11,
            block_count=2,
            output_width=7,
            output_bias=False,
            rms_epsilon=2.0**-20,
        ),
        workload_configuration=WorkloadConfiguration(
            batch_size=4,
            loss_identity="softmax_cross_entropy",
        ),
        optimizer_configuration=OptimizerConfiguration(
            optimizer_variant="adamw32",
            learning_rate=0.01,
            beta_one=0.9,
            beta_two=0.999,
            optimizer_epsilon=1.0e-8,
            weight_decay=0.1,
            variant_payload=OptimizerVariantPayload(),
        ),
        execution_configuration=ExecutionConfiguration(
            engine_id="none",
            backend_id="none",
            provider_id="none",
            configuration_id="case1a_bf16",
            target_id="none",
            device_id="none",
            master_dtype="fp32",
            compute_dtype="bf16",
            accumulation_dtype="fp64",
            storage_dtype="bf16",
            materialization_permission="none",
        ),
    )


def _payload() -> bytes:
    return serialize_configuration(_record())


def _graph_only_record() -> ConfigurationRecord:
    return replace(
        _record(),
        workload_configuration=None,
        optimizer_configuration=None,
    )


def _decode_current(payload: bytes) -> ConfigurationRecord:
    parsed = parse_configuration(
        payload,
        expected_byte_count=len(payload),
        expected_sha256=hashlib.sha256(payload).hexdigest(),
    )
    return validate_configuration(parsed)


def _mutated_payload(path: tuple[str, ...], value: object) -> bytes:
    document = cast(dict[str, Any], json.loads(_payload()))
    owner = document
    for field in path[:-1]:
        owner = cast(dict[str, Any], owner[field])
    owner[path[-1]] = value
    return rfc8785.dumps(document)


def _attempt_attribute_mutation(value: object, name: str, replacement: object) -> None:
    setattr(value, name, replacement)


class WhenCanonicalConfigurationBranchesAreSerialized:
    @pytest.mark.parametrize(
        ("record", "byte_count", "sha256"),
        (
            pytest.param(_record(), _TRAINING_BYTES, _TRAINING_SHA, id="training"),
            pytest.param(_graph_only_record(), _GRAPH_ONLY_BYTES, _GRAPH_ONLY_SHA, id="graph-only"),
        ),
    )
    def should_match_each_frozen_complete_record_identity(
        self,
        record: ConfigurationRecord,
        byte_count: int,
        sha256: str,
    ) -> None:
        # Given: one frozen complete configuration record and its settled identity
        # When: the exact typed record is serialized canonically
        payload = serialize_configuration(record)
        # Then: its bytes match the frozen count, digest, and framing
        assert len(payload) == byte_count
        assert configuration_sha256(payload) == sha256
        assert payload.startswith(b'{"contract_id":"kamerton:configuration:1.0"')
        assert payload.endswith(b"}") and not payload.endswith(b"\n")

    @pytest.mark.parametrize(
        "record",
        (
            pytest.param(_record(), id="training"),
            pytest.param(_graph_only_record(), id="graph-only"),
        ),
    )
    def should_roundtrip_each_exact_typed_branch(self, record: ConfigurationRecord) -> None:
        # Given: one exact typed configuration branch
        # When: its canonical bytes are parsed, validated, and decoded
        payload = serialize_configuration(record)
        parsed = parse_configuration(
            payload,
            expected_byte_count=len(payload),
            expected_sha256=configuration_sha256(payload),
        )
        decoded = validate_configuration(parsed)
        # Then: the typed value and branch-specific bytes round-trip exactly
        assert decoded == record
        assert serialize_configuration(decoded) == payload
        assert (b'"optimizer_variant"' in payload) is (record.optimizer_configuration is not None)


class WhenThePinnedRfc8785RouteIsFalsifiedIndependently:
    def should_match_the_rfc_8785_section_3_2_2_example(self) -> None:
        # Given: the pinned RFC 8785 section 3.2.2 example value
        value = {
            "numbers": [333333333.33333329, 1e30, 4.50, 2e-3, 1e-27],
            "string": '€$\x0f\nA\'B"\\"/',
            "literals": [None, True, False],
        }
        # When: the independent RFC 8785 implementation serializes it
        observed = rfc8785.dumps(cast(Any, value))
        # Then: the exact published canonical bytes are recovered
        assert observed == (
            b'{"literals":[null,true,false],"numbers":[333333333.3333333,1e+30,4.5,'
            b'0.002,1e-27],"string":"\xe2\x82\xac$\\u000f\\nA\'B\\"\\\\\\"/"}'
        )


class WhenAParsedConfigurationSnapshotIsRetained:
    def should_reauthenticate_immutable_bytes_until_validation(self) -> None:
        # Given: a parsed snapshot of one canonical configuration payload
        payload = _payload()
        parsed = parse_configuration(
            payload,
            expected_byte_count=len(payload),
            expected_sha256=configuration_sha256(payload),
        )
        # When: the retained snapshot and hostile exact-type forgeries are validated
        # Then: only complete immutable bytes remain admissible
        assert not isinstance(parsed, tuple)
        assert not hasattr(parsed, "_document")
        forged = object.__new__(type(parsed))
        with pytest.raises(ConfigurationError, match="incomplete forged"):
            validate_configuration(forged)
        with pytest.raises(AttributeError):
            _attempt_attribute_mutation(parsed, "_canonical_bytes", b"changed")
        assert validate_configuration(parsed) == _record()
        object.__setattr__(parsed, "_canonical_bytes", b"changed")
        with pytest.raises(ConfigurationError, match="byte count mismatch"):
            validate_configuration(parsed)


class WhenConfigurationBytesAreParsed:
    @pytest.mark.parametrize(
        ("path", "replacement"),
        (
            pytest.param(("contract_id",), "kamerton:configuration:1.1", id="version"),
            pytest.param(("workload_configuration", "batch_size"), True, id="boolean-dimension"),
            pytest.param(("workload_configuration", "loss_identity"), "absolute_error", id="loss"),
            pytest.param(
                ("optimizer_configuration", "variant_payload"),
                {"block_size": 256},
                id="payload",
            ),
            pytest.param(("optimizer_configuration", "optimizer_variant"), "adam", id="variant"),
            pytest.param(("execution_configuration", "engine_id"), "DotNet", id="identifier"),
            pytest.param(("execution_configuration", "execution_mode"), "debug", id="mode"),
            pytest.param(("execution_configuration", "master_dtype"), "bf16", id="master"),
            pytest.param(("execution_configuration", "compute_dtype"), "fp64", id="compute"),
            pytest.param(("execution_configuration", "storage_dtype"), "tf32", id="storage"),
            pytest.param(
                ("execution_configuration", "accumulation_dtype"), "bf16", id="accumulator"
            ),
        ),
    )
    def should_refuse_each_invalid_closed_field(
        self, path: tuple[str, ...], replacement: object
    ) -> None:
        # Given: one closed configuration field replaced by an invalid value
        payload = _mutated_payload(path, replacement)
        # When: the mutated canonical payload is decoded
        # Then: the closed-field violation is refused
        with pytest.raises(ConfigurationError):
            _decode_current(payload)

    @pytest.mark.parametrize(
        "location",
        ("top", "model", "workload", "optimizer", "execution"),
        ids=("top", "model", "workload", "optimizer", "execution"),
    )
    def should_refuse_unknown_or_missing_fields(self, location: str) -> None:
        # Given: one canonical configuration document
        document = cast(dict[str, Any], json.loads(_payload()))
        mutated = deepcopy(document)
        # When: an unknown field is added or a required field is removed
        if location == "top":
            mutated["unknown"] = 0
        elif location == "model":
            cast(dict[str, Any], mutated["model_configuration"])["unknown"] = 0
        elif location == "workload":
            cast(dict[str, Any], mutated["workload_configuration"])["unknown"] = 0
        elif location == "optimizer":
            del cast(dict[str, Any], mutated["optimizer_configuration"])["beta_one"]
        else:
            del cast(dict[str, Any], mutated["execution_configuration"])["provider_id"]
        payload = rfc8785.dumps(mutated)
        # Then: strict closed-record decoding refuses the mutation
        with pytest.raises(ConfigurationError, match=r"fields|unsupported"):
            _decode_current(payload)

    @pytest.mark.parametrize(
        "section",
        ("workload_configuration", "optimizer_configuration"),
        ids=("workload_configuration", "optimizer_configuration"),
    )
    def should_refuse_an_ambiguous_nullable_branch(self, section: str) -> None:
        # Given: a graph-only configuration whose nullable section is replaced by an empty object
        document = cast(dict[str, Any], json.loads(serialize_configuration(_graph_only_record())))
        document[section] = {}
        # When: its branch is decoded without any compatibility discriminator
        payload = rfc8785.dumps(document)
        # Then: only literal null or the exact current closed record is admitted
        with pytest.raises(ConfigurationError, match="fields"):
            _decode_current(payload)

    @noncanonical_json_cases(_payload())
    def should_refuse_noncanonical_or_non_strict_bytes(self, payload: bytes) -> None:
        # Given: the outer identity honestly binds malformed or noncanonical bytes
        # When: strict admission proceeds beyond that identity
        # Then: encoding, JSON, duplicate, nonfinite, and JCS rules all fail closed
        with pytest.raises(ConfigurationError):
            _decode_current(payload)

    def should_authenticate_outer_identity_before_parsing(self) -> None:
        # Given: a canonical payload and four invalid outer identity values
        payload = _payload()
        # When: parsing reaches count and digest metadata
        # Then: each invalid outer identity is refused before payload admission
        with pytest.raises(ConfigurationError, match="expected_byte_count"):
            parse_configuration(payload, expected_byte_count=True, expected_sha256="0" * 64)
        with pytest.raises(ConfigurationError, match="byte count mismatch"):
            parse_configuration(
                payload, expected_byte_count=len(payload) + 1, expected_sha256="0" * 64
            )
        with pytest.raises(ConfigurationError, match="expected_sha256"):
            parse_configuration(
                payload,
                expected_byte_count=len(payload),
                expected_sha256=configuration_sha256(payload).upper(),
            )
        with pytest.raises(ConfigurationError, match="SHA-256 mismatch"):
            parse_configuration(payload, expected_byte_count=len(payload), expected_sha256="0" * 64)

    def should_refuse_values_that_cannot_roundtrip_to_typed_scalars(self) -> None:
        # Given: canonical inputs violate object, branch, or materialized-fp32 identity
        nonobject = b"[]"
        optimizer_nonobject = _mutated_payload(("optimizer_configuration",), [])
        normalized_float = _mutated_payload(
            ("optimizer_configuration", "learning_rate"), 0.0100000001
        )
        # When: each authenticated JSON value is parsed and semantically materialized
        # Then: every representational ambiguity refuses before a typed record is returned
        for payload in (nonobject, optimizer_nonobject, normalized_float):
            with pytest.raises(ConfigurationError):
                _decode_current(payload)


class WhenTypedConfigurationValuesAreConstructed:
    def should_retain_the_protected_model_field_order_and_immutability(self) -> None:
        # Given: one canonical typed model configuration
        model = _record().model_configuration
        # When: its protected dataclass field order is inspected
        observed = tuple(field.name for field in fields(ModelConfiguration))
        # Then: protected order, slots, keyword-only construction, and immutability hold
        assert observed == (
            "input_width",
            "model_width",
            "intermediate_width",
            "block_count",
            "output_width",
            "output_bias",
            "rms_epsilon",
        )
        with pytest.raises(FrozenInstanceError):
            _attempt_attribute_mutation(model, "block_count", 9)
        positional_constructor = cast(Callable[..., object], ModelConfiguration)
        with pytest.raises(TypeError):
            positional_constructor(8, 8, 11, 2, 7, False, 1e-6)

    def should_refuse_foreign_record_components_and_support_values(self) -> None:
        # Given: each typed boundary is replaced with a lookalike
        record = _record()
        # When: construction or support behavior receives the foreign value
        # Then: exact values remain mandatory throughout the facade
        with pytest.raises(ConfigurationError, match="contract_id"):
            replace(record, contract_id=cast(Any, "kamerton:configuration:1.1"))
        with pytest.raises(ConfigurationError, match="model_configuration"):
            replace(record, model_configuration=cast(ModelConfiguration, object()))
        with pytest.raises(ConfigurationError, match="workload_configuration"):
            replace(record, workload_configuration=cast(WorkloadConfiguration, object()))
        with pytest.raises(ConfigurationError, match="optimizer_configuration"):
            replace(
                record,
                optimizer_configuration=cast(OptimizerConfiguration, object()),
            )
        with pytest.raises(ConfigurationError, match="execution_configuration"):
            replace(
                record,
                execution_configuration=cast(ExecutionConfiguration, object()),
            )
        with pytest.raises(ConfigurationError, match="registered ASCII"):
            replace(record.execution_configuration, configuration_id="case/escape")
        with pytest.raises(ConfigurationError, match="exact type"):
            serialize_configuration(cast(ConfigurationRecord, object()))
        with pytest.raises(ConfigurationError, match="exact bytes"):
            configuration_sha256(cast(bytes, bytearray()))
        with pytest.raises(ConfigurationError, match="payload must be exact bytes"):
            parse_configuration(
                cast(bytes, bytearray()),
                expected_byte_count=0,
                expected_sha256="0" * 64,
            )
        with pytest.raises(ConfigurationError, match="parse_configuration"):
            validate_configuration(object())


class WhenPythonImmutabilityIsBypassedHostilely:
    @pytest.mark.parametrize(
        ("owner", "field", "replacement", "message"),
        (
            pytest.param(
                "record", "contract_id", "kamerton:configuration:1.1", "contract_id", id="record"
            ),
            pytest.param("model", "block_count", 100_000_001, "block_count", id="model"),
            pytest.param("optimizer", "learning_rate", float("nan"), "finite", id="optimizer"),
            pytest.param("execution", "engine_id", "DotNet", "registered ASCII", id="execution"),
        ),
    )
    def should_revalidate_every_current_nested_value_before_serialization(
        self,
        owner: str,
        field: str,
        replacement: object,
        message: str,
    ) -> None:
        # Given: an exact frozen record or nested value is mutated through Python's escape hatch
        record = _record()
        target: object = {
            "record": record,
            "model": record.model_configuration,
            "optimizer": record.optimizer_configuration,
            "execution": record.execution_configuration,
        }[owner]
        assert target is not None
        object.__setattr__(target, field, replacement)
        # When: canonical serialization receives the hostile exact-type object
        # Then: pure revalidation refuses before reading it into output bytes
        with pytest.raises(ConfigurationError, match=message):
            serialize_configuration(record)

    def should_refuse_an_incomplete_forged_exact_record(self) -> None:
        # Given: object.__new__ creates the exact public type without running validation
        forged = object.__new__(ConfigurationRecord)
        # When: serialization revalidates the current complete record
        # Then: missing slots become a typed refusal rather than AttributeError or bytes
        with pytest.raises(ConfigurationError, match="incomplete forged"):
            serialize_configuration(forged)

    def should_defensively_snapshot_nested_values_at_record_composition(self) -> None:
        # Given: a caller retains a valid nested value used to compose a record
        source = _record()
        external_model = source.model_configuration
        record = ConfigurationRecord(
            contract_id=source.contract_id,
            model_configuration=external_model,
            workload_configuration=source.workload_configuration,
            optimizer_configuration=source.optimizer_configuration,
            execution_configuration=source.execution_configuration,
        )
        expected = serialize_configuration(record)
        # When: the caller mutates its original object after composition
        object.__setattr__(external_model, "block_count", 100_000_001)
        # Then: the record owns a separate validated snapshot and its bytes do not drift
        assert record.model_configuration is not external_model
        assert serialize_configuration(record) == expected
