"""Configuration facade surface, immutable-snapshot and numeric codec leaves."""

from __future__ import annotations

import math
from types import MappingProxyType
from typing import cast

import pytest

import kamerton_canonical.configuration as configuration_module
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
)
from kamerton_canonical.configuration import codec as codec_core


class WhenTheConfigurationFacadeIsImported:
    def should_export_only_the_registered_values_operations_and_support_behavior(self) -> None:
        # Given: the approved configuration split freezes the facade denominator
        # When: the exact declared public names are observed
        exported_names = tuple(configuration_module.__all__)
        # Then: callers receive only the declared public symbols without tuple aliases
        assert exported_names == (
            "CONFIGURATION_CONTRACT_ID",
            "MAXIMUM_OPTIMIZER_STATE_COMPATIBILITY_BYTE_COUNT",
            "MODEL_GRAPH_SEMANTICS_ID",
            "MODEL_SHA256_PROJECTION_NAME",
            "OPTIMIZER_STATE_COMPATIBILITY_PROJECTION_NAME",
            "AuthenticatedInitializationInput",
            "ConfigurationError",
            "ConfigurationRecord",
            "ExecutionConfiguration",
            "GraphParameterRole",
            "InitializationInputError",
            "InitializationRecordError",
            "LossIdentity",
            "ModelConfiguration",
            "ModelConfigurationError",
            "OptimizerConfiguration",
            "OptimizerConfigurationError",
            "OptimizerStateCompatibility",
            "OptimizerVariant",
            "OptimizerVariantPayload",
            "ParameterKind",
            "ParameterName",
            "ParameterShapeDescriptor",
            "ParameterShapePlan",
            "TensorShape",
            "WorkloadConfiguration",
            "WorkloadConfigurationError",
            "configuration_sha256",
            "decode_initialization_input",
            "derive_optimizer_state_compatibility",
            "first_optimizer_state_compatibility_difference",
            "initialization_input_bytes",
            "initialization_input_sha256",
            "model_identity_bytes",
            "model_sha256",
            "optimizer_state_compatibility_bytes",
            "optimizer_state_compatibility_document",
            "optimizer_state_compatibility_from_document",
            "optimizer_state_compatibility_sha256",
            "parse_configuration",
            "plan_parameter_shapes",
            "serialize_configuration",
            "validate_configuration",
        )
        assert not hasattr(configuration_module, "GraphConfiguration")
        assert not hasattr(configuration_module, "validate_parameter_shape_plan")


def _record() -> ConfigurationRecord:
    return ConfigurationRecord(
        contract_id=CONFIGURATION_CONTRACT_ID,
        model_configuration=ModelConfiguration(
            input_width=2,
            model_width=2,
            intermediate_width=3,
            block_count=1,
            output_width=2,
            output_bias=False,
            rms_epsilon=1e-6,
        ),
        workload_configuration=WorkloadConfiguration(
            batch_size=1,
            loss_identity="mean_squared_error",
        ),
        optimizer_configuration=OptimizerConfiguration(
            optimizer_variant="adamw32",
            learning_rate=0.01,
            beta_one=0.9,
            beta_two=0.95,
            optimizer_epsilon=1e-8,
            weight_decay=0.1,
            variant_payload=OptimizerVariantPayload(),
        ),
        execution_configuration=ExecutionConfiguration(
            engine_id="none",
            backend_id="none",
            provider_id="none",
            configuration_id="codec_leaf",
            target_id="none",
            device_id="none",
            master_dtype="fp32",
            compute_dtype="fp32",
            accumulation_dtype="fp64",
            storage_dtype="fp32",
            materialization_permission="none",
        ),
    )


class WhenParsedConfigurationSnapshotsCrossGenericValueOperations:
    def should_refuse_direct_construction_without_the_private_token(self) -> None:
        # Given: otherwise plausible snapshot fields without the codec-owned token
        # When: the private snapshot constructor authenticates provenance
        # Then: callers cannot construct a parsed value directly
        with pytest.raises(ConfigurationError, match="constructed only by parse_configuration"):
            codec_core._ParsedConfiguration(
                construction_token=object(),
                canonical_bytes=b"{}",
                expected_byte_count=2,
                expected_sha256=configuration_sha256(b"{}"),
            )

    @pytest.mark.parametrize(
        "hook",
        (
            pytest.param("reduce", id="reduce"),
            pytest.param("reduce_ex", id="reduce-ex"),
        ),
    )
    def should_refuse_a_direct_persistence_hook(self, hook: str) -> None:
        # Given: one legitimately parsed immutable configuration snapshot
        payload = serialize_configuration(_record())
        parsed = parse_configuration(
            payload,
            expected_byte_count=len(payload),
            expected_sha256=configuration_sha256(payload),
        )
        snapshot = cast(codec_core._ParsedConfiguration, parsed)

        # When: generic persistence asks for one reduction form
        # Then: authenticated bytes cannot be replaced by a pickle representation
        with pytest.raises(ConfigurationError, match="deliberately non-persisted"):
            if hook == "reduce":
                snapshot.__reduce__()
            else:
                snapshot.__reduce_ex__(5)


class WhenConfigurationJsonLeavesAreExercised:
    def should_freeze_nested_arrays_as_immutable_tuples(self) -> None:
        # Given: a parsed JSON array containing a nested object and array
        value = [1, {"nested": [2, 3]}]

        # When: recursive snapshot freezing runs
        frozen = codec_core._freeze_json(value)

        # Then: every mutable container becomes immutable
        assert type(frozen) is tuple
        assert frozen[0] == 1
        assert type(frozen[1]) is MappingProxyType
        assert type(frozen[1]["nested"]) is tuple

    def should_wrap_an_rfc8785_integer_domain_failure(self) -> None:
        # Given: an integer outside RFC 8785's supported canonicalization domain
        # When: canonical JSON encoding evaluates it
        # Then: the native codec error becomes the project configuration error
        with pytest.raises(ConfigurationError, match="cannot be represented as RFC 8785"):
            codec_core.canonical_bytes({"wide": 10**400})

    def should_assert_that_object_freezing_retains_an_object_root(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Given: canonical object bytes and a fault-injected freezer returning an array root
        payload = serialize_configuration(_record())
        monkeypatch.setattr(codec_core, "_freeze_json", lambda _value: ())

        # When: strict document parsing completes canonical and contract checks
        # Then: the internal object-root invariant fires
        with pytest.raises(AssertionError, match="must retain an object root"):
            codec_core._parse_document(payload)

    @pytest.mark.parametrize(
        ("value", "message"),
        (
            pytest.param(9_007_199_254_740_992, "unsafe JSON integer", id="unsafe-integer"),
            pytest.param("1.0", "exact JSON number", id="string"),
            pytest.param(float("nan"), "must be finite", id="nan"),
            pytest.param(float("inf"), "must be finite", id="infinity"),
        ),
    )
    def should_refuse_an_unsafe_foreign_or_nonfinite_json_number(
        self, value: object, message: str
    ) -> None:
        # Given: one value outside the exact finite JSON-number domain
        # When: numeric field decoding validates it
        # Then: unsafe or nonnumeric values cannot become model floats
        with pytest.raises(ConfigurationError, match=message):
            codec_core._json_float(value, "test_number")

    @pytest.mark.parametrize(
        ("value", "expected"),
        (
            pytest.param(1, 1.0, id="integer"),
            pytest.param(1.25, 1.25, id="binary64"),
        ),
    )
    def should_return_an_exact_finite_json_number(
        self, value: int | float, expected: float
    ) -> None:
        # Given: one exact finite JSON-number value
        # When: numeric field decoding validates it
        decoded = codec_core._json_float(value, "number")
        # Then: it becomes the expected finite binary64 value
        assert decoded == expected
        assert math.isfinite(decoded)


class WhenCanonicalSerializationReturnsAForbiddenEnvelope:
    @pytest.mark.parametrize(
        "payload",
        (
            pytest.param(b"\xef\xbb\xbf{}", id="byte-order-mark"),
            pytest.param(b"{}\n", id="trailing-newline"),
        ),
    )
    def should_refuse_the_complete_serialized_bytes(
        self, payload: bytes, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Given: a valid typed record and a fault-injected canonicalizer envelope
        monkeypatch.setattr(codec_core, "canonical_bytes", lambda _document: payload)

        # When: public serialization validates its complete output bytes
        # Then: BOM and newline envelopes are refused
        with pytest.raises(ConfigurationError, match="forbidden envelope"):
            serialize_configuration(_record())
