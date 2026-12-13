"""Focused closed-record tests for semantic configuration validation."""

from __future__ import annotations

import struct
import unittest
from dataclasses import FrozenInstanceError, replace

from configuration.configuration_fixture_support import (
    _GRAPH_CASE,
    _TRAINING_CASE,
    _parsed,
    _retained,
)
from kamerton_iree.configuration import (
    CONFIGURATION_CONTRACT_ID,
    ConfigurationError,
    ConfigurationRecord,
    ExecutionConfiguration,
    OptimizerConfiguration,
    OptimizerVariantPayload,
    serialize_configuration,
    validate_configuration,
)
from kamerton_iree.engine.errors import EngineError, EngineErrorCode
from kamerton_iree.engine.execution_profiles import require_native_graph_profile


def _replace(payload: bytes, before: str, after: str) -> bytes:
    text = payload.decode()
    if text.count(before) != 1:
        raise AssertionError("configuration mutation target must occur exactly once")
    return text.replace(before, after).encode()


class TestConfigurationValidation(unittest.TestCase):
    def test_should_materialize_retained_branches_when_current_contract_is_used(self) -> None:
        # Given: both current retained configuration branches and their exact byte identities.
        graph_payload = _retained(_GRAPH_CASE)
        # When: both current branches pass the shared opaque parser/validator boundary.
        graph = validate_configuration(_parsed(graph_payload))
        training_payload = _retained(_TRAINING_CASE)
        training = validate_configuration(_parsed(training_payload))

        # Then: graph, execution, and optimizer values retain their exact closed identities.
        self.assertIs(type(graph), ConfigurationRecord)
        self.assertEqual(graph.contract_id, CONFIGURATION_CONTRACT_ID)
        self.assertIsNone(graph.optimizer_configuration)
        self.assertEqual(graph.model_configuration.model_width, 64)
        assert graph.workload_configuration is not None
        self.assertEqual(graph.workload_configuration.loss_identity, "mean_squared_error")
        self.assertFalse(hasattr(graph.model_configuration, "parameter_seed"))
        self.assertEqual(graph.execution_configuration.compute_dtype, "bf16")
        self.assertFalse(hasattr(graph.execution_configuration, "execution_mode"))
        self.assertEqual(serialize_configuration(graph), graph_payload)

        optimizer = training.optimizer_configuration
        self.assertEqual(training.model_configuration.block_count, 3)
        self.assertIs(type(optimizer), OptimizerConfiguration)
        assert optimizer is not None
        self.assertEqual(optimizer.optimizer_variant, "adamw32")
        self.assertIs(type(optimizer.variant_payload), OptimizerVariantPayload)
        self.assertEqual(struct.pack(">f", optimizer.learning_rate).hex(), "3c23d70a")
        self.assertEqual(
            training.execution_configuration.configuration_id,
            "scen001_adamw32_mse_biasless_fp32",
        )
        self.assertEqual(serialize_configuration(training), training_payload)

    def test_should_refuse_invalid_configuration_when_current_contract_is_used(self) -> None:
        # Given: independently authenticated canonical semantic mutations.
        graph = _retained(_GRAPH_CASE)
        training = _retained(_TRAINING_CASE)
        invalid_product = _replace(
            _replace(
                training,
                '"learning_rate":0.009999999776482582',
                '"learning_rate":2',
            ),
            '"weight_decay":0.10000000149011612',
            '"weight_decay":1',
        )
        cases = (
            _replace(graph, '"block_count":2', '"block_count":100000001'),
            _replace(graph, '"output_bias":true', '"output_bias":0'),
            _replace(graph, '"loss_identity":"mean_squared_error"', '"loss_identity":"other"'),
            _replace(
                graph,
                '"optimizer_configuration":null',
                '"optimizer_configuration":null,"optimizer_variant":"adamw32"',
            ),
            _replace(
                training,
                '"learning_rate":0.009999999776482582',
                '"learning_rate":0.0100000001',
            ),
            invalid_product,
            _replace(training, '"master_dtype":"fp32"', '"master_dtype":"fp64"'),
            _replace(training, '"accumulation_dtype":"fp64"', '"accumulation_dtype":"bf16"'),
            _replace(training, '"device_id":"none"', '"device_id":"nøne"'),
            _replace(
                training,
                '"model_configuration":{',
                '"model_configuration":{"parameter_seed":"123",',
            ),
        )

        # When: syntax-only parsing admits the authenticated candidate bytes.
        # Then: validation refuses each actual current schema/range/dtype violation.
        for payload in cases:
            with self.subTest(payload=payload[:100]), self.assertRaises(ConfigurationError):
                validate_configuration(_parsed(payload))

    def test_should_reauthenticate_opaque_input_when_current_records_are_immutable(self) -> None:
        # Given: one admitted record plus foreign and deliberately corrupted parser values.
        payload = _retained(_GRAPH_CASE)
        parsed = _parsed(payload)
        record = validate_configuration(parsed)

        # When: direct mutation and opaque-value substitution are attempted.
        # Then: all admitted layers remain slot-only/immutable and parser bytes reauthenticate.
        for value in (
            record,
            record.model_configuration,
            record.execution_configuration,
        ):
            self.assertFalse(hasattr(value, "__dict__"))
        with self.assertRaises(FrozenInstanceError):
            record.contract_id = "other"  # type: ignore[misc,assignment]  # negative control: frozen record assignment
        with self.assertRaises(ConfigurationError):
            validate_configuration(object())

        object.__setattr__(
            parsed,
            "_canonical_bytes",
            b"\x00" * len(payload),
        )
        with self.assertRaisesRegex(ConfigurationError, "SHA-256 mismatch"):
            validate_configuration(parsed)

    def test_should_refuse_invalid_direct_records_when_current_contract_is_used(self) -> None:
        # Given: adjacent invalid optimizer rate and execution dtype values.
        # When: direct strong-record construction sees those invalid values.
        # Then: both exact current record owners refuse.
        with self.assertRaises(ConfigurationError):
            OptimizerConfiguration(
                optimizer_variant="adamw32",
                learning_rate=-0.0,
                beta_one=0.9,
                beta_two=0.999,
                optimizer_epsilon=1.0e-8,
                weight_decay=0.1,
                variant_payload=OptimizerVariantPayload(),
            )
        with self.assertRaises(ConfigurationError):
            ExecutionConfiguration(
                engine_id="none",
                backend_id="none",
                provider_id="none",
                configuration_id="none",
                target_id="none",
                device_id="none",
                master_dtype="fp32",
                compute_dtype="fp64",
                accumulation_dtype="fp64",
                storage_dtype="fp32",
                materialization_permission="none",
            )

    def test_should_refuse_native_profile_when_fp16_metadata_is_codec_admissible(self) -> None:
        # Given: the original FP16 compute/storage caller values in current retained metadata.
        training = _retained(_TRAINING_CASE)
        cases = (
            _replace(training, '"compute_dtype":"fp32"', '"compute_dtype":"fp16"'),
            _replace(training, '"storage_dtype":"fp32"', '"storage_dtype":"fp16"'),
        )
        # When: the shared codec admits metadata and the engine checks its narrower native profile.
        for payload in cases:
            record = validate_configuration(_parsed(payload))
            self.assertIn(
                "fp16",
                (
                    record.execution_configuration.compute_dtype,
                    record.execution_configuration.storage_dtype,
                ),
            )
            candidate = replace(
                record,
                execution_configuration=replace(
                    record.execution_configuration, accumulation_dtype="fp32"
                ),
            )
            with self.assertRaises(EngineError) as caught:
                require_native_graph_profile(candidate.execution_configuration.compute_dtype)
                require_native_graph_profile(candidate.execution_configuration.storage_dtype)
            # Then: no native execution profile is admitted; no physical type-absence is claimed.
            self.assertIs(caught.exception.code, EngineErrorCode.UNSUPPORTED_EXECUTION_PROFILE)


if __name__ == "__main__":
    unittest.main()
