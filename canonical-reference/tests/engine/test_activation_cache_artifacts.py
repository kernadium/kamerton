"""Focused complete-snapshot checks for activation_cache_v1 TensorPack records."""

from dataclasses import replace
from typing import cast

import numpy as np
import pytest

from kamerton_canonical.configuration import ModelConfiguration, WorkloadConfiguration
from kamerton_canonical.data_type import NumericMode
from kamerton_canonical.engine import activation_cache as engine_cache_module
from kamerton_canonical.engine import parameter_specs
from kamerton_canonical.engine.inference import (
    CachedForwardRequest,
    ForwardNumericRequest,
    forward,
)
from kamerton_canonical.errors import CanonicalReferenceError
from kamerton_canonical.runner.artifacts import activation_cache_artifacts as cache_artifact_module
from kamerton_canonical.runner.artifacts.activation_cache_artifacts import (
    activation_cache_records,
    validate_activation_cache_records,
)
from kamerton_canonical.tensorpack import (
    TensorDType,
    TensorPackResourceBudget,
    TensorRecord,
    decode_tensorpack,
    encode_tensorpack,
    tensorpack_sha256,
)

_CONFIGURATION_SHA256 = "c" * 64


def _configuration() -> ModelConfiguration:
    return ModelConfiguration(
        input_width=2,
        model_width=2,
        intermediate_width=3,
        block_count=2,
        output_width=2,
        rms_epsilon=2.0**-20,
        output_bias=True,
    )


def _workload() -> WorkloadConfiguration:
    return WorkloadConfiguration(batch_size=2, loss_identity="mean_squared_error")


def _parameters(configuration: ModelConfiguration) -> dict[str, np.ndarray]:
    return {
        spec.name: (
            np.ones(spec.shape, dtype=np.float32)
            if spec.kind == "normalization_scale"
            else np.full(spec.shape, 0.125, dtype=np.float32)
        )
        for spec in parameter_specs(configuration)
    }


def _records(
    mode: NumericMode = "bf16",
) -> tuple[ModelConfiguration, tuple[TensorRecord, ...]]:
    configuration = _configuration()
    result = forward(
        configuration,
        _workload(),
        _parameters(configuration),
        np.asarray([[0.25, -0.5], [0.75, -1.0]], dtype=np.float32),
        CachedForwardRequest(
            "cache-batch",
            _CONFIGURATION_SHA256,
            ForwardNumericRequest(mode, True),
        ),
    )
    return configuration, activation_cache_records(
        configuration, _workload(), result.activation_record
    )


def _round_trip(records: tuple[TensorRecord, ...]) -> tuple[TensorRecord, ...]:
    payload = encode_tensorpack(records)
    return decode_tensorpack(
        payload,
        expected_sha256=tensorpack_sha256(payload),
        resource_budget=TensorPackResourceBudget(
            maximum_file_byte_count=len(payload),
            maximum_tensor_count=len(records),
            maximum_total_payload_byte_count=sum(len(record.payload) for record in records),
        ),
    )


class WhenActivationCacheArtifactsMaterialize:
    @pytest.mark.parametrize("mode", ("bf16", "fp32"), ids=("bf16", "fp32"))
    def should_preserve_complete_snapshot_inventory_when_authenticated(
        self, mode: NumericMode
    ) -> None:
        # Given: one traced cache in either generated numeric mode
        configuration, records = _records(mode)

        # When: its complete records cross TensorPack and domain validation
        decoded = _round_trip(records)
        metadata = {record.name: record for record in decoded}
        validate_activation_cache_records(
            configuration,
            _workload(),
            decoded,
            numeric_mode=mode,
            capture_numeric_trace=True,
            batch_identity="cache-batch",
            parameter_generation_id=metadata["metadata.parameter_generation_id"].payload.decode(),
            configuration_sha256=_CONFIGURATION_SHA256,
        )

        # Then: process-local authority is absent and physical store dtype matches the mode
        assert not any("authority" in record.name for record in decoded)
        assert not any(record.name.endswith(".silu_gate") for record in decoded)
        expected = TensorDType.BF16 if mode == "bf16" else TensorDType.FP32
        assert metadata["blocks.00000000.normalized"].dtype is expected
        assert (
            metadata["blocks.00000000.normalization.inverse_root_mean_square"].dtype
            is TensorDType.FP64
        )

    @pytest.mark.parametrize("mode", ("bf16", "fp32"), ids=("bf16", "fp32"))
    def should_match_engine_retained_cache_tensor_order_when_materialized(
        self, mode: NumericMode
    ) -> None:
        # Given: a multi-block forward activation record in either numeric mode
        configuration = _configuration()
        workload = _workload()
        result = forward(
            configuration,
            workload,
            _parameters(configuration),
            np.asarray([[0.25, -0.5], [0.75, -1.0]], dtype=np.float32),
            CachedForwardRequest(
                "cache-batch",
                _CONFIGURATION_SHA256,
                ForwardNumericRequest(mode, True),
            ),
        )
        record = result.activation_record

        # When: both engine retention and artifact snapshot builders enumerate cache tensors
        engine_entries = engine_cache_module._retained_cache_tensors(record)
        artifact_entries = cache_artifact_module._cache_tensors(record)
        records = activation_cache_records(configuration, workload, record)
        layout = cache_artifact_module._expected_tensor_layout(configuration, workload, mode)

        # Then: tensor names, order, layout order, and array identities match exactly
        engine_names = [name for name, _ in engine_entries]
        assert len(engine_names) == 2 + configuration.block_count * 8 + 4
        assert [name for name, _ in artifact_entries] == engine_names
        assert all(
            artifact_tensor is engine_tensor
            for (_, artifact_tensor), (_, engine_tensor) in zip(
                artifact_entries, engine_entries, strict=True
            )
        )
        assert [
            entry.name for entry in records if not entry.name.startswith("metadata.")
        ] == engine_names
        assert list(layout) == engine_names


class WhenActivationCacheArtifactsAreInvalid:
    def should_refuse_missing_unknown_or_mistyped_records_when_validated(self) -> None:
        # Given: one valid decoded snapshot
        configuration, records = _records()
        decoded = _round_trip(records)
        by_name = {record.name: record for record in decoded}
        generation = by_name["metadata.parameter_generation_id"].payload.decode()
        normalized = by_name["blocks.00000000.normalized"]
        mistyped = replace(
            normalized,
            dtype=TensorDType.FP32,
            payload=np.zeros(normalized.shape, dtype="<f4").tobytes(order="C"),
        )
        changed = tuple(
            mistyped if record.name == normalized.name else record for record in decoded
        )

        # When: inventory or physical dtype differs
        # Then: domain validation refuses after container authentication
        with pytest.raises(CanonicalReferenceError, match="inventory"):
            validate_activation_cache_records(
                configuration,
                _workload(),
                decoded[:-1],
                numeric_mode="bf16",
                capture_numeric_trace=True,
                batch_identity="cache-batch",
                parameter_generation_id=generation,
                configuration_sha256=_CONFIGURATION_SHA256,
            )
        with pytest.raises(CanonicalReferenceError, match="wrong dtype"):
            validate_activation_cache_records(
                configuration,
                _workload(),
                changed,
                numeric_mode="bf16",
                capture_numeric_trace=True,
                batch_identity="cache-batch",
                parameter_generation_id=generation,
                configuration_sha256=_CONFIGURATION_SHA256,
            )

    def should_refuse_metadata_substitution_when_validated(self) -> None:
        # Given: one valid snapshot and its expected parameter generation
        configuration, records = _records()
        decoded = _round_trip(records)
        generation = next(
            record.payload.decode()
            for record in decoded
            if record.name == "metadata.parameter_generation_id"
        )

        # When: batch or generation metadata is substituted
        # Then: neither can be consumed as the requested cache
        with pytest.raises(CanonicalReferenceError, match="batch_identity"):
            validate_activation_cache_records(
                configuration,
                _workload(),
                decoded,
                numeric_mode="bf16",
                capture_numeric_trace=True,
                batch_identity="other-batch",
                parameter_generation_id=generation,
                configuration_sha256=_CONFIGURATION_SHA256,
            )
        with pytest.raises(CanonicalReferenceError, match="parameter_generation_id"):
            validate_activation_cache_records(
                configuration,
                _workload(),
                decoded,
                numeric_mode="bf16",
                capture_numeric_trace=True,
                batch_identity="cache-batch",
                parameter_generation_id="0" * 64,
                configuration_sha256=_CONFIGURATION_SHA256,
            )

    def should_refuse_nonfinite_cache_payload_when_validated(self) -> None:
        # Given: an authenticated-shape bf16 cache record containing positive infinity
        configuration, records = _records()
        decoded = _round_trip(records)
        by_name = {record.name: record for record in decoded}
        generation = by_name["metadata.parameter_generation_id"].payload.decode()
        normalized = by_name["blocks.00000000.normalized"]
        codes = np.frombuffer(normalized.payload, dtype="<u2").copy()
        codes[0] = np.uint16(0x7F80)
        nonfinite = replace(normalized, payload=codes.tobytes(order="C"))
        changed = tuple(
            nonfinite if record.name == normalized.name else record for record in decoded
        )

        # When: domain validation checks the snapshot
        # Then: strict generation never admits a non-finite cache value
        with pytest.raises(CanonicalReferenceError, match="non-finite"):
            validate_activation_cache_records(
                configuration,
                _workload(),
                changed,
                numeric_mode="bf16",
                capture_numeric_trace=True,
                batch_identity="cache-batch",
                parameter_generation_id=generation,
                configuration_sha256=_CONFIGURATION_SHA256,
            )


class WhenActivationCacheValuesCannotBeEncoded:
    @pytest.mark.parametrize(
        "mutation",
        (
            pytest.param("empty-metadata", id="empty-metadata"),
            pytest.param("fp64-nonfinite", id="fp64-nonfinite"),
            pytest.param("wrong-float-dtype", id="wrong-float-dtype"),
            pytest.param("bf16-inexact", id="bf16-inexact"),
        ),
    )
    def should_refuse_before_tensor_record_construction(self, mutation: str) -> None:
        # Given: one metadata or numeric value outside the cache encoding domain
        # When: the activation-cache record encoder receives it
        # Then: it refuses rather than changing its physical representation
        with pytest.raises(CanonicalReferenceError):
            if mutation == "empty-metadata":
                cache_artifact_module._bytes_record("role", b"")
            elif mutation == "fp64-nonfinite":
                cache_artifact_module._float_record(
                    "role", np.array([np.inf], dtype=np.float64), "fp32"
                )
            elif mutation == "wrong-float-dtype":
                cache_artifact_module._float_record("role", np.array([1], dtype=np.int32), "fp32")
            else:
                cache_artifact_module._float_record(
                    "role", np.array([1.1], dtype=np.float32), "bf16"
                )


class WhenActivationCacheRecordEnvelopesDrift:
    @pytest.mark.parametrize(
        "mutation",
        (
            pytest.param("wrong-configuration", id="wrong-configuration-type"),
            pytest.param("wrong-records", id="wrong-records-type"),
            pytest.param("duplicate", id="duplicate-record"),
            pytest.param("missing-metadata", id="missing-metadata"),
            pytest.param("metadata-shape", id="metadata-shape"),
            pytest.param("generation", id="invalid-generation"),
            pytest.param("digest", id="invalid-cache-digest"),
            pytest.param("capture", id="trace-capture-disabled"),
        ),
    )
    def should_refuse_before_admitting_the_snapshot(self, mutation: str) -> None:
        # Given: one authenticated cache snapshot with one envelope invariant changed
        configuration, records = _records()
        decoded = _round_trip(records)
        by_name = {record.name: record for record in decoded}
        generation = by_name["metadata.parameter_generation_id"].payload.decode()
        if mutation == "wrong-configuration":
            configuration = cast(ModelConfiguration, object())
        elif mutation == "wrong-records":
            decoded = cast(tuple[TensorRecord, ...], [])
        elif mutation == "duplicate":
            decoded = (*decoded, decoded[0])
        elif mutation == "missing-metadata":
            decoded = tuple(
                record for record in decoded if record.name != "metadata.batch_identity"
            )
        elif mutation == "metadata-shape":
            target = by_name["metadata.batch_identity"]
            changed = replace(target, shape=(1, len(target.payload)))
            decoded = tuple(changed if record.name == target.name else record for record in decoded)
        elif mutation == "generation":
            generation = "invalid"
        elif mutation == "digest":
            target = by_name["metadata.cache_integrity_digest"]
            changed = replace(target, shape=(63,), payload=b"0" * 63)
            decoded = tuple(changed if record.name == target.name else record for record in decoded)
        else:
            target = by_name["metadata.capture_numeric_trace"]
            changed = replace(target, payload=b"\x00")
            decoded = tuple(changed if record.name == target.name else record for record in decoded)

        # When: the complete activation-cache domain validator checks the snapshot
        # Then: it rejects the changed envelope before downstream use
        with pytest.raises(CanonicalReferenceError):
            validate_activation_cache_records(
                configuration,
                _workload(),
                decoded,
                numeric_mode="bf16",
                capture_numeric_trace=True,
                batch_identity="cache-batch",
                parameter_generation_id=generation,
                configuration_sha256=_CONFIGURATION_SHA256,
            )
