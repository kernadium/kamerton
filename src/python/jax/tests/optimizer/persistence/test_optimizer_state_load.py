"""Given/When/Then contracts for python_jax authenticated optimizer-state loading."""

import struct
from collections import Counter
from dataclasses import replace
from typing import cast

import pytest
from kamerton_canonical.optimizer.state_persistence.state_artifact import PayloadIdentity
from kamerton_canonical.tensorpack import TensorDType
from kamerton_python_shared.optimizer.checkpoint.records import OptimizerStateArtifactPayloads

from kamerton_jax.configuration import OptimizerVariant
from kamerton_jax.optimizer import (
    BlockwiseQ8MomentState,
    OptimizerStateError,
    OptimizerStateErrorCode,
    create_state,
    load_state,
)
from kamerton_jax.optimizer.state import state_tensor_views
from optimizer.persistence.optimizer_persistence_test_support import (
    optimizer_artifact,
    replace_records,
)
from optimizer.persistence.optimizer_persistence_test_support import state_tensors as _state_tensors
from optimizer.state.optimizer_state_test_support import (
    FixedDeviceOperations,
    FixedParameterSource,
    tensor_bits,
)
from optimizer.state.optimizer_state_test_support import (
    checkpoint_configuration as _configuration,
)


class WhenOptimizerStateIsLoaded:
    @pytest.mark.parametrize(
        "variant",
        (
            pytest.param("adamw32", id="adamw32"),
            pytest.param(
                "hybrid_blockwise_adamw8bit",
                id="hybrid_blockwise_adamw8bit",
            ),
        ),
    )
    def should_publish_both_variants_when_the_complete_artifact_authenticates(
        self,
        variant: OptimizerVariant,
    ) -> None:
        # Given: canonical checkpoint bytes joined to one complete live parameter generation
        configuration = _configuration(variant)
        source = FixedParameterSource()
        fixture = optimizer_artifact(configuration, source.generation_id)
        device = FixedDeviceOperations()

        # When: load authenticates every member before private state upload and publication
        loaded = load_state(
            configuration,
            source,
            fixture.payloads,
            fixture.descriptor_identity,
            device,
        )

        # Then: exact bytes, generation, ledger, metadata, and fresh storage are preserved
        state = loaded.optimizer_state
        assert state.optimizer_variant == variant
        assert state.parameter_generation_id == source.generation_id
        assert state.cohort_ages.update_count == 7
        assert loaded.neuron_reset_generation_ledger == fixture.ledger
        records = {record.name: record for record in fixture.records}
        assert Counter(request.payload for request in device.upload_requests) == Counter(
            record.payload for record in fixture.records if record.dtype is not TensorDType.UINT64
        )
        assert len(device.upload_requests) == len(fixture.records) - 1
        parameter_identities = {view.descriptor.storage_identity for view in source.views}
        state_views = state_tensor_views(state)
        state_identities = {view.descriptor.storage_identity for view in state_views}
        assert len(state_identities) == len(state_views)
        assert parameter_identities.isdisjoint(state_identities)
        assert set(tensor_bits(state.cohort_ages.first_beta_product)) == {0x3F80_0000}
        assert records["optimizer_state.update_count"].payload == struct.pack("<Q", 7)
        if variant == "hybrid_blockwise_adamw8bit":
            first = state.parameter_states[0].first_moment
            assert type(first) is BlockwiseQ8MomentState
            assert set(tensor_bits(first.moment_code)) == {127}

    def should_preserve_terminal_uint64_metadata_without_jax_x64_conversion(self) -> None:
        # Given: an authenticated artifact with maximal host-owned receipt metadata
        configuration = _configuration("adamw32")
        source = FixedParameterSource()
        fixture = optimizer_artifact(
            configuration,
            source.generation_id,
            update_count=(1 << 64) - 1,
        )

        # When: load publishes the exact persisted state
        loaded = load_state(
            configuration,
            source,
            fixture.payloads,
            fixture.descriptor_identity,
            FixedDeviceOperations(),
        )

        # Then: OPT-AGE-001 host receipt metadata remains exact with default JAX x64 disabled
        assert loaded.optimizer_state.cohort_ages.update_count == (1 << 64) - 1


class WhenPersistedStateCannotBeAuthenticated:
    @pytest.mark.parametrize(
        "member",
        ("descriptor", "state", "ledger"),
        ids=("malformed_descriptor", "truncated_state", "truncated_ledger"),
    )
    def should_refuse_truncation_before_upload_when_the_same_artifact_can_retry(
        self,
        member: str,
    ) -> None:
        # Given: one truncated member still paired with the original authenticated descriptor
        configuration = _configuration("adamw32")
        source = FixedParameterSource()
        fixture = optimizer_artifact(configuration, source.generation_id)
        payloads = OptimizerStateArtifactPayloads(
            descriptor_bytes=(
                fixture.payloads.descriptor_bytes[:-1]
                if member == "descriptor"
                else fixture.payloads.descriptor_bytes
            ),
            state_tensorpack_bytes=(
                fixture.payloads.state_tensorpack_bytes[:-1]
                if member == "state"
                else fixture.payloads.state_tensorpack_bytes
            ),
            neuron_reset_generation_ledger_bytes=(
                fixture.payloads.neuron_reset_generation_ledger_bytes[:-1]
                if member == "ledger"
                else fixture.payloads.neuron_reset_generation_ledger_bytes
            ),
        )
        device = FixedDeviceOperations()

        # When: the complete artifact cannot authenticate
        with pytest.raises(OptimizerStateError) as captured:
            load_state(configuration, source, payloads, fixture.descriptor_identity, device)

        # Then: no upload occurs and the same source/artifact authority retries successfully
        assert captured.value.code is OptimizerStateErrorCode.INVALID_ARTIFACT
        assert device.upload_requests == []
        retried = load_state(
            configuration,
            source,
            fixture.payloads,
            fixture.descriptor_identity,
            FixedDeviceOperations(),
        )
        assert retried.optimizer_state.parameter_generation_id == source.generation_id

    @pytest.mark.parametrize(
        "mutation",
        (
            "missing_record",
            "foreign_record",
            "wrong_dtype",
            "nonfinite_first_moment",
            "negative_second_moment",
            "negative_zero_age",
            "out_of_range_age",
        ),
        ids=(
            "missing_inventory_record",
            "foreign_inventory_record",
            "wrong_record_dtype",
            "nonfinite_state_value",
            "negative_second_moment",
            "negative_zero_cohort_product",
            "out_of_range_cohort_product",
        ),
    )
    def should_refuse_semantic_corruption_when_outer_hashes_match(self, mutation: str) -> None:
        # Given: an attacker who recomputes every outer identity after a semantic mutation
        configuration = _configuration("adamw32")
        source = FixedParameterSource()
        fixture = optimizer_artifact(configuration, source.generation_id)
        records = list(fixture.records)
        if mutation == "missing_record":
            records.pop(0)
        elif mutation == "foreign_record":
            records[0] = replace(records[0], name="zz_foreign")
        else:
            suffix = {
                "wrong_dtype": ".first_moment",
                "nonfinite_first_moment": ".first_moment",
                "negative_second_moment": ".second_moment",
                "negative_zero_age": "first_beta_product",
                "out_of_range_age": "first_beta_product",
            }[mutation]
            index = next(
                index for index, record in enumerate(records) if record.name.endswith(suffix)
            )
            record = records[index]
            dtype = TensorDType.UINT32 if mutation == "wrong_dtype" else record.dtype
            bits = {
                "nonfinite_first_moment": 0x7F80_0000,
                "negative_second_moment": 0xBF80_0000,
                "negative_zero_age": 0x8000_0000,
                "out_of_range_age": 0x4000_0000,
            }.get(mutation)
            payload = (
                record.payload if bits is None else struct.pack("<I", bits) + record.payload[4:]
            )
            records[index] = replace(record, dtype=dtype, payload=payload)
        changed = replace_records(fixture, tuple(records))
        device = FixedDeviceOperations()

        # When: complete shared semantic validation runs before device work
        with pytest.raises(OptimizerStateError) as captured:
            load_state(
                configuration,
                source,
                changed.payloads,
                changed.descriptor_identity,
                device,
            )

        # Then: exact inventory and value laws refuse without any partial upload
        assert captured.value.code is OptimizerStateErrorCode.INVALID_ARTIFACT
        assert device.upload_requests == []

    def should_refuse_a_foreign_parameter_generation_before_upload(self) -> None:
        # Given: valid persisted bytes paired with a different authenticated live generation
        configuration = _configuration("adamw32")
        fixture = optimizer_artifact(configuration, "17" * 32)
        device = FixedDeviceOperations()

        # When: the descriptor is joined to the foreign live generation
        with pytest.raises(OptimizerStateError) as captured:
            load_state(
                configuration,
                FixedParameterSource(generation_id="42" * 32),
                fixture.payloads,
                fixture.descriptor_identity,
                device,
            )

        # Then: no state allocation begins
        assert captured.value.code is OptimizerStateErrorCode.INVALID_ARTIFACT
        assert device.upload_requests == []

    def should_preserve_prior_state_and_allow_retry_when_a_late_upload_fails(self) -> None:
        # Given: a reusable live state and an injected third-upload failure
        configuration = _configuration("adamw32")
        source = FixedParameterSource()
        prior = create_state(configuration, source, FixedDeviceOperations())
        before = tuple(tensor_bits(tensor) for tensor in _state_tensors(prior))
        fixture = optimizer_artifact(configuration, source.generation_id)
        failing = FixedDeviceOperations(fail_on_upload=3)

        # When: one later private upload cannot complete
        with pytest.raises(OptimizerStateError) as captured:
            load_state(
                configuration,
                source,
                fixture.payloads,
                fixture.descriptor_identity,
                failing,
            )

        # Then: prior authority remains unchanged and a clean retry publishes once
        assert captured.value.code is OptimizerStateErrorCode.DEVICE_OPERATION_FAILED
        assert len(failing.upload_requests) == 3
        assert tuple(tensor_bits(tensor) for tensor in _state_tensors(prior)) == before
        retried = load_state(
            configuration,
            source,
            fixture.payloads,
            fixture.descriptor_identity,
            FixedDeviceOperations(),
        )
        assert retried.optimizer_state.cohort_ages.update_count == 7

    def should_refuse_aliasing_upload_storage(self) -> None:
        # Given: an adapter that returns a live parameter allocation for the first state upload
        configuration = _configuration("adamw32")
        source = FixedParameterSource()
        fixture = optimizer_artifact(configuration, source.generation_id)
        device = FixedDeviceOperations(alias_upload_on=1)

        # When: the aliased receipt attempts to cross the publication boundary
        with pytest.raises(OptimizerStateError) as captured:
            load_state(
                configuration,
                source,
                fixture.payloads,
                fixture.descriptor_identity,
                device,
            )

        # Then: the complete candidate is refused
        assert captured.value.code is OptimizerStateErrorCode.DEVICE_RECEIPT_MISMATCH

    def should_refuse_foreign_outer_types_before_observing_live_sources(self) -> None:
        # Given: foreign objects posing as the closed shared artifact carriers
        configuration = _configuration("adamw32")
        source = FixedParameterSource()
        device = FixedDeviceOperations()

        # When: either foreign value crosses the public load boundary
        with pytest.raises(OptimizerStateError) as payload_error:
            load_state(
                configuration,
                source,
                cast(OptimizerStateArtifactPayloads, object()),
                PayloadIdentity(byte_count=1, sha256="00" * 32),
                device,
            )

        # Then: exact-type authentication precedes parameter or device observation
        assert payload_error.value.code is OptimizerStateErrorCode.INVALID_ARTIFACT
        assert source.calls == 0
        assert device.upload_requests == []
