"""Given/When/Then contract tests for python_triton optimizer-state persistence."""

import struct
from dataclasses import replace
from typing import Never

import pytest
from kamerton_canonical.optimizer.state_persistence.state_artifact import (
    PayloadIdentity,
    decode_optimizer_state_artifact,
)

from kamerton_triton.configuration import OptimizerVariant
from kamerton_triton.data_type import ElementDataType
from kamerton_triton.optimizer import (
    OptimizerStateAndLedger,
    OptimizerStateArtifactPayloads,
    OptimizerStateError,
    OptimizerStateErrorCode,
    create_state,
    dump_state,
    load_state,
)
from kamerton_triton.optimizer.errors import OptimizerDeviceOperationError
from kamerton_triton.optimizer.ports import UploadStateViewRequest
from kamerton_triton.tensorpack import TensorRecord
from tests.optimizer.persistence.optimizer_persistence_test_support import (
    _configuration,
    _dump,
    decoded_records,
    ledger_for,
    replace_state_records,
    state_bits,
    state_storage_identities,
)
from tests.optimizer.state.optimizer_state_test_support import (
    FixedDeviceOperations,
    FixedParameterSource,
)


class WhenOptimizerStateIsPersisted:
    @pytest.mark.parametrize(
        ("failure_type", "is_transfer_refusal"),
        (
            pytest.param(AttributeError, True, id="attribute-error-is-transfer-failure"),
            pytest.param(MemoryError, True, id="memory-error-is-transfer-failure"),
            pytest.param(OptimizerDeviceOperationError, True, id="native-transfer-failure"),
            pytest.param(RuntimeError, True, id="runtime-error-is-transfer-failure"),
            pytest.param(TypeError, False, id="type-error-remains-unhandled"),
            pytest.param(ValueError, False, id="value-error-remains-unhandled"),
        ),
    )
    def should_preserve_the_native_checkpoint_upload_exception_boundary(
        self,
        failure_type: type[Exception],
        is_transfer_refusal: bool,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        # Given: a genuine complete fixture artifact and a failing native upload port.
        configuration, source, _device, _state, persisted = _dump(OptimizerVariant.ADAMW32)
        failing = FixedDeviceOperations()
        original_failure = failure_type("injected native checkpoint upload failure")

        def fail_upload(_self: FixedDeviceOperations, _request: UploadStateViewRequest) -> Never:
            raise original_failure

        monkeypatch.setattr(FixedDeviceOperations, "upload_authenticated_state_view", fail_upload)
        expected_type = OptimizerStateError if is_transfer_refusal else failure_type
        # When: the real checkpoint load invokes its engine-owned upload boundary.
        with pytest.raises(expected_type) as captured:
            load_state(
                configuration, source, persisted.payloads, persisted.descriptor_identity, failing
            )
        # Then: only the original four error categories become typed transfer refusals.
        if is_transfer_refusal:
            assert type(captured.value) is OptimizerStateError
            assert captured.value.code is OptimizerStateErrorCode.DEVICE_OPERATION_FAILED
            assert captured.value.__cause__ is original_failure
            assert str(captured.value).startswith("optimizer checkpoint upload failed for ")
        else:
            assert captured.value is original_failure

    @pytest.mark.parametrize(
        "variant",
        (
            pytest.param(OptimizerVariant.ADAMW32, id="adamw32"),
            pytest.param(
                OptimizerVariant.HYBRID_BLOCKWISE_ADAMW8BIT,
                id="hybrid_blockwise_adamw8bit",
            ),
        ),
    )
    def should_round_trip_both_mandatory_variants_when_artifacts_authenticate(
        self,
        variant: OptimizerVariant,
    ) -> None:
        # Given: complete device state and reset ledger for one mandatory variant
        configuration, source, device, original, persisted = _dump(variant)
        original_bits = state_bits(original)

        # When: the exact three-member artifact is loaded and dumped again
        loaded = load_state(
            configuration,
            source,
            persisted.payloads,
            persisted.descriptor_identity,
            device,
        )
        redumped = dump_state(configuration, source, loaded, device)

        # Then: generation, storage bytes, ledger, and canonical artifact identities are stable
        assert loaded.optimizer_state.optimizer_variant is variant
        assert loaded.optimizer_state.parameter_generation_id == original.parameter_generation_id
        assert loaded.optimizer_state.cohort_ages.update_count == 1
        assert loaded.neuron_reset_generation_ledger == ledger_for(configuration)
        assert state_bits(loaded.optimizer_state) == original_bits
        assert redumped == persisted
        assert state_storage_identities(original).isdisjoint(
            state_storage_identities(loaded.optimizer_state)
        )

    def should_preserve_terminal_uint64_receipt_when_state_is_dumped_and_loaded(self) -> None:
        # Given: valid state whose successful-apply receipt has reached uint64 maximum
        configuration = _configuration(OptimizerVariant.ADAMW32)
        source = FixedParameterSource()
        device = FixedDeviceOperations()
        state = create_state(configuration, source, device)
        terminal = replace(
            state,
            cohort_ages=replace(state.cohort_ages, update_count=(1 << 64) - 1),
        )

        # When: persistence materializes and reloads the complete state
        persisted = dump_state(
            configuration,
            source,
            OptimizerStateAndLedger(
                optimizer_state=terminal,
                neuron_reset_generation_ledger=ledger_for(configuration),
            ),
            device,
        )
        loaded = load_state(
            configuration,
            source,
            persisted.payloads,
            persisted.descriptor_identity,
            device,
        )

        # Then: rank-zero uint64 metadata is exact and dump/load never advances it
        record = next(
            record
            for record in decoded_records(persisted)
            if record.name == "optimizer_state.update_count"
        )
        assert record.shape == ()
        assert record.payload == b"\xff" * 8
        assert loaded.optimizer_state.cohort_ages.update_count == (1 << 64) - 1

    def should_keep_parameter_generation_distinct_when_artifact_is_dumped(self) -> None:
        # Given: a generation identity deliberately distinct from the initialization event identity
        configuration, _source, _device, _state, persisted = _dump(OptimizerVariant.ADAMW32)

        # When: the exact outer descriptor is authenticated
        descriptor = decode_optimizer_state_artifact(
            persisted.payloads.descriptor_bytes,
            expected_byte_count=persisted.descriptor_identity.byte_count,
            expected_sha256=persisted.descriptor_identity.sha256,
        )

        # Then: it preserves the live generation without substituting any content/member digest
        assert descriptor.parameter_generation_id == _state.parameter_generation_id
        assert descriptor.parameter_generation_id != persisted.descriptor_identity.sha256
        assert (
            descriptor.parameter_generation_id
            != ledger_for(configuration).initialization_event_identity_sha256
        )


class WhenPersistedStateCannotBeAuthenticated:
    @pytest.mark.parametrize("member", ("state", "ledger"), ids=("state", "ledger"))
    def should_refuse_truncation_before_upload_when_source_is_restored(
        self,
        member: str,
    ) -> None:
        # Given: a valid artifact and an otherwise reusable live state generation
        configuration, source, _device, state, persisted = _dump(OptimizerVariant.ADAMW32)
        before = state_bits(state)
        failing = FixedDeviceOperations()
        truncated = OptimizerStateArtifactPayloads(
            descriptor_bytes=persisted.payloads.descriptor_bytes,
            state_tensorpack_bytes=(
                persisted.payloads.state_tensorpack_bytes[:-1]
                if member == "state"
                else persisted.payloads.state_tensorpack_bytes
            ),
            neuron_reset_generation_ledger_bytes=(
                persisted.payloads.neuron_reset_generation_ledger_bytes[:-1]
                if member == "ledger"
                else persisted.payloads.neuron_reset_generation_ledger_bytes
            ),
        )

        # When: load observes the truncated state member
        with pytest.raises(OptimizerStateError) as captured:
            load_state(
                configuration,
                source,
                truncated,
                persisted.descriptor_identity,
                failing,
            )

        # Then: no upload or prior-state mutation occurs and the original artifact retries cleanly
        assert captured.value.code is OptimizerStateErrorCode.INVALID_ARTIFACT
        assert failing.upload_requests == []
        assert state_bits(state) == before
        retried = load_state(
            configuration,
            source,
            persisted.payloads,
            persisted.descriptor_identity,
            FixedDeviceOperations(),
        )
        assert state_bits(retried.optimizer_state) == before

    @pytest.mark.parametrize(
        "mutation",
        (
            "missing_record",
            "wrong_dtype",
            "wrong_shape",
            "nonfinite_fp32",
            "negative_zero_age",
            "out_of_range_age",
        ),
        ids=(
            "missing_inventory_record",
            "wrong_record_dtype",
            "wrong_record_shape",
            "nonfinite_state_value",
            "negative_zero_cohort_product",
            "out_of_range_cohort_product",
        ),
    )
    def should_refuse_semantic_state_corruption_when_outer_hashes_match(
        self,
        mutation: str,
    ) -> None:
        # Given: an attacker who recomputes every outer identity after a semantic mutation
        configuration, source, _device, _state, persisted = _dump(OptimizerVariant.ADAMW32)
        records = list(decoded_records(persisted))
        if mutation == "missing_record":
            records.pop(0)
        elif mutation in ("wrong_dtype", "wrong_shape", "nonfinite_fp32"):
            index = next(
                index
                for index, record in enumerate(records)
                if record.name == "blocks.00000000.up_projection.weight.first_moment"
            )
            record = records[index]
            element_data_type = (
                ElementDataType.UINT32 if mutation == "wrong_dtype" else record.element_data_type
            )
            shape = (record.element_count,) if mutation == "wrong_shape" else record.shape
            payload = (
                struct.pack("<I", 0x7F80_0000) + record.payload[4:]
                if mutation == "nonfinite_fp32"
                else record.payload
            )
            records[index] = TensorRecord(
                record.name,
                element_data_type,
                shape,
                payload,
            )
        else:
            index = next(
                index
                for index, record in enumerate(records)
                if record.name == "optimizer_state.first_beta_product"
            )
            record = records[index]
            value_bits = 0x8000_0000 if mutation == "negative_zero_age" else 0x4000_0000
            records[index] = TensorRecord(
                record.name,
                record.element_data_type,
                record.shape,
                struct.pack("<I", value_bits) + record.payload[4:],
            )
        payloads, identity = replace_state_records(persisted, tuple(records))
        device = FixedDeviceOperations()

        # When: load validates the complete TensorPack semantics before device allocation
        with pytest.raises(OptimizerStateError) as captured:
            load_state(configuration, source, payloads, identity, device)

        # Then: exact inventory and finite-value rules refuse without a partial upload
        assert captured.value.code is OptimizerStateErrorCode.INVALID_ARTIFACT
        assert device.upload_requests == []

    def should_preserve_prior_state_and_allow_retry_when_a_later_upload_fails(self) -> None:
        # Given: a valid artifact and a failure after two private upload candidates
        configuration, source, _device, state, persisted = _dump(OptimizerVariant.ADAMW32)
        before = state_bits(state)
        failing = FixedDeviceOperations(fail_on_upload=3)

        # When: the third authenticated state upload fails
        with pytest.raises(OptimizerStateError) as captured:
            load_state(
                configuration,
                source,
                persisted.payloads,
                persisted.descriptor_identity,
                failing,
            )

        # Then: no candidate is published, the prior state is unchanged, and retry succeeds
        assert captured.value.code is OptimizerStateErrorCode.DEVICE_OPERATION_FAILED
        assert len(failing.upload_requests) == 3
        assert state_bits(state) == before
        retried = load_state(
            configuration,
            source,
            persisted.payloads,
            persisted.descriptor_identity,
            FixedDeviceOperations(),
        )
        assert state_bits(retried.optimizer_state) == before

    def should_refuse_a_foreign_generation_when_joined_before_state_upload(self) -> None:
        # Given: a valid artifact paired with a different authenticated live generation
        configuration, _source, _device, _state, persisted = _dump(OptimizerVariant.ADAMW32)
        device = FixedDeviceOperations()

        # When: load joins it to a foreign parameter generation
        with pytest.raises(OptimizerStateError) as captured:
            load_state(
                configuration,
                FixedParameterSource(generation_id="42" * 32),
                persisted.payloads,
                persisted.descriptor_identity,
                device,
            )

        # Then: the authenticated generation join refuses before device allocation
        assert captured.value.code is OptimizerStateErrorCode.INVALID_ARTIFACT
        assert device.upload_requests == []

    def should_refuse_foreign_outer_types_when_load_begins(self) -> None:
        # Given: foreign objects posing as the closed payload and descriptor identity records
        configuration = _configuration(OptimizerVariant.ADAMW32)
        source = FixedParameterSource()
        device = FixedDeviceOperations()

        # When: either foreign identity crosses the public load boundary
        with pytest.raises(OptimizerStateError) as payload_error:
            load_state(
                configuration,
                source,
                object(),  # type: ignore[arg-type]  # negative control: foreign payload carrier
                PayloadIdentity(byte_count=1, sha256="00" * 32),
                device,
            )
        with pytest.raises(OptimizerStateError) as identity_error:
            load_state(
                configuration,
                source,
                OptimizerStateArtifactPayloads(
                    descriptor_bytes=b"x",
                    state_tensorpack_bytes=b"x",
                    neuron_reset_generation_ledger_bytes=b"x",
                ),
                object(),  # type: ignore[arg-type]  # negative control: foreign identity carrier
                device,
            )

        # Then: exact-type authentication precedes all live source/device observation
        assert payload_error.value.code is OptimizerStateErrorCode.INVALID_ARTIFACT
        assert identity_error.value.code is OptimizerStateErrorCode.INVALID_ARTIFACT
        assert source.calls == 0
        assert device.upload_requests == []

    def should_preserve_state_and_allow_retry_when_a_later_download_fails(self) -> None:
        # Given: complete live state and a failure after two private checkpoint downloads
        configuration = _configuration(OptimizerVariant.ADAMW32)
        source = FixedParameterSource()
        state = create_state(configuration, source, FixedDeviceOperations())
        before = state_bits(state)
        failing = FixedDeviceOperations(fail_on_download=3)
        candidate = OptimizerStateAndLedger(
            optimizer_state=state,
            neuron_reset_generation_ledger=ledger_for(configuration),
        )

        # When: the third explicit download cannot complete
        with pytest.raises(OptimizerStateError) as captured:
            dump_state(configuration, source, candidate, failing)

        # Then: no artifact is returned, state is unchanged, and a clean retry succeeds
        assert captured.value.code is OptimizerStateErrorCode.DEVICE_OPERATION_FAILED
        assert len(failing.download_requests) == 3
        assert state_bits(state) == before
        retried = dump_state(configuration, source, candidate, FixedDeviceOperations())
        assert retried.payloads.state_tensorpack_bytes

    def should_refuse_aliasing_upload_when_candidate_storage_is_not_fresh(self) -> None:
        # Given: an adapter that returns a live parameter allocation as its first state upload
        configuration, source, _device, _state, persisted = _dump(OptimizerVariant.ADAMW32)
        aliasing = FixedDeviceOperations(alias_upload_on=1)

        # When: the foreign receipt attempts to cross the private candidate boundary
        with pytest.raises(OptimizerStateError) as captured:
            load_state(
                configuration,
                source,
                persisted.payloads,
                persisted.descriptor_identity,
                aliasing,
            )

        # Then: fresh-storage authentication refuses the complete result
        assert captured.value.code is OptimizerStateErrorCode.DEVICE_RECEIPT_MISMATCH
