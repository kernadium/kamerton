"""Given/When/Then contracts for atomic python_triton optimizer neuron reset."""

from dataclasses import dataclass, replace
from typing import cast

import pytest
from kamerton_canonical.optimizer.ports import (
    OptimizerResetMaterialRequest,
    OptimizerResetMaterialResult,
)

from kamerton_triton.configuration import (
    OptimizerVariant,
    ParameterShapePlan,
)
from kamerton_triton.optimizer import OptimizerStateError, OptimizerStateErrorCode
from kamerton_triton.optimizer.ports import (
    OptimizerParameterSnapshot,
)
from kamerton_triton.optimizer.reset import OptimizerResetPorts, reset_state
from tests.optimizer.persistence.optimizer_persistence_test_support import (
    state_bits,
)
from tests.optimizer.reset.optimizer_reset_test_support import (
    FixedResetOperations,
    current_state_and_ledger,
    reset_material_provider,
    reset_request,
)
from tests.optimizer.state.optimizer_state_test_support import (
    FixedParameterSource,
    optimizer_configuration,
)
from tests.random_number_generation.initialization_authority_test_support import (
    initialization_record_for,
)


@dataclass(slots=True)
class _ChangingParameterSource:
    source: FixedParameterSource
    calls: int = 0

    def snapshot(
        self,
        parameter_plan: ParameterShapePlan,
    ) -> OptimizerParameterSnapshot:
        self.calls += 1
        captured = self.source.snapshot(parameter_plan)
        return (
            captured
            if self.calls == 1
            else OptimizerParameterSnapshot("43" * 32, captured.bindings)
        )


class _FailingMaterialProvider:
    def materialize_reset_material(
        self,
        _request: OptimizerResetMaterialRequest,
    ) -> OptimizerResetMaterialResult:
        raise RuntimeError("injected reset-material failure")


class WhenOptimizerResetCannotComplete:
    def should_refuse_identity_or_ledger_drift_when_no_device_admission_has_started(self) -> None:
        # Given: one valid authority and mutations of each externally retained identity class
        configuration = optimizer_configuration(OptimizerVariant.ADAMW32)
        source = FixedParameterSource()
        current = current_state_and_ledger(configuration, source)
        request = reset_request(
            configuration,
            source.generation_id,
            current.neuron_reset_generation_ledger,
        )
        candidates = (
            replace(request, action_identity_sha256="not-a-sha256"),
            replace(request, policy_identity_sha256="not-a-sha256"),
            replace(request, prng_semantics_id="unrecognized_reset_v1"),
            replace(request, initialization_event_identity_sha256="44" * 32),
            replace(request, neuron_reset_generation_ledger_payload=b"foreign-ledger"),
        )
        devices = tuple(FixedResetOperations() for _ in candidates)
        # When: each malformed authority attempts the public reset boundary
        for candidate, device in zip(candidates, devices, strict=True):
            with pytest.raises(OptimizerStateError) as captured:
                reset_state(
                    configuration,
                    source,
                    current,
                    candidate,
                    OptimizerResetPorts(
                        initialization_record=initialization_record_for(configuration),
                        reset_material_provider=reset_material_provider(configuration),
                        device_operations=device,
                    ),
                )
            assert captured.value.code is OptimizerStateErrorCode.INVALID_ARTIFACT

        # Then: action, policy, PRNG, lineage, and ledger drift all fail before upload
        assert all(device.events == [] for device in devices)

    def should_refuse_a_foreign_port_bundle_when_no_provider_or_device_is_observed(self) -> None:
        # Given: a valid reset transaction paired with a foreign port carrier
        configuration = optimizer_configuration(OptimizerVariant.ADAMW32)
        source = FixedParameterSource()
        current = current_state_and_ledger(configuration, source)
        # When: the foreign bundle reaches the public reset boundary
        with pytest.raises(OptimizerStateError) as captured:
            reset_state(
                configuration,
                source,
                current,
                reset_request(
                    configuration, source.generation_id, current.neuron_reset_generation_ledger
                ),
                cast(OptimizerResetPorts, object()),
            )
        # Then: it maps to a typed pre-admission refusal
        assert captured.value.code is OptimizerStateErrorCode.INVALID_ARTIFACT

    @pytest.mark.parametrize(
        ("device", "expected_code"),
        (
            pytest.param(
                FixedResetOperations(fail_on_upload=3),
                OptimizerStateErrorCode.DEVICE_OPERATION_FAILED,
                id="late_upload",
            ),
            pytest.param(
                FixedResetOperations(fail_on_program=5),
                OptimizerStateErrorCode.DEVICE_OPERATION_FAILED,
                id="late_program",
            ),
            pytest.param(
                FixedResetOperations(alias_on_program=2),
                OptimizerStateErrorCode.DEVICE_RECEIPT_MISMATCH,
                id="aliased_program_output",
            ),
        ),
    )
    def should_preserve_original_authority_and_allow_retry_when_private_work_fails(
        self,
        device: FixedResetOperations,
        expected_code: OptimizerStateErrorCode,
    ) -> None:
        # Given: one reusable parameter/state generation and an injected private failure
        configuration = optimizer_configuration(OptimizerVariant.ADAMW32)
        source = FixedParameterSource()
        current = current_state_and_ledger(configuration, source)
        request = reset_request(
            configuration,
            source.generation_id,
            current.neuron_reset_generation_ledger,
        )
        before = state_bits(current.optimizer_state)

        # When: private reset fails and the caller retries from the unchanged authorities
        with pytest.raises(OptimizerStateError) as captured:
            reset_state(
                configuration,
                source,
                current,
                request,
                OptimizerResetPorts(
                    initialization_record=initialization_record_for(configuration),
                    reset_material_provider=reset_material_provider(configuration),
                    device_operations=device,
                ),
            )
        retry = reset_state(
            configuration,
            source,
            current,
            request,
            OptimizerResetPorts(
                initialization_record=initialization_record_for(configuration),
                reset_material_provider=reset_material_provider(configuration),
                device_operations=FixedResetOperations(),
            ),
        )

        # Then: the refusal is typed, input bytes remain exact, and retry publishes once
        assert captured.value.code is expected_code
        assert state_bits(current.optimizer_state) == before
        assert retry.parameters.parameter_generation_id != source.generation_id

    def should_refuse_bad_authority_before_upload_when_material_or_selection_is_invalid(
        self,
    ) -> None:
        # Given: one malformed duplicate selection and one provider that cannot materialize
        configuration = optimizer_configuration(OptimizerVariant.ADAMW32)
        source = FixedParameterSource()
        current = current_state_and_ledger(configuration, source)
        duplicate = reset_request(
            configuration,
            source.generation_id,
            current.neuron_reset_generation_ledger,
            ((0, 1), (0, 1)),
        )
        devices = (FixedResetOperations(), FixedResetOperations())

        # When: host authority validation fails before device admission
        with pytest.raises(OptimizerStateError):
            reset_state(
                configuration,
                source,
                current,
                duplicate,
                OptimizerResetPorts(
                    initialization_record=initialization_record_for(configuration),
                    reset_material_provider=reset_material_provider(configuration),
                    device_operations=devices[0],
                ),
            )
        with pytest.raises(OptimizerStateError):
            reset_state(
                configuration,
                source,
                current,
                reset_request(
                    configuration,
                    source.generation_id,
                    current.neuron_reset_generation_ledger,
                ),
                OptimizerResetPorts(
                    initialization_record=initialization_record_for(configuration),
                    reset_material_provider=_FailingMaterialProvider(),
                    device_operations=devices[1],
                ),
            )

        # Then: neither unauthenticated request crosses the upload or program boundary
        assert all(device.events == [] for device in devices)

    def should_refuse_source_mutation_when_private_compute_finishes(self) -> None:
        # Given: a parameter source that changes generation only at final publication preflight
        configuration = optimizer_configuration(OptimizerVariant.ADAMW32)
        original = FixedParameterSource()
        current = current_state_and_ledger(configuration, original)
        source = _ChangingParameterSource(original)
        request = reset_request(
            configuration,
            original.generation_id,
            current.neuron_reset_generation_ledger,
        )
        device = FixedResetOperations()

        # When: the source generation differs at the final authority reauthentication
        with pytest.raises(OptimizerStateError) as captured:
            reset_state(
                configuration,
                source,
                current,
                request,
                OptimizerResetPorts(
                    initialization_record=initialization_record_for(configuration),
                    reset_material_provider=reset_material_provider(configuration),
                    device_operations=device,
                ),
            )

        # Then: complete private work is refused before any candidate reaches the caller
        assert captured.value.code is OptimizerStateErrorCode.PARAMETER_SOURCE_FAILED
        assert device.program_requests
