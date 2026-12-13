"""Shared optimizer persistence fixtures and authenticated artifact rewrites."""

from dataclasses import replace

from kamerton_canonical.configuration import (
    parse_configuration as parse_canonical_configuration,
)
from kamerton_canonical.configuration import (
    plan_parameter_shapes as plan_canonical_parameter_shapes,
)
from kamerton_canonical.configuration import (
    validate_configuration as validate_canonical_configuration,
)
from kamerton_canonical.optimizer.neuron_reset.neuron_reset_ledger import (
    NeuronResetGenerationLedger,
    create_neuron_reset_generation_ledger_root,
    encode_neuron_reset_generation_ledger,
)
from kamerton_canonical.optimizer.state_persistence.state_artifact import (
    PayloadIdentity,
    decode_optimizer_state_artifact,
    encode_optimizer_state_artifact,
    optimizer_state_artifact_sha256,
    payload_identity,
)

from kamerton_triton.configuration import AdmittedConfiguration, OptimizerVariant
from kamerton_triton.optimizer import (
    ALL_COHORTS_ACTIVE,
    Binary32MomentState,
    OptimizerState,
    OptimizerStateAndLedger,
    OptimizerStateArtifactPayloads,
    OptimizerStateDump,
    OptimizerStepRequest,
    apply_step,
    create_state,
    dump_state,
)
from kamerton_triton.optimizer.state import BlockwiseQ8MomentState
from kamerton_triton.tensorpack import ResourceBudget, TensorRecord, encode, read_tensor_pack
from tests.optimizer.state.optimizer_state_test_support import (
    FixedDeviceOperations,
    FixedGradientSource,
    FixedOptimizerProgramOperations,
    FixedParameterSource,
    OptimizerFixtureSettings,
    optimizer_configuration,
    tensor_bits,
)
from tests.random_number_generation.initialization_authority_test_support import reset_authority

_TEST_BUDGET = ResourceBudget(1 << 30, 1 << 16, 1 << 29)


def ledger_for(configuration: AdmittedConfiguration) -> NeuronResetGenerationLedger:
    """Return a valid empty shared ledger for the fixture configuration."""

    payload = configuration.serialize()
    parsed = parse_canonical_configuration(
        payload,
        expected_byte_count=len(payload),
        expected_sha256=configuration.configuration_sha256,
    )
    record = validate_canonical_configuration(parsed)
    plan = plan_canonical_parameter_shapes(record.model_configuration)
    ledger = create_neuron_reset_generation_ledger_root(
        reset_authority(configuration).initialization_record_digest
    )
    # Exercise graph-bound validation through the exact shared encoder during setup.
    encode_neuron_reset_generation_ledger(plan, ledger)
    return ledger


def state_bits(state: OptimizerState) -> dict[str, tuple[int, ...]]:
    """Return exact test-only storage words for every device-resident state tensor."""

    values: dict[str, tuple[int, ...]] = {}
    for parameter in state.parameter_states:
        for moment in (parameter.first_moment, parameter.second_moment):
            if type(moment) is BlockwiseQ8MomentState:
                values[moment.moment_code.canonical_name] = tensor_bits(moment.moment_code)
                values[moment.moment_scale.canonical_name] = tensor_bits(moment.moment_scale)
            else:
                values[moment.values.canonical_name] = tensor_bits(moment.values)
    values[state.cohort_ages.first_beta_product.canonical_name] = tensor_bits(
        state.cohort_ages.first_beta_product
    )
    values[state.cohort_ages.second_beta_product.canonical_name] = tensor_bits(
        state.cohort_ages.second_beta_product
    )
    return values


def state_storage_identities(state: OptimizerState) -> frozenset[object]:
    """Return every state allocation identity at a test-only ownership boundary."""

    return frozenset(_state_identities(state))


def decoded_records(dump: OptimizerStateDump) -> tuple[TensorRecord, ...]:
    """Decode one already-authenticated tiny test artifact."""

    descriptor = decode_optimizer_state_artifact(
        dump.payloads.descriptor_bytes,
        expected_byte_count=dump.descriptor_identity.byte_count,
        expected_sha256=dump.descriptor_identity.sha256,
    )
    return read_tensor_pack(
        dump.payloads.state_tensorpack_bytes,
        descriptor.state_tensorpack.sha256,
        _TEST_BUDGET,
    ).records


def replace_state_records(
    dump: OptimizerStateDump,
    records: tuple[TensorRecord, ...],
) -> tuple[OptimizerStateArtifactPayloads, PayloadIdentity]:
    """Rebind a deliberate semantic TensorPack mutation to its outer test descriptor."""

    state_bytes = encode(records, _TEST_BUDGET)
    descriptor = decode_optimizer_state_artifact(
        dump.payloads.descriptor_bytes,
        expected_byte_count=dump.descriptor_identity.byte_count,
        expected_sha256=dump.descriptor_identity.sha256,
    )
    descriptor_bytes = encode_optimizer_state_artifact(
        replace(descriptor, state_tensorpack=payload_identity(state_bytes))
    )
    return (
        OptimizerStateArtifactPayloads(
            descriptor_bytes=descriptor_bytes,
            state_tensorpack_bytes=state_bytes,
            neuron_reset_generation_ledger_bytes=(
                dump.payloads.neuron_reset_generation_ledger_bytes
            ),
        ),
        PayloadIdentity(
            byte_count=len(descriptor_bytes),
            sha256=optimizer_state_artifact_sha256(descriptor_bytes),
        ),
    )


__all__ = [
    "decoded_records",
    "ledger_for",
    "replace_state_records",
    "state_bits",
    "state_storage_identities",
]


type _DumpFixture = tuple[
    AdmittedConfiguration,
    FixedParameterSource,
    FixedDeviceOperations,
    OptimizerState,
    OptimizerStateDump,
]


def _configuration(variant: OptimizerVariant) -> AdmittedConfiguration:
    settings = (
        None
        if variant is OptimizerVariant.ADAMW32
        else OptimizerFixtureSettings(
            input_width=64,
            model_width=64,
            intermediate_width=1,
            output_width=1,
        )
    )
    return optimizer_configuration(variant, settings)


def _dump(variant: OptimizerVariant) -> _DumpFixture:
    configuration = _configuration(variant)
    source = FixedParameterSource()
    device = FixedDeviceOperations()
    state = create_state(configuration, source, device)
    applied = apply_step(
        configuration,
        OptimizerStepRequest(
            parameter_source=source,
            gradient_source=FixedGradientSource(
                configuration.configuration_sha256, "batch_persistence"
            ),
            optimizer_state=state,
            freeze_selection=ALL_COHORTS_ACTIVE,
        ),
        FixedOptimizerProgramOperations(),
    )
    source = FixedParameterSource(
        generation_id=applied.parameters.parameter_generation_id,
        views=tuple(binding.tensor_view for binding in applied.parameters.bindings),
    )
    state = applied.optimizer_state
    candidate = OptimizerStateAndLedger(
        optimizer_state=state,
        neuron_reset_generation_ledger=ledger_for(configuration),
    )
    return (
        configuration,
        source,
        device,
        state,
        dump_state(
            configuration,
            source,
            candidate,
            device,
        ),
    )


def _state_identities(state: OptimizerState) -> tuple[object, ...]:
    identities: list[object] = []
    parameter_states = state.parameter_states
    for parameter in parameter_states:
        for moment in (parameter.first_moment, parameter.second_moment):
            if type(moment) is Binary32MomentState:
                identities.append(moment.values.tensor_view.descriptor.storage_identity)
            else:
                identities.extend(
                    (
                        moment.moment_code.tensor_view.descriptor.storage_identity,
                        moment.moment_scale.tensor_view.descriptor.storage_identity,
                    )
                )
    identities.extend(
        (
            state.cohort_ages.first_beta_product.tensor_view.descriptor.storage_identity,
            state.cohort_ages.second_beta_product.tensor_view.descriptor.storage_identity,
        )
    )
    return tuple(identities)
