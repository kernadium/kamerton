"""Shared construction helpers for focused optimizer-state codec tests."""

from collections.abc import Mapping
from copy import replace

import numpy as np

from kamerton_canonical.configuration import (
    CONFIGURATION_CONTRACT_ID,
    ConfigurationRecord,
    ExecutionConfiguration,
    ModelConfiguration,
    OptimizerConfiguration,
    OptimizerVariant,
    OptimizerVariantPayload,
    WorkloadConfiguration,
    derive_optimizer_state_compatibility,
    plan_parameter_shapes,
)
from kamerton_canonical.data_type import FloatTensor
from kamerton_canonical.engine import parameter_specs
from kamerton_canonical.optimizer.artifact_ports import (
    OptimizerArtifactMember,
    OptimizerArtifactStageSet,
    OptimizerBoundedByteSink,
    OptimizerBoundedByteSource,
)
from kamerton_canonical.optimizer.neuron_reset.neuron_reset_ledger import (
    create_neuron_reset_generation_ledger_root,
)
from kamerton_canonical.optimizer.ports import (
    OptimizerParameterRegistryPort,
)
from kamerton_canonical.optimizer.state_persistence.state_artifact import (
    OptimizerStateArtifact,
    decode_optimizer_state_artifact,
    encode_optimizer_state_artifact,
    optimizer_state_artifact_sha256,
    payload_identity,
)
from kamerton_canonical.optimizer.state_persistence.state_codec import (
    OptimizerStateAndLedger,
    OptimizerStateArtifactPayloads,
    OptimizerStateBindings,
    dump_state,
    load_state,
)
from kamerton_canonical.runner.optimizer_composition.optimizer_composition import create_state
from kamerton_canonical.runner.optimizer_composition.optimizer_registry_adapter import (
    canonical_optimizer_parameter_registry_port,
)
from kamerton_canonical.tensorpack import TensorRecord, encode_tensorpack

CONFIGURATION_DIGEST = "c" * 64
INITIALIZATION_IDENTITY = "a" * 64


class CanonicalPortForwarding:
    """Forward registry identity operations to the canonical port in test doubles."""

    def fingerprint(self, registry: Mapping[str, FloatTensor]) -> str:
        return canonical_optimizer_parameter_registry_port().fingerprint(registry)

    def generation_id(self, registry: Mapping[str, FloatTensor], fingerprint: str) -> str:
        return canonical_optimizer_parameter_registry_port().generation_id(registry, fingerprint)

    def bind_generation(
        self, registry: Mapping[str, FloatTensor], generation_id: str, fingerprint: str
    ) -> Mapping[str, FloatTensor]:
        return canonical_optimizer_parameter_registry_port().bind_generation(
            registry, generation_id, fingerprint
        )


class ForwardingStageSet:
    """Forward ordinary stage-set operations in fault-injection doubles."""

    inner: OptimizerArtifactStageSet

    def open_member(
        self, member: OptimizerArtifactMember, maximum_byte_count: int
    ) -> OptimizerBoundedByteSink:
        return self.inner.open_member(member, maximum_byte_count)

    def seal(self, member: OptimizerArtifactMember) -> str:
        return self.inner.seal(member)

    def reopen(self, member: OptimizerArtifactMember) -> OptimizerBoundedByteSource:
        return self.inner.reopen(member)

    def complete(self) -> None:
        self.inner.complete()


def graph(
    variant: OptimizerVariant, *, block_count: int = 1, output_bias: bool = True
) -> ModelConfiguration:
    """Return the smallest graph that still exercises q8 eligibility when requested."""

    width = 64 if variant == "hybrid_blockwise_adamw8bit" else 2
    return ModelConfiguration(
        input_width=width,
        model_width=width,
        intermediate_width=width,
        block_count=block_count,
        output_width=width,
        rms_epsilon=1.0e-6,
        output_bias=output_bias,
    )


def optimizer(variant: OptimizerVariant) -> OptimizerConfiguration:
    """Return one validated configuration for the selected closed variant."""

    return OptimizerConfiguration(
        optimizer_variant=variant,
        learning_rate=0.01,
        beta_one=0.9,
        beta_two=0.99,
        optimizer_epsilon=1.0e-8,
        weight_decay=0.1,
        variant_payload=OptimizerVariantPayload(),
    )


def parameters(configuration: ModelConfiguration) -> dict[str, FloatTensor]:
    """Return one complete mutable caller-owned parameter registry."""

    return {
        specification.name: np.full(specification.shape, 0.25, dtype=np.float32)
        for specification in parameter_specs(configuration)
    }


def candidate(
    configuration: ModelConfiguration,
    optimizer_configuration: OptimizerConfiguration,
    parameter_registry: Mapping[str, FloatTensor],
    *,
    source_configuration_sha256: str = CONFIGURATION_DIGEST,
) -> OptimizerStateAndLedger:
    """Create a complete state-and-ledger operation candidate."""

    return OptimizerStateAndLedger(
        optimizer_state=create_state(
            graph_configuration=configuration,
            optimizer_configuration=optimizer_configuration,
            parameter_registry=parameter_registry,
        ),
        neuron_reset_generation_ledger=create_neuron_reset_generation_ledger_root(
            INITIALIZATION_IDENTITY
        ),
        source_configuration_sha256=source_configuration_sha256,
    )


def configuration_record(
    configuration: ModelConfiguration,
    optimizer_configuration: OptimizerConfiguration,
    *,
    device_id: str = "none",
    workload_configuration: WorkloadConfiguration | None = None,
) -> ConfigurationRecord:
    """Compose one complete training ConfigurationRecord for runner tests."""

    return ConfigurationRecord(
        contract_id=CONFIGURATION_CONTRACT_ID,
        model_configuration=configuration,
        workload_configuration=workload_configuration,
        optimizer_configuration=optimizer_configuration,
        execution_configuration=ExecutionConfiguration(
            engine_id="none",
            backend_id="none",
            provider_id="none",
            configuration_id="optimizer_state_codec",
            target_id="none",
            device_id=device_id,
            master_dtype="fp32",
            compute_dtype="fp32",
            accumulation_dtype="fp32",
            storage_dtype="fp32",
            materialization_permission="none",
        ),
    )


def bindings(
    configuration: ModelConfiguration,
    optimizer_configuration: OptimizerConfiguration,
    parameter_registry: Mapping[str, FloatTensor],
    port: OptimizerParameterRegistryPort | None = None,
) -> OptimizerStateBindings:
    """Bind a codec operation to live configuration and parameter authorities."""

    return OptimizerStateBindings(
        parameter_plan=plan_parameter_shapes(configuration),
        optimizer_configuration=optimizer_configuration,
        optimizer_state_compatibility=derive_optimizer_state_compatibility(
            configuration_record(configuration, optimizer_configuration)
        ),
        configuration_digest=CONFIGURATION_DIGEST,
        parameter_registry=parameter_registry,
        parameter_registry_port=port or canonical_optimizer_parameter_registry_port(),
    )


def dumped(
    variant: OptimizerVariant,
) -> tuple[
    ModelConfiguration,
    OptimizerConfiguration,
    dict[str, FloatTensor],
    OptimizerStateAndLedger,
    OptimizerStateArtifactPayloads,
]:
    """Create and dump one complete candidate for a closed variant."""

    configuration = graph(variant)
    optimizer_configuration = optimizer(variant)
    parameter_registry = parameters(configuration)
    state_candidate = candidate(configuration, optimizer_configuration, parameter_registry)
    payloads = dump_state(
        bindings=bindings(configuration, optimizer_configuration, parameter_registry),
        candidate=state_candidate,
    )
    return (
        configuration,
        optimizer_configuration,
        parameter_registry,
        state_candidate,
        payloads,
    )


def dumped_context(
    variant: OptimizerVariant = "adamw32",
) -> tuple[
    OptimizerStateBindings,
    OptimizerStateAndLedger,
    OptimizerStateArtifactPayloads,
]:
    """Create and dump one candidate together with its live operation bindings."""

    configuration = graph(variant)
    optimizer_configuration = optimizer(variant)
    parameter_registry = parameters(configuration)
    operation_bindings = bindings(configuration, optimizer_configuration, parameter_registry)
    state_candidate = candidate(configuration, optimizer_configuration, parameter_registry)
    payloads = dump_state(bindings=operation_bindings, candidate=state_candidate)
    return operation_bindings, state_candidate, payloads


def loaded(
    payloads: OptimizerStateArtifactPayloads,
    configuration: ModelConfiguration,
    optimizer_configuration: OptimizerConfiguration,
    parameter_registry: Mapping[str, FloatTensor],
    *,
    port: OptimizerParameterRegistryPort | None = None,
) -> OptimizerStateAndLedger:
    """Load one payload set against live operation authorities."""

    return load_state(
        bindings=bindings(configuration, optimizer_configuration, parameter_registry, port),
        payloads=payloads,
        descriptor_byte_count=len(payloads.descriptor_bytes),
        descriptor_sha256=optimizer_state_artifact_sha256(payloads.descriptor_bytes),
    )


def descriptor(payloads: OptimizerStateArtifactPayloads) -> OptimizerStateArtifact:
    """Decode one exact outer descriptor with its own complete-file identity."""

    return decode_optimizer_state_artifact(
        payloads.descriptor_bytes,
        expected_byte_count=len(payloads.descriptor_bytes),
        expected_sha256=optimizer_state_artifact_sha256(payloads.descriptor_bytes),
    )


def with_descriptor(
    payloads: OptimizerStateArtifactPayloads, value: OptimizerStateArtifact
) -> OptimizerStateArtifactPayloads:
    """Replace only canonical descriptor bytes in a negative fixture."""

    return replace(payloads, descriptor_bytes=encode_optimizer_state_artifact(value))


def with_state_records(
    payloads: OptimizerStateArtifactPayloads, records: tuple[TensorRecord, ...]
) -> OptimizerStateArtifactPayloads:
    """Replace state records and consistently update their existing outer identity."""

    state_bytes = encode_tensorpack(records)
    value = replace(descriptor(payloads), state_tensorpack=payload_identity(state_bytes))
    return OptimizerStateArtifactPayloads(
        descriptor_bytes=encode_optimizer_state_artifact(value),
        state_tensorpack_bytes=state_bytes,
        neuron_reset_generation_ledger_bytes=(payloads.neuron_reset_generation_ledger_bytes),
    )


__all__ = [
    "CONFIGURATION_DIGEST",
    "bindings",
    "candidate",
    "configuration_record",
    "descriptor",
    "dumped",
    "dumped_context",
    "loaded",
    "with_descriptor",
    "with_state_records",
]
