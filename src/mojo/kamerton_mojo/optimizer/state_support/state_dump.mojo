"""Canonical dump of one complete authenticated OPT-STATE-001 candidate."""

from std.collections import List

from kamerton_mojo.configuration import (
    ExecutionConfiguration,
    ModelConfiguration,
    OptimizerConfiguration,
)
from kamerton_mojo.optimizer.errors import OptimizerStateError
from kamerton_mojo.optimizer.state_support.state_tensorpack import (
    _encode_state_tensorpack,
    _validate_state,
)
from kamerton_mojo.optimizer.parameter_source import OptimizerParameterSource
from kamerton_mojo.optimizer.persistence_types import (
    _MAXIMUM_DESCRIPTOR_BYTE_COUNT,
    OptimizerStateAndLedger,
    OptimizerStateArtifactPayloads,
    NeuronResetGenerationEntry,
    NeuronResetGenerationLedger,
)
from kamerton_mojo.optimizer.state_support.state_compatibility import (
    _OptimizerStateCompatibility,
    _compatibility_sha256,
    _derive_compatibility,
    _encode_compatibility,
    _require_compatible,
)
from kamerton_mojo.optimizer.state_support.state_factory import (
    _authenticate_parameter_source,
    _checked_add,
    _cohort_count,
    _plan,
    _preflight,
)
from kamerton_mojo.cryptography import (
    _digest_matches,
    _is_lowercase_sha256,
)
from kamerton_mojo.optimizer.state_support.state_payload_identity import (
    _hash,
)
from kamerton_mojo.optimizer.state_support.state_persistence import (
    _require_source_stable,
    load_state,
)


comptime _MAXIMUM_MEMBER_BYTE_COUNT = UInt64(16 * 1024 * 1024)
comptime _MAXIMUM_NEURON_RESET_GENERATION = UInt32(30023997)


def _append(mut target: List[UInt8], value: String):
    for byte in value.as_bytes():
        target.append(byte)


def _entry_text(entry: NeuronResetGenerationEntry) -> String:
    return (
        '{"block_number":"'
        + String(entry.block_number())
        + '","intermediate_index":"'
        + String(entry.intermediate_index())
        + '","neuron_reset_generation":'
        + String(entry.neuron_reset_generation())
        + "}"
    )


def _ledger_prefix(initialization_identity: String) -> String:
    return (
        '{"initialization_event_identity_sha256":"'
        + initialization_identity
        + '","neuron_reset_generation_entries":['
    )


def _ledger_suffix() -> String:
    return '],"schema":"kamerton.neuron-reset-generation-ledger/v1"}'


def _decimal_digit_count(value: UInt64) -> UInt64:
    var remaining = value
    var count = UInt64(1)
    while remaining >= 10:
        remaining //= 10
        count += 1
    return count


def _validate_neuron_reset_ledger(
    model_configuration: ModelConfiguration,
    candidate: NeuronResetGenerationLedger,
) raises OptimizerStateError -> UInt64:
    var initialization_identity = (
        candidate.initialization_event_identity_sha256()
    )
    if not _is_lowercase_sha256(initialization_identity):
        raise OptimizerStateError.invalid_neuron_reset_ledger
    # Exact encoded extent, computed from typed coordinates without serializing entries.
    var count = _checked_add(
        UInt64(len(_ledger_prefix(initialization_identity).as_bytes())),
        UInt64(len(_ledger_suffix().as_bytes())),
    )
    var entry_punctuation_count = UInt64(
        len(
            '{"block_number":"","intermediate_index":"","neuron_reset_generation":}'.as_bytes()
        )
    )
    var entry_count = candidate.entry_count()
    var prior = NeuronResetGenerationEntry(
        _block_number=0,
        _intermediate_index=0,
        _neuron_reset_generation=1,
    )
    for index in range(Int(entry_count)):
        var entry = candidate.entry_at(UInt64(index))
        if (
            entry.block_number() >= UInt64(model_configuration.block_count())
            or entry.intermediate_index()
            >= UInt64(model_configuration.intermediate_width())
            or entry.neuron_reset_generation() == 0
            or entry.neuron_reset_generation()
            > _MAXIMUM_NEURON_RESET_GENERATION
        ):
            raise OptimizerStateError.invalid_neuron_reset_ledger
        if index != 0 and not (
            entry.block_number() > prior.block_number()
            or entry.block_number() == prior.block_number()
            and entry.intermediate_index() > prior.intermediate_index()
        ):
            raise OptimizerStateError.invalid_neuron_reset_ledger
        if index != 0:
            count = _checked_add(count, UInt64(1))
        count = _checked_add(count, entry_punctuation_count)
        count = _checked_add(count, _decimal_digit_count(entry.block_number()))
        count = _checked_add(
            count, _decimal_digit_count(entry.intermediate_index())
        )
        count = _checked_add(
            count, _decimal_digit_count(UInt64(entry.neuron_reset_generation()))
        )
        if count > _MAXIMUM_MEMBER_BYTE_COUNT:
            raise OptimizerStateError.payload_extent_out_of_bounds
        prior = entry
    return count


def _validated_neuron_reset_ledger_byte_count(
    model_configuration: ModelConfiguration,
    candidate: NeuronResetGenerationLedger,
) raises OptimizerStateError -> UInt64:
    return _validate_neuron_reset_ledger(model_configuration, candidate)


def _encode_neuron_reset_ledger(
    model_configuration: ModelConfiguration,
    candidate: NeuronResetGenerationLedger,
) raises OptimizerStateError -> List[UInt8]:
    var expected_count = _validated_neuron_reset_ledger_byte_count(
        model_configuration, candidate
    )
    var output = List[UInt8](capacity=Int(expected_count))
    _append(
        output,
        _ledger_prefix(candidate.initialization_event_identity_sha256()),
    )
    for index in range(Int(candidate.entry_count())):
        if index != 0:
            output.append(UInt8(ord(",")))
        _append(output, _entry_text(candidate.entry_at(UInt64(index))))
    _append(output, _ledger_suffix())
    if UInt64(len(output)) != expected_count:
        raise OptimizerStateError.extent_unrepresentable
    return output^


def _encode_ledger(
    model_configuration: ModelConfiguration,
    candidate: OptimizerStateAndLedger,
) raises OptimizerStateError -> List[UInt8]:
    """Encode the ledger member of a complete optimizer-state candidate."""
    var ledger = candidate.neuron_reset_generation_ledger()
    return _encode_neuron_reset_ledger(model_configuration, ledger)


def _encode_descriptor(
    configuration_sha256: String,
    compatibility: _OptimizerStateCompatibility,
    optimizer_variant: String,
    parameter_generation_id: String,
    state_bytes: List[UInt8],
    ledger_bytes: List[UInt8],
) raises OptimizerStateError -> List[UInt8]:
    var output = List[UInt8](capacity=Int(_MAXIMUM_DESCRIPTOR_BYTE_COUNT))
    _append(output, '{"configuration_sha256":"')
    _append(output, configuration_sha256)
    _append(
        output,
        '","contract_id":"kamerton:optimizer_state:1.0",'
        + '"neuron_reset_generation_ledger":{"byte_count":"'
        + String(len(ledger_bytes))
        + '","sha256":"',
    )
    _append(output, _hash(ledger_bytes))
    _append(
        output,
        '"},"optimizer_state_compatibility":',
    )
    var projection_bytes = _encode_compatibility(compatibility)
    for byte in projection_bytes:
        output.append(byte)
    _append(output, ',"optimizer_state_compatibility_sha256":"')
    _append(output, _compatibility_sha256(compatibility))
    _append(output, '","optimizer_variant":"')
    _append(output, optimizer_variant)
    _append(output, '","parameter_generation_id":"')
    _append(output, parameter_generation_id)
    _append(
        output,
        '","state_tensorpack":{"byte_count":"'
        + String(len(state_bytes))
        + '","sha256":"',
    )
    _append(output, _hash(state_bytes))
    _append(output, '"}}')
    if UInt64(len(output)) > _MAXIMUM_DESCRIPTOR_BYTE_COUNT:
        raise OptimizerStateError.payload_extent_out_of_bounds
    return output^


def _validate_state_metadata(
    optimizer_configuration: OptimizerConfiguration,
    model_configuration: ModelConfiguration,
    execution_configuration: ExecutionConfiguration,
    configuration_sha256: String,
    generation: String,
    candidate: OptimizerStateAndLedger,
) raises OptimizerStateError -> String:
    if not _is_lowercase_sha256(configuration_sha256):
        raise OptimizerStateError.invalid_configuration_sha256
    var compatibility = _derive_compatibility(
        model_configuration, optimizer_configuration, execution_configuration
    )
    var source_configuration_sha256 = configuration_sha256
    if candidate.has_source_configuration_identity():
        if not candidate._source_compatibility:
            raise OptimizerStateError.invalid_descriptor
        _require_compatible(
            candidate._source_compatibility.value(), compatibility
        )
        source_configuration_sha256 = candidate.source_configuration_sha256()
    if not _is_lowercase_sha256(source_configuration_sha256):
        raise OptimizerStateError.invalid_configuration_sha256
    var optimizer_variant = optimizer_configuration.optimizer_variant()
    if (
        candidate.optimizer_variant().identifier()
        != optimizer_variant.identifier()
    ):
        raise OptimizerStateError.optimizer_variant_mismatch
    if not _digest_matches(candidate.parameter_generation_id(), generation):
        raise OptimizerStateError.parameter_generation_mismatch
    _ = _validate_neuron_reset_ledger(
        model_configuration, candidate._neuron_reset_generation_ledger
    )
    return source_configuration_sha256


def validate_state[
    SourceType: OptimizerParameterSource
](
    optimizer_configuration: OptimizerConfiguration,
    model_configuration: ModelConfiguration,
    execution_configuration: ExecutionConfiguration,
    configuration_sha256: String,
    source: SourceType,
    candidate: OptimizerStateAndLedger,
) raises OptimizerStateError -> String:
    """Validate the live complete candidate; return its authenticated source configuration."""

    if not _is_lowercase_sha256(configuration_sha256):
        raise OptimizerStateError.invalid_configuration_sha256
    var compatibility = _derive_compatibility(
        model_configuration, optimizer_configuration, execution_configuration
    )
    if candidate.has_source_configuration_identity():
        if not candidate._source_compatibility:
            raise OptimizerStateError.invalid_descriptor
        _require_compatible(
            candidate._source_compatibility.value(), compatibility
        )
        if not _is_lowercase_sha256(candidate.source_configuration_sha256()):
            raise OptimizerStateError.invalid_configuration_sha256
    var plan = _plan(model_configuration)
    var cohort_count = _cohort_count(model_configuration)
    var optimizer_variant = optimizer_configuration.optimizer_variant()
    _preflight(optimizer_variant, plan, cohort_count)
    var generation = _authenticate_parameter_source(plan, source)
    var source_configuration_sha256 = _validate_state_metadata(
        optimizer_configuration,
        model_configuration,
        execution_configuration,
        configuration_sha256,
        generation,
        candidate,
    )
    _validate_state(plan, cohort_count, candidate._optimizer_state)
    _require_source_stable(plan, source, generation)
    return source_configuration_sha256


def dump_state[
    SourceType: OptimizerParameterSource
](
    optimizer_configuration: OptimizerConfiguration,
    model_configuration: ModelConfiguration,
    execution_configuration: ExecutionConfiguration,
    configuration_sha256: String,
    source: SourceType,
    candidate: OptimizerStateAndLedger,
) raises OptimizerStateError -> OptimizerStateArtifactPayloads:
    """Validate a complete candidate, encode it, and self-load only at publication."""
    var source_configuration_sha256 = validate_state(
        optimizer_configuration,
        model_configuration,
        execution_configuration,
        configuration_sha256,
        source,
        candidate,
    )
    var compatibility = _derive_compatibility(
        model_configuration, optimizer_configuration, execution_configuration
    )
    var plan = _plan(model_configuration)
    var cohort_count = _cohort_count(model_configuration)
    var optimizer_variant = optimizer_configuration.optimizer_variant()
    var generation = candidate.parameter_generation_id()

    var state_bytes = _encode_state_tensorpack(
        plan, cohort_count, candidate._optimizer_state
    )
    var ledger_bytes = _encode_ledger(model_configuration, candidate)
    var descriptor_bytes = _encode_descriptor(
        source_configuration_sha256,
        compatibility,
        optimizer_variant.identifier(),
        generation,
        state_bytes,
        ledger_bytes,
    )
    var descriptor_count = UInt64(len(descriptor_bytes))
    var descriptor_sha256 = _hash(descriptor_bytes)
    var payloads = OptimizerStateArtifactPayloads(
        descriptor_bytes, state_bytes, ledger_bytes
    )
    _ = load_state(
        optimizer_configuration,
        model_configuration,
        execution_configuration,
        configuration_sha256,
        source,
        payloads,
        descriptor_count,
        descriptor_sha256,
    )
    return payloads^
