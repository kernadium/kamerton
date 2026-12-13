"""Authenticated optimizer-state state persistence."""

from kamerton_mojo.configuration import (
    ExecutionConfiguration,
    ModelConfiguration,
    OptimizerConfiguration,
    ParameterShapePlan,
)
from kamerton_mojo.optimizer.errors import (
    OptimizerStateError,
)
from kamerton_mojo.optimizer.parameter_source import (
    OptimizerParameterSource,
)
from kamerton_mojo.optimizer.persistence_types import (
    OptimizerStateAndLedger,
    OptimizerStateArtifactPayloads,
)
from kamerton_mojo.optimizer.state_support.state_factory import (
    _authenticate_parameter_source,
    _cohort_count,
    _plan,
    _preflight,
)
from kamerton_mojo.cryptography import (
    _digest_matches,
    _is_lowercase_sha256,
)
from kamerton_mojo.optimizer.state_support.state_compatibility import (
    _derive_compatibility,
    _require_compatible,
)
from kamerton_mojo.optimizer.state_support.state_descriptor_admission import (
    _decode_descriptor,
)
from kamerton_mojo.optimizer.state_support.state_ledger_admission import (
    _decode_ledger,
)
from kamerton_mojo.optimizer.state_support.state_record_admission import (
    _decode_state_tensorpack,
)


def _require_source_stable[
    SourceType: OptimizerParameterSource
](
    plan: ParameterShapePlan, source: SourceType, generation: String
) raises OptimizerStateError:
    if (
        source.parameter_count() != UInt64(plan.descriptor_count())
        or source.parameter_generation_id() != generation
    ):
        raise OptimizerStateError.parameter_source_changed


def load_state[
    SourceType: OptimizerParameterSource
](
    optimizer_configuration: OptimizerConfiguration,
    model_configuration: ModelConfiguration,
    execution_configuration: ExecutionConfiguration,
    configuration_sha256: String,
    source: SourceType,
    payloads: OptimizerStateArtifactPayloads,
    descriptor_byte_count: UInt64,
    descriptor_sha256: String,
) raises OptimizerStateError -> OptimizerStateAndLedger:
    """Authenticate every authority before returning one private state candidate."""

    if not _is_lowercase_sha256(configuration_sha256):
        raise OptimizerStateError.invalid_configuration_sha256
    if execution_configuration.master_data_type().identifier() != "fp32":
        raise OptimizerStateError.configuration
    var descriptor_bytes = payloads.descriptor_bytes()
    var descriptor = _decode_descriptor(
        descriptor_bytes, descriptor_byte_count, descriptor_sha256
    )
    var live_compatibility = _derive_compatibility(
        model_configuration, optimizer_configuration, execution_configuration
    )
    _require_compatible(
        descriptor.optimizer_state_compatibility, live_compatibility
    )
    var plan = _plan(model_configuration)
    var cohort_count = _cohort_count(model_configuration)
    var optimizer_variant = optimizer_configuration.optimizer_variant()
    _preflight(optimizer_variant, plan, cohort_count)
    var generation = _authenticate_parameter_source(plan, source)
    if not _digest_matches(descriptor.parameter_generation_id, generation):
        raise OptimizerStateError.parameter_generation_mismatch

    var state_bytes = payloads.state_tensorpack_bytes()
    if UInt64(len(state_bytes)) != descriptor.state_tensorpack.byte_count:
        raise OptimizerStateError.state_tensorpack_byte_count_mismatch
    var ledger_bytes = payloads.neuron_reset_generation_ledger_bytes()
    if (
        UInt64(len(ledger_bytes))
        != descriptor.neuron_reset_generation_ledger.byte_count
    ):
        raise OptimizerStateError.neuron_reset_ledger_byte_count_mismatch
    var ledger = _decode_ledger(
        model_configuration,
        ledger_bytes,
        descriptor.neuron_reset_generation_ledger,
    )
    var state = _decode_state_tensorpack(
        plan,
        optimizer_configuration,
        generation,
        cohort_count,
        state_bytes,
        descriptor.state_tensorpack,
    )
    _require_source_stable(plan, source, generation)
    var candidate = OptimizerStateAndLedger(state^, ledger^)
    candidate._source_configuration_sha256 = descriptor.configuration_sha256
    candidate._source_compatibility = descriptor.optimizer_state_compatibility
    return candidate^
