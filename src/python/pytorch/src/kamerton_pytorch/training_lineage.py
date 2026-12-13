"""Bind fresh native training to the supplied weights and their initialization record."""

from kamerton_canonical.configuration import (
    ConfigurationRecord,
    derive_optimizer_state_compatibility,
    plan_parameter_shapes,
)
from kamerton_canonical.optimizer.neuron_reset.neuron_reset_ledger import (
    decode_neuron_reset_generation_ledger,
)
from kamerton_canonical.optimizer.state_persistence.state_artifact import (
    PayloadIdentity,
    decode_optimizer_state_artifact,
    optimizer_state_descriptor_limit,
)
from kamerton_canonical.runner.protocol.initialization_record import decode_initialization_record
from kamerton_canonical.runner.protocol.record_formats import TRAIN_INPUT_FORMATS
from kamerton_canonical.runner.protocol.request_records import ParsedRequest
from kamerton_canonical.tensorpack import TensorRecord
from kamerton_python_shared.initialization.values import HostParameter, parameter_fingerprint
from kamerton_python_shared.runner.session_wire import MAXIMUM_FRAME_BYTES
from kamerton_python_shared.training.state_records import (
    InitialStateFields,
    require_initial_parameter_join,
    require_initialization_lineage,
)

from .request_admission import ReadSource


def initial_generation(
    request: ParsedRequest,
    config: ConfigurationRecord,
    masters: tuple[TensorRecord, ...],
    read: ReadSource,
) -> str:
    references = {source.name: source for source in request.inputs}

    def metadata(role: str, maximum: int) -> bytes:
        source = references[role]
        if (source.contract_id, source.media_type) != TRAIN_INPUT_FORMATS[role]:
            raise ValueError(f"{role} has the wrong format")
        return read(source, maximum)

    descriptor_ref = references["optimizer_state"]
    descriptor = decode_optimizer_state_artifact(
        metadata("optimizer_state", optimizer_state_descriptor_limit("adamw32")),
        expected_byte_count=int(descriptor_ref.byte_count),
        expected_sha256=descriptor_ref.sha256,
    )
    if descriptor.optimizer_state_compatibility != derive_optimizer_state_compatibility(config):
        raise ValueError("optimizer state is incompatible with the training configuration")
    for identity, role in (
        (descriptor.state_tensorpack, "optimizer_state_tensorpack"),
        (descriptor.neuron_reset_generation_ledger, "neuron_reset_ledger"),
    ):
        member = references[role]
        if identity != PayloadIdentity(byte_count=int(member.byte_count), sha256=member.sha256):
            raise ValueError(f"optimizer descriptor does not bind {role}")
    init_ref = references["initialization_record"]
    initialization = decode_initialization_record(
        metadata("initialization_record", MAXIMUM_FRAME_BYTES),
        expected_byte_count=int(init_ref.byte_count),
        expected_sha256=init_ref.sha256,
    )
    plan = plan_parameter_shapes(config.model_configuration)
    ledger = decode_neuron_reset_generation_ledger(
        plan, metadata("neuron_reset_ledger", MAXIMUM_FRAME_BYTES)
    )
    if require_initialization_lineage(config, ledger, initialization, references, ValueError):
        raise ValueError("native PyTorch training does not accept reset history")
    records = {record.name: record for record in masters}
    if records.keys() != {part.name.canonical_name for part in plan}:
        raise ValueError("initial master inventory differs from the model")
    generation = parameter_fingerprint(
        tuple(HostParameter(part, records[part.name.canonical_name].payload) for part in plan)
    )
    # Native AdamW retains no imported state tensors; the fresh pack was already checked.
    fields: InitialStateFields[tuple[TensorRecord, ...], None, TensorRecord] = InitialStateFields(
        config, masters, descriptor, None, (), initialization, ledger
    )
    require_initial_parameter_join(fields, lambda: generation, references, ValueError)
    return generation
