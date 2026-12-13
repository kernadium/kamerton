"""Canonical reset event bytes and generation projection encoding."""

from std.collections import (
    List,
)
from kamerton_mojo.optimizer.errors import (
    OptimizerStateError,
)
from kamerton_mojo.configuration.record_versions import (
    RecordConsumedVersions,
)
from kamerton_mojo.optimizer.reset.reset_event_types import (
    OptimizerResetEvent,
    OptimizerResetEventSlice,
)
from kamerton_mojo.optimizer.state_support.state_dump import (
    _encode_neuron_reset_ledger,
)
from kamerton_mojo.optimizer.state_support.state_payload_identity import (
    _hash,
)
from kamerton_mojo.optimizer.reset.reset_contract_values import (
    _MAXIMUM_MEMBER_BYTE_COUNT,
    _RESET_EVENT_SCHEMA,
)
from kamerton_mojo.optimizer.reset.reset_identity import (
    _append_text,
)
from kamerton_mojo.optimizer.reset.reset_internal_types import (
    _PreparedOptimizerResetEvidence,
)


def _append_event_slice(
    mut output: List[UInt8], value: OptimizerResetEventSlice
):
    var selection = value.selection()
    _append_text(output, '{"block_number":"')
    _append_text(output, String(selection.coordinate().block_number()))
    _append_text(output, '","intermediate_index":"')
    _append_text(output, String(selection.coordinate().intermediate_index()))
    _append_text(output, '","neuron_reset_generation":')
    _append_text(output, String(selection.neuron_reset_generation()))
    _append_text(
        output,
        ',"reset_slice_sha256":{"down_projection_column":"',
    )
    _append_text(output, value.down_projection_column_sha256())
    _append_text(output, '","gate_projection_row":"')
    _append_text(output, value.gate_projection_row_sha256())
    _append_text(output, '","up_projection_row":"')
    _append_text(output, value.up_projection_row_sha256())
    _append_text(output, '"},"update_cohort_ordinal":"')
    _append_text(output, String(selection.update_cohort_ordinal()))
    _append_text(output, '"}')


def _append_event_authorities(
    mut output: List[UInt8],
    action: String,
    initialization: String,
    optimizer: String,
    seed: String,
    policy: String,
    versions: RecordConsumedVersions,
):
    _append_text(output, '{"action_identity_sha256":"')
    _append_text(output, action)
    _append_text(output, '","file_format_versions":')
    _append_text(output, versions.file_format_versions)
    _append_text(output, ',"initialization_event_identity_sha256":"')
    _append_text(output, initialization)
    _append_text(output, '","optimizer_variant":"')
    _append_text(output, optimizer)
    _append_text(output, '","parameter_seed":"')
    _append_text(output, seed)
    _append_text(output, '","policy_identity_sha256":')
    if len(policy.as_bytes()) == 0:
        _append_text(output, "null")
    else:
        _append_text(output, '"')
        _append_text(output, policy)
        _append_text(output, '"')


def _append_event_continuity(
    mut output: List[UInt8],
    post_ledger: String,
    post_generation: String,
    pre_generation: String,
    pre_ledger: String,
    slices: List[OptimizerResetEventSlice],
    versions: RecordConsumedVersions,
):
    _append_text(
        output,
        ',"post_neuron_reset_generation_ledger_sha256":"',
    )
    _append_text(output, post_ledger)
    if len(post_generation.as_bytes()) != 0:
        _append_text(output, '","post_parameter_generation_id":"')
        _append_text(output, post_generation)
    _append_text(
        output,
        '","pre_neuron_reset_generation_ledger_sha256":"',
    )
    _append_text(output, pre_ledger)
    _append_text(output, '","pre_parameter_generation_id":"')
    _append_text(output, pre_generation)
    _append_text(output, '","protocol_versions":')
    _append_text(output, versions.protocol_versions)
    _append_text(output, ',"schema":"')
    _append_text(output, _RESET_EVENT_SCHEMA)
    _append_text(output, '","selected_slices":[')
    for index in range(len(slices)):
        if index != 0:
            output.append(UInt8(ord(",")))
        _append_event_slice(output, slices[index])
    _append_text(output, '],"spec_versions":')
    _append_text(output, versions.spec_versions)
    _append_text(output, "}")


def _require_event_extent(output: List[UInt8]) raises OptimizerStateError:
    if (
        UInt64(len(output)) == 0
        or UInt64(len(output)) > _MAXIMUM_MEMBER_BYTE_COUNT
    ):
        raise OptimizerStateError.payload_extent_out_of_bounds


def _encode_event(
    event: OptimizerResetEvent,
) raises OptimizerStateError -> List[UInt8]:
    var output = List[UInt8]()
    var versions = event.record_versions()
    try:
        versions.require_exact(versions.neuron_reset())
    except _:
        raise OptimizerStateError.invalid_reset_authority
    _append_event_authorities(
        output,
        event.action_identity_sha256(),
        event.initialization_event_identity_sha256(),
        event.optimizer_variant().identifier(),
        event.parameter_seed(),
        event.policy_identity_sha256(),
        versions,
    )
    var slices = List[OptimizerResetEventSlice]()
    for index in range(Int(event.selected_slice_count())):
        slices.append(event.selected_slice_at(UInt64(index)))
    _append_event_continuity(
        output,
        event.post_generation_ledger_sha256(),
        event.post_parameter_generation_id(),
        event.pre_parameter_generation_id(),
        event.pre_generation_ledger_sha256(),
        slices,
        versions,
    )
    _require_event_extent(output)
    return output^


def _encode_reset_generation_projection(
    prepared: _PreparedOptimizerResetEvidence,
) raises OptimizerStateError -> List[UInt8]:
    """Canonical fresh-event projection with post_parameter_generation_id KEY OMITTED.

    This is generation input, never a persisted event and never a null/dummy
    generation. All other members are the actual authenticated reset evidence.
    """
    var output = List[UInt8]()
    var authorities = prepared._authorities.copy()
    var versions = authorities.record_versions()
    try:
        versions.require_exact(versions.neuron_reset())
    except _:
        raise OptimizerStateError.invalid_reset_authority
    var ledger_payload = _encode_neuron_reset_ledger(
        prepared._model_configuration, prepared._advanced_ledger
    )
    var ledger_sha256 = _hash(ledger_payload)
    _append_event_authorities(
        output,
        authorities.action_identity_sha256(),
        authorities.initialization_event_identity_sha256(),
        prepared._optimizer_configuration.optimizer_variant().identifier(),
        authorities.parameter_seed_identity(),
        authorities.policy_identity_sha256(),
        versions,
    )
    _append_event_continuity(
        output,
        ledger_sha256,
        "",
        prepared._pre_parameter_generation_id,
        authorities.generation_ledger_sha256(),
        prepared._event_slices,
        versions,
    )
    _require_event_extent(output)
    return output^
