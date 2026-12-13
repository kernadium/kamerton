"""Authenticate reset evidence and bind complete event and ledger receipts."""

from std.collections import (
    List,
)
from kamerton_mojo.configuration import (
    AuthenticatedInitializationInput,
    GraphParameterRole,
    ModelConfiguration,
    OptimizerConfiguration,
    ParameterShapePlan,
)
from kamerton_mojo.cryptography import _u32_list_le_bytes
from kamerton_mojo.optimizer.errors import (
    OptimizerStateError,
)
from kamerton_mojo.optimizer.persistence_types import (
    NeuronResetGenerationLedger,
)
from kamerton_mojo.optimizer.reset.reset_authority_types import (
    OptimizerResetRequest,
)
from kamerton_mojo.optimizer.reset.reset_event_types import (
    OptimizerResetEvidence,
    OptimizerResetEvent,
    OptimizerResetEventSlice,
)
from kamerton_mojo.optimizer.reset.reset_material_types import (
    OptimizerResetMaterialResult,
)
from kamerton_mojo.optimizer.state_support.state_dump import (
    _encode_neuron_reset_ledger,
)
from kamerton_mojo.optimizer.state_support.state_factory import (
    _plan,
)
from kamerton_mojo.cryptography import (
    _digest_matches,
    _is_lowercase_sha256,
)
from kamerton_mojo.optimizer.state_support.state_payload_identity import (
    _hash,
)
from kamerton_mojo.optimizer.reset.reset_contract_values import (
    _RESET_SLICE_DOMAIN,
)
from kamerton_mojo.optimizer.reset.reset_identity import (
    _append_text,
)
from kamerton_mojo.optimizer.reset.reset_admission import (
    _advance_ledger,
    _authenticate_continuity_authorities,
)
from kamerton_mojo.optimizer.reset.reset_internal_types import (
    _AuthenticatedResetSlice,
    _PreparedOptimizerResetEvidence,
)
from kamerton_mojo.optimizer.reset.reset_material_admission import (
    _material_request,
    _block_descriptor,
    _authenticate_material_result,
)
from kamerton_mojo.optimizer.reset.reset_event_encoding import (
    _encode_event,
    _encode_reset_generation_projection,
)


def _slice_hash(
    parameter_name: String, values: List[UInt32]
) raises OptimizerStateError -> String:
    var message = List[UInt8]()
    _append_text(message, _RESET_SLICE_DOMAIN)
    message.append(UInt8(0))
    _append_text(message, parameter_name)
    message.append(UInt8(0))
    _append_text(message, "fp32")
    message.append(UInt8(0))
    _append_text(message, String(len(values)))
    message.append(UInt8(0))
    message.extend(_u32_list_le_bytes(values))
    return _hash(message)


def _event_slices(
    plan: ParameterShapePlan, slices: List[_AuthenticatedResetSlice]
) raises OptimizerStateError -> List[OptimizerResetEventSlice]:
    var result = List[OptimizerResetEventSlice](capacity=len(slices))
    for index in range(len(slices)):
        var up = _block_descriptor(
            plan,
            slices[index].selection.coordinate(),
            UInt64(1),
            GraphParameterRole.block_up_projection_weight,
        )
        var gate = _block_descriptor(
            plan,
            slices[index].selection.coordinate(),
            UInt64(2),
            GraphParameterRole.block_gate_projection_weight,
        )
        var down = _block_descriptor(
            plan,
            slices[index].selection.coordinate(),
            UInt64(3),
            GraphParameterRole.block_down_projection_weight,
        )
        result.append(
            OptimizerResetEventSlice(
                _selection=slices[index].selection,
                _up_projection_row_sha256=_slice_hash(
                    up.canonical_name(),
                    slices[index].up_projection_row,
                ),
                _gate_projection_row_sha256=_slice_hash(
                    gate.canonical_name(),
                    slices[index].gate_projection_row,
                ),
                _down_projection_column_sha256=_slice_hash(
                    down.canonical_name(),
                    slices[index].down_projection_column,
                ),
            )
        )
    return result^


def _prepare_reset_evidence(
    optimizer_configuration: OptimizerConfiguration,
    model_configuration: ModelConfiguration,
    initialization_input: AuthenticatedInitializationInput,
    expected_configuration_sha256: String,
    current_parameter_generation_id: String,
    current_ledger: NeuronResetGenerationLedger,
    current_ledger_payload: List[UInt8],
    current_ledger_sha256: String,
    request: OptimizerResetRequest,
    result: OptimizerResetMaterialResult,
) raises OptimizerStateError -> _PreparedOptimizerResetEvidence:
    """Authenticate ledger, action, selection, and material before device work."""

    var optimizer_variant_identifier = (
        optimizer_configuration.optimizer_variant().identifier()
    )
    _authenticate_continuity_authorities(
        model_configuration,
        initialization_input,
        expected_configuration_sha256,
        current_parameter_generation_id,
        optimizer_variant_identifier,
        current_ledger.initialization_event_identity_sha256(),
        current_ledger,
        current_ledger_payload,
        current_ledger_sha256,
        request,
    )
    var advanced = _advance_ledger(model_configuration, current_ledger, request)
    var material_request = _material_request(request, advanced.selections)
    var plan = _plan(model_configuration)
    var slices = _authenticate_material_result(
        model_configuration, plan, material_request, result
    )
    var event_slices = _event_slices(plan, slices)
    var authorities = request.authorities()
    var advanced_ledger = advanced.ledger.copy()
    return _PreparedOptimizerResetEvidence(
        material_request^,
        advanced_ledger^,
        event_slices^,
        authorities^,
        optimizer_configuration,
        model_configuration,
        current_parameter_generation_id,
    )


def _derive_reset_generation(
    prepared: _PreparedOptimizerResetEvidence,
) raises OptimizerStateError -> String:
    """Existing family generation recipe, independent of parameter bytes."""
    var generation_input = List[UInt8]()
    _append_text(generation_input, "kamerton-mojo-reset-generation-v1")
    generation_input.append(UInt8(0))
    var projection = _encode_reset_generation_projection(prepared)
    for byte in projection:
        generation_input.append(byte)
    return _hash(generation_input)


def _complete_reset_evidence(
    prepared: _PreparedOptimizerResetEvidence,
    post_parameter_generation_id: String,
) raises OptimizerStateError -> OptimizerResetEvidence:
    """Bind a device generation receipt into canonical ledger/event evidence."""

    if not _is_lowercase_sha256(
        post_parameter_generation_id
    ) or _digest_matches(
        prepared._pre_parameter_generation_id,
        post_parameter_generation_id,
    ):
        raise OptimizerStateError.parameter_generation_unchanged
    var ledger = prepared._advanced_ledger.copy()
    var ledger_payload = _encode_neuron_reset_ledger(
        prepared._model_configuration, ledger
    )
    var ledger_sha256 = _hash(ledger_payload)
    var slices = List[OptimizerResetEventSlice](
        capacity=len(prepared._event_slices)
    )
    for reset_slice in prepared._event_slices:
        slices.append(reset_slice)
    var authorities = prepared._authorities.copy()
    var event = OptimizerResetEvent(
        authorities.action_identity_sha256(),
        authorities.initialization_event_identity_sha256(),
        authorities.policy_identity_sha256(),
        authorities.parameter_seed_identity(),
        prepared._optimizer_configuration.optimizer_variant(),
        slices,
        prepared._pre_parameter_generation_id,
        post_parameter_generation_id,
        authorities.generation_ledger_sha256(),
        ledger_sha256,
        authorities.record_versions(),
    )
    var event_payload = _encode_event(event)
    var event_sha256 = _hash(event_payload)
    return OptimizerResetEvidence(
        ledger^,
        ledger_payload,
        ledger_sha256,
        event^,
        event_payload,
        event_sha256,
    )
