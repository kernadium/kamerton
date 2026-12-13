"""Permanent boundary, refusal, and byte KATs for optimizer reset material."""

import hashlib
import struct
from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import Literal, final

import numpy as np
import pytest

from kamerton_canonical.configuration import (
    ConfigurationRecord,
    ModelConfiguration,
    OptimizerConfiguration,
    OptimizerVariant,
    plan_parameter_shapes,
)
from kamerton_canonical.data_type import FloatTensor
from kamerton_canonical.engine import GradientRegistry, initialize_parameters, parameter_specs
from kamerton_canonical.optimizer.cohorts import ALL_COHORTS_ACTIVE
from kamerton_canonical.optimizer.neuron_reset.neuron_reset import (
    NeuronResetRequest,
    NeuronResetResult,
    OptimizerNeuronResetPorts,
    reset_neurons,
)
from kamerton_canonical.optimizer.neuron_reset.neuron_reset_ledger import (
    create_neuron_reset_generation_ledger_root,
    encode_neuron_reset_generation_ledger,
    neuron_reset_generation_ledger_sha256,
)
from kamerton_canonical.optimizer.ports import (
    OPTIMIZER_RESET_CONFIGURATION_IDENTITY,
    OptimizerResetMaterialError,
    OptimizerResetMaterialProviderPort,
    OptimizerResetMaterialRequest,
    OptimizerResetMaterialResult,
    optimizer_reset_prng_semantics_id,
)
from kamerton_canonical.optimizer.update.core import OptimizerState, OptimizerStepRequest
from kamerton_canonical.optimizer.update.transaction_generation import OptimizerOnlyContext
from kamerton_canonical.runner.artifacts.artifact_records import (
    optimizer_state_records,
    parameter_records,
)
from kamerton_canonical.runner.optimizer_composition.optimizer_composition import (
    apply_step,
    create_state,
)
from kamerton_canonical.runner.optimizer_composition.optimizer_registry_adapter import (
    canonical_optimizer_parameter_registry_port,
)
from kamerton_canonical.runner.optimizer_composition.optimizer_reset_material import (
    canonical_optimizer_reset_material_provider,
)
from kamerton_canonical.tensorpack import encode_tensorpack
from tests.configuration.configuration_authority_support import (
    authenticated_initialization_input,
    produced_configuration_authority,
    produced_initialization_record_authority,
    produced_optimizer_reset_authority,
)
from tests.neuron_reset.reset_configuration_support import reset_configuration_record
from tests.neuron_reset.reset_configuration_support import reset_graph as _graph
from tests.neuron_reset.reset_configuration_support import reset_optimizer as _optimizer
from tests.optimizer_update.optimizer_bounded_source_support import BytesSource, source_bytes

type _MalformedCase = Literal[
    "request_echo",
    "provider_identity",
    "seed_identity",
    "route_identity",
    "lineage_identity",
    "slice_inventory",
    "selection_binding",
    "tensor_metadata",
    "payload_byte_count",
    "payload_sha256",
    "nonfinite_payload",
]
type _Context = tuple[
    ModelConfiguration,
    OptimizerConfiguration,
    Mapping[str, FloatTensor],
    OptimizerState,
    bytes,
    str,
]

_ACTION_IDENTITY = "02" * 32
_SECOND_ACTION_IDENTITY = "03" * 32
_PARAMETER_SEED = 0x0123


def _configuration_record(
    graph: ModelConfiguration, optimizer: OptimizerConfiguration
) -> ConfigurationRecord:
    return reset_configuration_record(graph, optimizer, configuration_id="optimizer_reset_test")


def _constant_registry(graph: ModelConfiguration, value: float) -> dict[str, FloatTensor]:
    return {
        spec.name: np.full(spec.shape, value, dtype=np.float32) for spec in parameter_specs(graph)
    }


def _provider(
    graph: ModelConfiguration, optimizer: OptimizerConfiguration
) -> OptimizerResetMaterialProviderPort:
    configuration = _configuration_record(graph, optimizer)
    return canonical_optimizer_reset_material_provider(
        authority=produced_optimizer_reset_authority(configuration, _PARAMETER_SEED),
    )


def _context(*, applied: bool = False, q8: bool = False) -> _Context:
    graph = _graph(q8=q8)
    variant: OptimizerVariant = "hybrid_blockwise_adamw8bit" if q8 else "adamw32"
    optimizer = _optimizer(variant)
    parameters: Mapping[str, FloatTensor] = (
        _constant_registry(graph, 0.25)
        if q8
        else initialize_parameters(graph, authenticated_initialization_input(_PARAMETER_SEED))
    )
    state = create_state(
        graph_configuration=graph,
        optimizer_configuration=optimizer,
        parameter_registry=parameters,
    )
    if applied:
        stepped = apply_step(
            graph_configuration=graph,
            optimizer_configuration=optimizer,
            request=OptimizerStepRequest(
                phase_context=OptimizerOnlyContext(),
                parameter_registry=parameters,
                gradient_registry=GradientRegistry(
                    entries=_constant_registry(graph, 0.25),
                    source_parameter_generation_id=state.parameter_generation_id,
                ),
                optimizer_state=state,
                freeze_selection=ALL_COHORTS_ACTIVE,
            ),
        )
        parameters = stepped.parameter_registry
        state = stepped.optimizer_state
    _, _, initialization_digest = produced_initialization_record_authority(
        _configuration_record(graph, optimizer), _PARAMETER_SEED
    )
    root = create_neuron_reset_generation_ledger_root(initialization_digest)
    ledger_payload = encode_neuron_reset_generation_ledger(plan_parameter_shapes(graph), root)
    return (
        graph,
        optimizer,
        parameters,
        state,
        ledger_payload,
        neuron_reset_generation_ledger_sha256(ledger_payload),
    )


def _request(
    context: _Context,
    *,
    selected_coordinates: tuple[tuple[int, int], ...] = ((0, 1),),
    action_identity: str = _ACTION_IDENTITY,
) -> NeuronResetRequest:
    graph, optimizer, _, state, ledger_payload, ledger_sha256 = context
    configuration = _configuration_record(graph, optimizer)
    _, _, configuration_digest = produced_configuration_authority(configuration)
    _, _, initialization_digest = produced_initialization_record_authority(
        configuration, _PARAMETER_SEED
    )
    return NeuronResetRequest(
        configuration_identity=OPTIMIZER_RESET_CONFIGURATION_IDENTITY,
        configuration_digest=configuration_digest,
        current_parameter_generation_id=state.parameter_generation_id,
        parameter_seed_identity=f"0x{_PARAMETER_SEED:016x}",
        selected_coordinates=selected_coordinates,
        neuron_reset_generation_ledger_payload=ledger_payload,
        neuron_reset_generation_ledger_sha256=ledger_sha256,
        initialization_event_identity_sha256=initialization_digest,
        action_identity_sha256=action_identity,
        policy_identity_sha256=None,
        prng_semantics_id=optimizer_reset_prng_semantics_id(),
    )


def _execute(
    context: _Context,
    request: NeuronResetRequest,
    provider: OptimizerResetMaterialProviderPort,
) -> NeuronResetResult:
    graph, optimizer, parameters, state, *_ = context
    return reset_neurons(
        parameter_plan=plan_parameter_shapes(graph),
        optimizer_configuration=optimizer,
        current=(parameters, state),
        request=request,
        ports=OptimizerNeuronResetPorts(
            parameter_registry_port=canonical_optimizer_parameter_registry_port(),
            reset_material_provider=provider,
        ),
    )


def _state_snapshot(context: _Context, request: NeuronResetRequest) -> tuple[bytes, ...]:
    graph = context[0]
    return (
        *(tensor.tobytes(order="C") for tensor in context[2].values()),
        encode_tensorpack(optimizer_state_records(graph, context[3])),
        request.neuron_reset_generation_ledger_payload,
    )


def _fingerprints(
    graph: ModelConfiguration, result: NeuronResetResult
) -> tuple[str, str, str, str, str]:
    return (
        hashlib.sha256(
            encode_tensorpack(parameter_records(graph, result.parameter_registry))
        ).hexdigest(),
        hashlib.sha256(
            encode_tensorpack(optimizer_state_records(graph, result.optimizer_state))
        ).hexdigest(),
        result.optimizer_state.parameter_generation_id,
        result.neuron_reset_generation_ledger_sha256,
        result.event_sha256,
    )


def _malformed_identity_result(
    result: OptimizerResetMaterialResult,
    case: _MalformedCase,
) -> OptimizerResetMaterialResult | None:
    request = result.request
    if case == "request_echo":
        return replace(result, request=replace(request, configuration_digest="ff" * 32))
    if case == "provider_identity":
        return replace(result, provider_identity="foreign-provider")
    if case == "seed_identity":
        return replace(result, seed_identity="0x0000000000000000")
    if case == "route_identity":
        return replace(result, route_identity="foreign-route")
    if case == "lineage_identity":
        return replace(result, initialization_lineage_identity_sha256="ff" * 32)
    return None


def _malformed_result(
    result: OptimizerResetMaterialResult, case: _MalformedCase
) -> OptimizerResetMaterialResult:
    identity_result = _malformed_identity_result(result, case)
    if identity_result is not None:
        return identity_result
    first_slice = result.slices[0]
    up = first_slice.up_projection_row
    if case == "slice_inventory":
        malformed = replace(result, slices=())
    elif case == "selection_binding":
        bad_selection = replace(
            first_slice.selection,
            neuron_reset_generation=(first_slice.selection.neuron_reset_generation + 1),
        )
        malformed = replace(result, slices=(replace(first_slice, selection=bad_selection),))
    else:
        if case == "tensor_metadata":
            bad_up = replace(up, parameter_name="foreign.weight")
        elif case == "payload_byte_count":
            payload = source_bytes(up.little_endian_fp32_source)[:-4]
            bad_up = replace(
                up,
                little_endian_fp32_source=BytesSource(payload),
                payload_sha256=hashlib.sha256(payload).hexdigest(),
            )
        elif case == "payload_sha256":
            bad_up = replace(up, payload_sha256="ff" * 32)
        else:
            payload = (
                struct.pack("<f", float("nan")) + source_bytes(up.little_endian_fp32_source)[4:]
            )
            bad_up = replace(
                up,
                little_endian_fp32_source=BytesSource(payload),
                payload_sha256=hashlib.sha256(payload).hexdigest(),
            )
        malformed = replace(result, slices=(replace(first_slice, up_projection_row=bad_up),))
    return malformed


@final
@dataclass(slots=True)
class _CapturingProvider:
    delegate: OptimizerResetMaterialProviderPort
    observed_request: OptimizerResetMaterialRequest | None = None
    observed_result: OptimizerResetMaterialResult | None = None

    def materialize_reset_material(
        self, request: OptimizerResetMaterialRequest
    ) -> OptimizerResetMaterialResult:
        self.observed_request = request
        result = self.delegate.materialize_reset_material(request)
        self.observed_result = result
        return result


@final
@dataclass(frozen=True, slots=True)
class _MalformedProvider:
    delegate: OptimizerResetMaterialProviderPort
    case: _MalformedCase

    def materialize_reset_material(
        self, request: OptimizerResetMaterialRequest
    ) -> OptimizerResetMaterialResult:
        return _malformed_result(self.delegate.materialize_reset_material(request), self.case)


class WhenAnAuthenticatedFreshLedgerOmitsTheSelectedCoordinate:
    def should_derive_next_one_without_exposing_prior_state_to_the_provider(self) -> None:
        # Given: an authenticated fresh ledger and a provider that records its exact request
        context = _context()
        graph = context[0]
        provider = _CapturingProvider(_provider(graph, context[1]))

        # When: the absent coordinate is reset
        _execute(context, _request(context), provider)

        # Then: authenticated absence means local prior zero and provider-visible next one
        assert provider.observed_request is not None
        assert provider.observed_result is not None
        assert provider.observed_result.request == provider.observed_request
        assert provider.observed_result.request is not provider.observed_request
        assert (
            provider.observed_request.initialization_lineage_identity_sha256
            == produced_initialization_record_authority(
                _configuration_record(graph, context[1]), _PARAMETER_SEED
            )[2]
        )
        assert (
            provider.observed_result.initialization_lineage_identity_sha256
            == provider.observed_request.initialization_lineage_identity_sha256
        )
        selection = provider.observed_request.selections[0]
        assert not hasattr(selection, "prior_neuron_reset_generation")
        assert selection.neuron_reset_generation == 1


class WhenAResetMaterialProviderReturnsMalformedEvidence:
    @pytest.mark.parametrize(
        "case",
        (
            "request_echo",
            "provider_identity",
            "seed_identity",
            "route_identity",
            "lineage_identity",
            "slice_inventory",
            "selection_binding",
            "tensor_metadata",
            "payload_byte_count",
            "payload_sha256",
            "nonfinite_payload",
        ),
        ids=(
            "wrong_request_echo",
            "wrong_provider_identity",
            "wrong_seed_identity",
            "wrong_route_identity",
            "wrong_lineage_identity",
            "wrong_slice_inventory",
            "wrong_selection_binding",
            "wrong_tensor_metadata",
            "wrong_payload_byte_count",
            "wrong_payload_sha256",
            "nonfinite_payload",
        ),
    )
    def should_refuse_before_mutating_any_borrowed_state(self, case: _MalformedCase) -> None:
        # Given: one provider result with a malformed binding, inventory, metadata, or byte field
        context = _context(applied=True)
        graph = context[0]
        request = _request(context)
        before = _state_snapshot(context, request)
        provider = _MalformedProvider(
            _provider(graph, context[1]),
            case,
        )

        # When: the optimizer authenticates the complete result before decoding or mutation
        # Then: it refuses and every borrowed input byte remains unchanged
        with pytest.raises(OptimizerResetMaterialError):
            _execute(context, request, provider)
        assert _state_snapshot(context, request) == before
