"""Optimizer-owned reset request authority across an untrusted provider call."""

import hashlib
from dataclasses import dataclass, replace
from typing import BinaryIO, cast

import numpy as np
import pytest

from kamerton_canonical.configuration import plan_parameter_shapes
from kamerton_canonical.optimizer.artifact_ports import OptimizerBoundedByteSource
from kamerton_canonical.optimizer.cohorts import intermediate_update_cohort_ordinal
from kamerton_canonical.optimizer.neuron_reset import neuron_reset_material as reset_core
from kamerton_canonical.optimizer.neuron_reset.neuron_reset_material import (
    authenticate_reset_material_request,
    block_weight_names,
)
from kamerton_canonical.optimizer.ports import (
    OPTIMIZER_RESET_CONFIGURATION_IDENTITY,
    OPTIMIZER_RESET_PROVIDER_IDENTITY,
    OPTIMIZER_RESET_ROUTE_IDENTITY,
    OptimizerError,
    OptimizerParameterPlan,
    OptimizerResetMaterialError,
    OptimizerResetMaterialProviderPort,
    OptimizerResetMaterialRequest,
    OptimizerResetMaterialResult,
    OptimizerResetSelection,
    OptimizerResetSliceMaterial,
    OptimizerResetTensorMaterial,
    optimizer_parameter_specifications,
    optimizer_reset_prng_semantics_id,
)
from tests.neuron_reset import test_optimizer_reset_material_boundary as reset_support
from tests.optimizer_state.optimizer_state_codec_support import graph
from tests.optimizer_update.optimizer_bounded_source_support import BytesSource

_CURRENT_GENERATION = "a" * 64
_OTHER_GENERATION = "b" * 64


@dataclass(slots=True)
class _MutatingProvider:
    delegate: OptimizerResetMaterialProviderPort
    attempted_coordinate: tuple[int, int] | None = None

    def materialize_reset_material(
        self, request: OptimizerResetMaterialRequest
    ) -> OptimizerResetMaterialResult:
        selection = request.selections[0]
        mutated = replace(
            selection,
            intermediate_index=0,
            update_cohort_ordinal=selection.update_cohort_ordinal - 1,
        )
        object.__setattr__(request, "selections", (mutated,))
        self.attempted_coordinate = (mutated.block_number, mutated.intermediate_index)
        return self.delegate.materialize_reset_material(request)


class _TrackingSource:
    def __init__(self, delegate: OptimizerBoundedByteSource) -> None:
        self._delegate = delegate
        self.close_count = 0

    @property
    def byte_count(self) -> int:
        return self._delegate.byte_count

    def open_source(self) -> BinaryIO:
        return self._delegate.open_source()

    def close(self) -> None:
        self.close_count += 1
        self._delegate.close()


@dataclass(slots=True)
class _IncompleteSliceProvider:
    delegate: OptimizerResetMaterialProviderPort
    observed_sources: tuple[_TrackingSource, _TrackingSource] | None = None

    def materialize_reset_material(
        self, request: OptimizerResetMaterialRequest
    ) -> OptimizerResetMaterialResult:
        result = self.delegate.materialize_reset_material(request)
        materialized = result.slices[0]
        up_source = _TrackingSource(materialized.up_projection_row.little_endian_fp32_source)
        gate_source = _TrackingSource(materialized.gate_projection_row.little_endian_fp32_source)
        incomplete = object.__new__(OptimizerResetSliceMaterial)
        object.__setattr__(incomplete, "selection", materialized.selection)
        object.__setattr__(
            incomplete,
            "up_projection_row",
            replace(materialized.up_projection_row, little_endian_fp32_source=up_source),
        )
        object.__setattr__(
            incomplete,
            "gate_projection_row",
            replace(materialized.gate_projection_row, little_endian_fp32_source=gate_source),
        )
        self.observed_sources = (up_source, gate_source)
        return replace(result, slices=(incomplete,))


class WhenAProviderMutatesItsBorrowedRequest:
    def should_refuse_the_whole_transaction_against_the_pre_call_authority(self) -> None:
        # Given: a reset provider that mutates its borrowed request
        context = reset_support._context(applied=True)
        request = reset_support._request(context, selected_coordinates=((0, 1),))
        before = reset_support._state_snapshot(context, request)
        provider = _MutatingProvider(reset_support._provider(context[0], context[1]))

        # When: the transaction validates the provider's returned authority
        with pytest.raises(OptimizerResetMaterialError, match="echo the exact request"):
            reset_support._execute(context, request, provider)

        # Then: it refuses atomically against the immutable pre-call request
        assert provider.attempted_coordinate == (0, 0)
        assert request.selected_coordinates == ((0, 1),)
        assert reset_support._state_snapshot(context, request) == before


class WhenAProviderReturnsAnIncompleteExactSlice:
    def should_close_every_discovered_source_and_refuse_the_whole_transaction(self) -> None:
        # Given: a provider that returns an incomplete slice with discoverable sources
        context = reset_support._context(applied=True)
        request = reset_support._request(context)
        before = reset_support._state_snapshot(context, request)
        provider = _IncompleteSliceProvider(reset_support._provider(context[0], context[1]))

        # When: the transaction validates the returned reset material
        with pytest.raises(OptimizerResetMaterialError, match="slice must be complete"):
            reset_support._execute(context, request, provider)

        # Then: it refuses atomically after closing every discovered source
        assert provider.observed_sources is not None
        assert tuple(source.close_count for source in provider.observed_sources) == (1, 1)
        assert reset_support._state_snapshot(context, request) == before


def _plan() -> OptimizerParameterPlan:
    return plan_parameter_shapes(graph("adamw32"))


def _request() -> OptimizerResetMaterialRequest:
    parameter_plan = _plan()
    selection = OptimizerResetSelection(
        block_number=0,
        intermediate_index=0,
        update_cohort_ordinal=intermediate_update_cohort_ordinal(parameter_plan, 0, 0),
        neuron_reset_generation=1,
    )
    return OptimizerResetMaterialRequest(
        configuration_identity=OPTIMIZER_RESET_CONFIGURATION_IDENTITY,
        configuration_digest="c" * 64,
        current_parameter_generation_id=_CURRENT_GENERATION,
        parameter_seed_identity="0x0000000000000001",
        initialization_lineage_identity_sha256="d" * 64,
        selections=(selection,),
        prng_semantics_id=optimizer_reset_prng_semantics_id(),
    )


def _tensor_material() -> OptimizerResetTensorMaterial:
    payload = np.asarray((1.25, -2.5), dtype="<f4").tobytes()
    return OptimizerResetTensorMaterial(
        parameter_name="blocks.00000000.up_projection.weight",
        axis=0,
        fixed_index=0,
        extent=2,
        element_count=2,
        little_endian_fp32_source=BytesSource(payload),
        payload_sha256=hashlib.sha256(payload).hexdigest(),
    )


def _result(slices: tuple[OptimizerResetSliceMaterial, ...] = ()) -> OptimizerResetMaterialResult:
    request = _request()
    return OptimizerResetMaterialResult(
        request=request,
        provider_identity=OPTIMIZER_RESET_PROVIDER_IDENTITY,
        seed_identity=request.parameter_seed_identity,
        route_identity=OPTIMIZER_RESET_ROUTE_IDENTITY,
        initialization_lineage_identity_sha256=request.initialization_lineage_identity_sha256,
        slices=slices,
    )


class WhenResetRequestAuthoritiesAreMalformed:
    def should_refuse_a_foreign_request_record(self) -> None:
        # Given: an object outside the exact reset-request record type
        # When: request authentication begins
        # Then: no field is destructured from the foreign object
        with pytest.raises(
            OptimizerResetMaterialError, match="exact OptimizerResetMaterialRequest"
        ):
            authenticate_reset_material_request(
                parameter_plan=_plan(),
                current_parameter_generation_id=_CURRENT_GENERATION,
                request=cast(OptimizerResetMaterialRequest, object()),
            )

    @pytest.mark.parametrize(
        ("mutation", "message"),
        (
            pytest.param("configuration_identity", "configuration identity mismatch", id="config"),
            pytest.param("configuration_digest", "64-character lowercase", id="config_digest"),
            pytest.param("generation", "parameter generation mismatch", id="generation"),
            pytest.param("seed", "parameter seed identity is absent", id="seed"),
            pytest.param("lineage", "64-character lowercase", id="lineage"),
            pytest.param("prng_type", "PRNG semantics mismatch", id="prng-type"),
            pytest.param("prng_semantics", "PRNG semantics mismatch", id="prng-semantics"),
            pytest.param("selections", "nonempty tuple", id="selections"),
        ),
    )
    def should_refuse_each_invalid_external_authority(self, mutation: str, message: str) -> None:
        # Given: one valid request with exactly one malformed authority field
        request = _request()
        if mutation == "configuration_identity":
            malformed = replace(request, configuration_identity="foreign")
        elif mutation == "configuration_digest":
            malformed = replace(request, configuration_digest="C" * 64)
        elif mutation == "generation":
            malformed = replace(request, current_parameter_generation_id=_OTHER_GENERATION)
        elif mutation == "seed":
            malformed = replace(request, parameter_seed_identity="")
        elif mutation == "lineage":
            malformed = replace(request, initialization_lineage_identity_sha256="short")
        elif mutation == "prng_type":
            malformed = replace(request, prng_semantics_id=cast(str, True))
        elif mutation == "prng_semantics":
            malformed = replace(request, prng_semantics_id=_OTHER_GENERATION)
        else:
            malformed = replace(request, selections=())
        # When: the complete request is authenticated
        # Then: the named authority refuses before any provider material is read
        with pytest.raises(OptimizerResetMaterialError, match=message):
            authenticate_reset_material_request(
                parameter_plan=_plan(),
                current_parameter_generation_id=_CURRENT_GENERATION,
                request=malformed,
            )


class WhenResetSelectionsDoNotMatchTheParameterPlan:
    def should_refuse_a_missing_block_weight_triple(self) -> None:
        # Given: valid optimizer metadata and a block outside that inventory
        specifications = optimizer_parameter_specifications(_plan())
        # When: its weight names are requested
        # Then: missing metadata is explicit rather than guessed
        with pytest.raises(OptimizerError, match="lacks one block weight triple"):
            block_weight_names(specifications, 1)

    def should_refuse_an_incomplete_ordered_weight_triple(self) -> None:
        # Given: a block inventory with its gate projection descriptor removed
        specifications = tuple(
            specification
            for specification in optimizer_parameter_specifications(_plan())
            if specification.graph_role != "block_gate_projection_weight"
        )
        # When: the block index is constructed
        # Then: the incomplete ordered triple refuses as one unit
        with pytest.raises(OptimizerError, match="ordered block weight triple"):
            reset_core._block_weight_index(specifications)

    @pytest.mark.parametrize(
        ("mutation", "message"),
        (
            pytest.param("type", "exact OptimizerResetSelection", id="record_type"),
            pytest.param("order", "sorted and unique", id="ordering"),
            pytest.param("ordinal", "not derived", id="cohort_ordinal"),
            pytest.param("generation", "outside PRNG-001", id="generation"),
        ),
    )
    def should_refuse_each_invalid_selection_binding(self, mutation: str, message: str) -> None:
        # Given: one valid selection and one mutation of its closed binding
        selection = _request().selections[0]
        if mutation == "type":
            malformed = cast(OptimizerResetSelection, object())
            prior = None
        elif mutation == "order":
            malformed = selection
            prior = (selection.block_number, selection.intermediate_index)
        elif mutation == "ordinal":
            malformed = replace(selection, update_cohort_ordinal=1)
            prior = None
        else:
            malformed = replace(selection, neuron_reset_generation=0)
            prior = None
        # When: the optimizer binds the selection to its plan coordinate
        # Then: the invalid runtime record, order, ordinal, or generation refuses
        with pytest.raises(OptimizerResetMaterialError, match=message):
            reset_core._authenticate_selection(_plan(), malformed, prior)
