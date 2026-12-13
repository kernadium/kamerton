"""Given/When/Then host-boundary tests for Triton graph forward admission."""

from __future__ import annotations

from typing import cast

import pytest
import torch

from kamerton_triton._internal import torch_backend
from kamerton_triton.configuration import NumericDataType
from kamerton_triton.data_type import (
    NormalizedLayoutTransform,
    TensorView,
    TensorViewClass,
)
from kamerton_triton.engine import (
    ActivationCache,
    ForwardResult,
    GraphForwardError,
    GraphForwardErrorCode,
    ParameterRegistry,
    forward,
)
from tests.engine.graph.graph_forward_test_support import admitted_graph_configuration


class WhenGraphForwardAuthenticatesItsHostBoundary:
    def should_refuse_stale_configuration_before_other_inputs(self) -> None:
        # Given: authenticated bytes whose retained configuration identity is later changed
        configuration = admitted_graph_configuration()
        object.__setattr__(configuration, "configuration_sha256", "0" * 64)

        # When: engine.forward reauthenticates configuration bytes before graph admission
        with pytest.raises(GraphForwardError) as captured:
            forward(
                configuration,
                cast(ParameterRegistry, object()),
                cast(TensorView, object()),
                batch_identity="batch_0001",
            )

        # Then: no parameter, batch, input, or kernel route masks the typed refusal
        assert captured.value.code is GraphForwardErrorCode.INVALID_CONFIGURATION

    @pytest.mark.parametrize(
        "compute_dtype",
        (pytest.param(NumericDataType.FP16, id="fp16"),),
    )
    def should_refuse_unimplemented_numeric_routes_before_registry_authentication(
        self,
        compute_dtype: NumericDataType,
    ) -> None:
        # Given: an admitted execution tuple outside the FP32/bf16 graph routes
        configuration = admitted_graph_configuration(
            compute_dtype=compute_dtype,
        )

        # When: graph execution resolves its numeric route
        with pytest.raises(GraphForwardError) as captured:
            forward(
                configuration,
                cast(ParameterRegistry, object()),
                cast(TensorView, object()),
                batch_identity="batch_0001",
            )

        # Then: unsupported execution is explicit and no forged registry is inspected
        assert captured.value.code is GraphForwardErrorCode.UNSUPPORTED_EXECUTION_ROUTE

    def should_refuse_invalid_batch_identity_before_registry_authentication(self) -> None:
        # Given: an authentic supported configuration and a noncanonical batch identity
        configuration = admitted_graph_configuration()

        # When: graph scope admission occurs before registry or input borrowing
        with pytest.raises(GraphForwardError) as captured:
            forward(
                configuration,
                cast(ParameterRegistry, object()),
                cast(TensorView, object()),
                batch_identity="contains whitespace",
            )

        # Then: the batch grammar has its own stable engine refusal
        assert captured.value.code is GraphForwardErrorCode.INVALID_BATCH_IDENTITY

    @pytest.mark.parametrize(
        "registry",
        (
            pytest.param(object(), id="foreign_object"),
            pytest.param(object.__new__(ParameterRegistry), id="incomplete_exact_type"),
        ),
    )
    def should_refuse_forged_parameter_registry_before_input_or_kernel(
        self,
        registry: object,
    ) -> None:
        # Given: supported configuration and a foreign or incomplete parameter registry
        configuration = admitted_graph_configuration()

        # When: the complete configuration-owned parameter plan is reauthenticated
        with pytest.raises(GraphForwardError) as captured:
            forward(
                configuration,
                cast(ParameterRegistry, registry),
                cast(TensorView, object()),
                batch_identity="batch_0001",
            )

        # Then: no graph kernel sees a partial or forged registry
        assert captured.value.code is GraphForwardErrorCode.INVALID_PARAMETER_REGISTRY


class WhenGraphForwardTypesAreUsedOutsideTheirAuthority:
    def should_refuse_public_construction_of_engine_owned_results(self) -> None:
        # Given: the two values whose authority begins only after a complete forward operation

        # When: callers obtain both constructors without engine authority
        constructors = (ActivationCache, ForwardResult)

        # Then: neither value has a caller-accessible construction route
        for constructor in constructors:
            with pytest.raises(TypeError):
                constructor()

    def should_preserve_storage_when_rank_two_parameter_view_is_transposed(self) -> None:
        # Given: a non-square contiguous tensor admitted on a host device
        tensor = torch.arange(12, dtype=torch.float32).reshape(3, 4)
        view = torch_backend.admit_tensor(tensor, NormalizedLayoutTransform.identity(2))

        # When: the projection adapter derives its logical right-hand operand
        transposed = torch_backend.transpose_rank_two(view)
        round_trip = torch_backend.transpose_rank_two(transposed)

        # Then: shape/provenance compose and round-trip without allocation or materialization
        assert transposed.descriptor.shape_dimensions == (4, 3)
        assert transposed.view_class is TensorViewClass.TRANSPOSED_OR_PERMUTED_ZERO_OFFSET
        assert transposed.descriptor.storage_identity == view.descriptor.storage_identity
        assert round_trip.descriptor.shape_dimensions == (3, 4)
        assert round_trip.descriptor.transform.is_identity
        assert round_trip.descriptor.storage_identity == view.descriptor.storage_identity
