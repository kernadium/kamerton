"""Exact-current-field refusal for the canonical optimizer reset provider."""

from dataclasses import replace
from typing import cast

import pytest

from kamerton_canonical.optimizer.neuron_reset import neuron_reset_material as reset_core
from kamerton_canonical.optimizer.neuron_reset.neuron_reset_material import (
    authenticate_and_decode_reset_material,
)
from kamerton_canonical.optimizer.ports import (
    OptimizerResetMaterialError,
    OptimizerResetMaterialRequest,
    OptimizerResetMaterialResult,
    OptimizerResetSliceMaterial,
    OptimizerResetTensorMaterial,
    optimizer_parameter_specifications,
)
from kamerton_canonical.runner.optimizer_composition.optimizer_reset_material import (
    OptimizerResetAuthority,
    canonical_optimizer_reset_material_provider,
)
from tests.configuration.configuration_authority_support import produced_optimizer_reset_authority
from tests.neuron_reset.test_optimizer_reset_request_authority import (
    _CURRENT_GENERATION,
    _plan,
    _request,
    _result,
    _tensor_material,
)
from tests.optimizer_state.optimizer_state_codec_support import (
    configuration_record,
    graph,
    optimizer,
)


class WhenTheResetProviderReceivesAnIncompleteExactRequest:
    def should_refuse_before_accessing_generation_or_sampling(self) -> None:
        # Given: an authenticated configuration provider and an exact request with missing slots
        configuration = graph("adamw32")
        optimizer_configuration = optimizer("adamw32")
        record = configuration_record(configuration, optimizer_configuration)
        provider = canonical_optimizer_reset_material_provider(
            authority=produced_optimizer_reset_authority(record),
        )

        # When: the forged request reaches the provider entry
        # Then: a typed reset refusal replaces an AttributeError leak
        with pytest.raises(
            OptimizerResetMaterialError, match="complete OptimizerResetMaterialRequest"
        ):
            provider.materialize_reset_material(object.__new__(OptimizerResetMaterialRequest))


class WhenResetAuthorityIsPresented:
    def should_refuse_a_foreign_record_before_configuration_decoding(self) -> None:
        # Given: an object outside the exact joined reset-authority type
        # When: provider composition authenticates its byte authorities
        # Then: it refuses before attempting to decode either payload
        with pytest.raises(OptimizerResetMaterialError, match="exact OptimizerResetAuthority"):
            canonical_optimizer_reset_material_provider(
                authority=cast(OptimizerResetAuthority, object()),
            )

    def should_refuse_an_incomplete_exact_record_before_payload_access(self) -> None:
        # Given: an exact aggregate allocated without its required authority fields
        # When: provider composition snapshots that aggregate
        # Then: it translates the missing slots to its typed boundary error
        with pytest.raises(OptimizerResetMaterialError, match="complete OptimizerResetAuthority"):
            canonical_optimizer_reset_material_provider(
                authority=object.__new__(OptimizerResetAuthority),
            )


class WhenResetTensorMetadataIsMalformed:
    def should_refuse_a_foreign_tensor_material_record(self) -> None:
        # Given: an object outside the exact reset-tensor material type
        # When: tensor metadata authentication begins
        # Then: no provider payload is opened
        with pytest.raises(OptimizerResetMaterialError, match="exact OptimizerResetTensorMaterial"):
            reset_core._decode_tensor_material(
                object(),
                expected_parameter_name="parameter",
                expected_axis=0,
                expected_fixed_index=0,
                expected_extent=2,
            )

    @pytest.mark.parametrize(
        ("field", "message"),
        (
            pytest.param("axis", "fixed axis mismatch", id="axis"),
            pytest.param("fixed_index", "fixed index mismatch", id="fixed_index"),
            pytest.param("extent", "extent or element count mismatch", id="extent"),
        ),
    )
    def should_refuse_each_inconsistent_tensor_coordinate(self, field: str, message: str) -> None:
        # Given: valid bounded material with one inconsistent coordinate field
        material = _tensor_material()
        if field == "axis":
            malformed = replace(material, axis=1)
        elif field == "fixed_index":
            malformed = replace(material, fixed_index=1)
        else:
            malformed = replace(material, extent=3)
        # When: the tensor slice is decoded against its expected coordinate
        # Then: metadata refuses before source decoding
        with pytest.raises(OptimizerResetMaterialError, match=message):
            reset_core._decode_tensor_material(
                malformed,
                expected_parameter_name=material.parameter_name,
                expected_axis=0,
                expected_fixed_index=0,
                expected_extent=2,
            )


class WhenResetProviderResultsAreMalformed:
    def should_refuse_a_foreign_result_record(self) -> None:
        # Given: a valid request and an object outside the exact result record
        request = _request()
        # When: result authentication begins
        # Then: source discovery cannot launder the foreign object
        with pytest.raises(OptimizerResetMaterialError, match="exact OptimizerResetMaterialResult"):
            authenticate_and_decode_reset_material(
                parameter_plan=_plan(),
                current_parameter_generation_id=_CURRENT_GENERATION,
                specifications=optimizer_parameter_specifications(_plan()),
                request=request,
                result=cast(OptimizerResetMaterialResult, object()),
            )

    def should_refuse_a_foreign_slice_record(self) -> None:
        # Given: an exact result whose sole slice has a foreign runtime type
        request = _request()
        result = replace(_result(), slices=(cast(OptimizerResetSliceMaterial, object()),))
        # When: the ordered result inventory is decoded
        # Then: the foreign slice refuses before tensor access
        with pytest.raises(OptimizerResetMaterialError, match="exact OptimizerResetSliceMaterial"):
            reset_core._decode_result_slices((), request, result)

    def should_refuse_a_slice_whose_block_is_absent_from_provider_metadata(self) -> None:
        # Given: an exact slice record but no matching provider weight inventory
        request = _request()
        foreign_tensor = cast(OptimizerResetTensorMaterial, object())
        slice_material = OptimizerResetSliceMaterial(
            selection=request.selections[0],
            up_projection_row=foreign_tensor,
            gate_projection_row=foreign_tensor,
            down_projection_column=foreign_tensor,
        )
        result = replace(_result(), slices=(slice_material,))
        # When: result decoding resolves the selected block
        # Then: missing block metadata refuses before any tensor field is touched
        with pytest.raises(OptimizerResetMaterialError, match="block inventory mismatch"):
            reset_core._decode_result_slices((), request, result)
