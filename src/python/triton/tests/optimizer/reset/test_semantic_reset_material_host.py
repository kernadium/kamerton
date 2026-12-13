"""New backend-free controls for the family's semantic reset-request join."""

from dataclasses import replace
from typing import Any, cast

import pytest
from kamerton_canonical.configuration import ModelConfiguration
from kamerton_canonical.optimizer.ports import (
    OPTIMIZER_RESET_CONFIGURATION_IDENTITY,
    OptimizerResetMaterialRequest,
    OptimizerResetSelection,
    optimizer_reset_prng_semantics_id,
)
from kamerton_python_shared.neuron_reset.material import (
    ResetMaterialError,
    authenticate_material_request,
)


def _model() -> ModelConfiguration:
    return ModelConfiguration(
        input_width=2,
        model_width=2,
        intermediate_width=3,
        block_count=1,
        output_width=1,
        output_bias=False,
        rms_epsilon=1.0e-5,
    )


def _request() -> OptimizerResetMaterialRequest:
    return OptimizerResetMaterialRequest(
        configuration_identity=OPTIMIZER_RESET_CONFIGURATION_IDENTITY,
        configuration_digest="1" * 64,
        current_parameter_generation_id="2" * 64,
        parameter_seed_identity="0x0000000000000000",
        initialization_lineage_identity_sha256="3" * 64,
        selections=(
            OptimizerResetSelection(
                block_number=0,
                intermediate_index=1,
                update_cohort_ordinal=5,
                neuron_reset_generation=1,
            ),
        ),
        prng_semantics_id=optimizer_reset_prng_semantics_id(),
    )


class WhenTheFamilyResetLawIsAuthenticated:
    def should_keep_all_nonversion_authorities_when_the_named_law_matches(self) -> None:
        # Given: explicit configuration, state generation, lineage, seed and slice identities.
        request = _request()
        # When: the actual shared reader authenticates the source-owned semantic reset law.
        admitted = authenticate_material_request(_model(), "2" * 64, request)
        # Then: one existing law is used and no artifact or selection authority is replaced.
        assert admitted is request
        assert admitted.prng_semantics_id == "philox4x32_10_explicit_neuron_reset_v1"
        assert admitted.configuration_digest == "1" * 64
        assert admitted.initialization_lineage_identity_sha256 == "3" * 64
        assert admitted.selections[0].neuron_reset_generation == 1

    @pytest.mark.parametrize(
        "semantic_id",
        (
            pytest.param("unrecognized_reset_v1", id="unknown-law"),
            pytest.param("6" * 64, id="digest-is-not-law"),
            pytest.param("4", id="revision-is-not-law"),
            pytest.param(True, id="boolean-is-not-law"),
        ),
    )
    def should_refuse_before_any_material_read_when_the_law_is_not_exact(
        self,
        semantic_id: object,
    ) -> None:
        # Given: one otherwise unchanged request with a forged semantic identifier.
        request = replace(_request(), prng_semantics_id=cast(str, semantic_id))
        # When: the real shared request reader reaches semantic authentication.
        with pytest.raises(
            ResetMaterialError, match="material request PRNG identity differs"
        ) as error:
            authenticate_material_request(_model(), "2" * 64, request)
        # Then: the existing artifact refusal fires, not a default, alias, or hardware refusal.
        assert error.value.code == "invalid_artifact"

    @pytest.mark.parametrize(
        "unknown_field",
        (
            pytest.param("unknown_field_a", id="unknown-field-a"),
            pytest.param("unknown_field_b", id="unknown-field-b"),
        ),
    )
    def should_reject_unknown_fields_when_a_typed_request_is_constructed(
        self,
        unknown_field: str,
    ) -> None:
        # Given: an exact request and one undeclared keyword field.
        request = _request()
        # When: its dataclass constructor receives the unknown field.
        with pytest.raises(TypeError, match="unexpected keyword argument"):
            replace(request, **{unknown_field: cast(Any, "unknown_value")})
        # Then: the original object remains unchanged.
        assert request.prng_semantics_id == optimizer_reset_prng_semantics_id()
