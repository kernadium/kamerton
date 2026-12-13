"""CPU native-view controls for shared private fields, not numerical graph qualification."""

from dataclasses import FrozenInstanceError

import pytest
from kamerton_python_shared.graph.records import (
    BackwardComputationRecord,
    BlockBackwardRecord,
    BlocksBackwardRecord,
    FinalNormalizationBackwardRecord,
    InputProjectionBackwardRecord,
    OutputHeadBackwardRecord,
    ProjectionBackwardRecord,
    SelectedLossBackwardRecord,
    project_gradient_candidates,
)
from optimizer.state.optimizer_state_test_support import _fixture_view

from engine.parameters.initialization_test_support import initialization_configuration
from kamerton_jax.data_type import ElementDataType
from kamerton_jax.engine.parameters.gradient_registry import (
    GradientRegistryAuthenticationError,
    _GradientRegistryCandidate,
)


class WhenPrivateGraphRecordsReuseFamilyFields:
    def should_retain_exact_view_owners_when_private_records_use_one_family_implementation(
        self,
    ) -> None:
        # Given: two actual CPU-native views and private, unsealed family data records.
        first_view = _fixture_view((2, 2), ElementDataType.FP32)
        second_view = _fixture_view((2, 2), ElementDataType.FP32)
        selected_loss = SelectedLossBackwardRecord(first_view, second_view)
        output_head = OutputHeadBackwardRecord(first_view, second_view, None)
        final_normalization = FinalNormalizationBackwardRecord(first_view, second_view)
        projection = ProjectionBackwardRecord(first_view, second_view)
        block = BlockBackwardRecord(3, first_view, second_view, first_view, second_view, first_view)
        blocks = BlocksBackwardRecord(first_view, (block,))
        input_projection = InputProjectionBackwardRecord(first_view, second_view)

        # When: the complete result joins the same private records, with no conversion.
        computation = BackwardComputationRecord(
            selected_loss, output_head, final_normalization, blocks, input_projection
        )

        # Then: fields preserve native ownership/order without redundant nominal subclasses.
        assert selected_loss.loss is first_view and selected_loss.output_gradient is second_view
        assert output_head.normalized_gradient is first_view and output_head.bias_gradient is None
        assert final_normalization.normalization_scale_gradient is second_view
        assert projection.input_gradient is first_view and projection.weight_gradient is second_view
        assert block.block_number == 3 and block.gate_projection_weight_gradient is second_view
        assert blocks.blocks == (block,) and blocks.blocks[0] is block
        assert input_projection.input_gradient is first_view
        assert computation.selected_loss is selected_loss and computation.blocks is blocks
        for record in (
            selected_loss,
            output_head,
            final_normalization,
            projection,
            block,
            blocks,
            input_projection,
            computation,
        ):
            assert type(record).__module__ == "kamerton_python_shared.graph.records"
            assert not hasattr(record, "__dict__")
        with pytest.raises(FrozenInstanceError):
            computation.blocks = (  # type: ignore[misc] # negative control: frozen field
                BlocksBackwardRecord(second_view, ())
            )


class WhenOwnedGradientCandidatesAreProjected:
    @pytest.mark.parametrize(
        ("configured_bias", "captured_bias", "refusal_message"),
        (
            pytest.param(False, False, None, id="biasless-owned-gradients"),
            pytest.param(True, True, None, id="biased-owned-gradients"),
            pytest.param(
                True, False, "configured output bias gradient is absent", id="missing-bias"
            ),
            pytest.param(
                False, True, "biasless graph produced a bias gradient", id="unexpected-bias"
            ),
        ),
    )
    def should_preserve_native_gradient_views_and_closed_registry_order(
        self, configured_bias: bool, captured_bias: bool, refusal_message: str | None
    ) -> None:
        # Given: actual CPU-native views in retained private role records, not numerical fixtures.
        view = _fixture_view((1, 1), ElementDataType.FP32)
        model = initialization_configuration(output_bias=configured_bias).model_configuration
        computation = BackwardComputationRecord(
            SelectedLossBackwardRecord(view, view),
            OutputHeadBackwardRecord(view, view, view if captured_bias else None),
            FinalNormalizationBackwardRecord(view, view),
            BlocksBackwardRecord(view, (BlockBackwardRecord(0, view, view, view, view, view),)),
            InputProjectionBackwardRecord(view, view),
        )
        # When: the native entry projects the captured roles through the single family owner.
        if refusal_message is not None:
            with pytest.raises(GradientRegistryAuthenticationError) as caught:
                project_gradient_candidates(
                    model,
                    computation,
                    _GradientRegistryCandidate,
                    GradientRegistryAuthenticationError,
                )
            # Then: missing or unexpected bias retains the native refusal and exact message.
            assert str(caught.value) == refusal_message
        else:
            candidates = project_gradient_candidates(
                model, computation, _GradientRegistryCandidate, GradientRegistryAuthenticationError
            )
            # The successful case retains every native view in registry order without conversion.
            expected = (
                "input_projection.weight",
                "blocks.00000000.normalization_scale",
                "blocks.00000000.up_projection.weight",
                "blocks.00000000.gate_projection.weight",
                "blocks.00000000.down_projection.weight",
                "final_normalization.normalization_scale",
                "output_projection.weight",
            ) + (("output_projection.bias",) if configured_bias else ())
            assert tuple(candidate.canonical_name for candidate in candidates) == expected
            assert all(candidate.tensor_view is view for candidate in candidates)
