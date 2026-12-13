"""Exact refusal-message controls for mixed Triton step moment representations."""

from dataclasses import replace

from kamerton_python_test_support.optimizer_inventory import (
    MixedMomentRefusalOperations,
    capture_mixed_moment_refusals,
)

from kamerton_triton.configuration import OptimizerVariant
from kamerton_triton.optimizer import (
    ALL_COHORTS_ACTIVE,
    BlockwiseQ8MomentState,
    OptimizerParameterMomentState,
    OptimizerStateError,
    OptimizerStateErrorCode,
    create_state,
)
from kamerton_triton.optimizer.state import _OPTIMIZER_STATE_TYPES
from kamerton_triton.optimizer.step import _parameter_request
from kamerton_triton.optimizer.step_validation import AuthenticatedOptimizerStep, authenticate_step
from tests.optimizer.state.optimizer_state_test_support import (
    FixedDeviceOperations,
    FixedGradientSource,
    FixedOptimizerProgramOperations,
    FixedParameterSource,
    OptimizerFixtureSettings,
    optimizer_configuration,
)


def _with_first_parameter(
    authenticated: AuthenticatedOptimizerStep,
    first_parameter: OptimizerParameterMomentState,
) -> AuthenticatedOptimizerStep:
    return replace(
        authenticated,
        state=replace(
            authenticated.state,
            parameter_states=(first_parameter, *authenticated.state.parameter_states[1:]),
        ),
    )


class WhenStepMomentRepresentationsDisagree:
    def should_refuse_mixed_moment_pairs_with_exact_messages_when_building_requests(self) -> None:
        # Given: real binary32 and blockwise q8 moment states from Triton state construction.
        hybrid_settings = OptimizerFixtureSettings(
            input_width=64, model_width=64, intermediate_width=64, output_width=64
        )
        hybrid_state = create_state(
            optimizer_configuration(OptimizerVariant.HYBRID_BLOCKWISE_ADAMW8BIT, hybrid_settings),
            FixedParameterSource(),
            FixedDeviceOperations(),
        )
        q8_moment = hybrid_state.parameter_states[0].first_moment
        assert type(q8_moment) is BlockwiseQ8MomentState
        adamw_configuration = optimizer_configuration(OptimizerVariant.ADAMW32)
        adamw_parameters = FixedParameterSource()
        authenticated = authenticate_step(
            adamw_configuration,
            adamw_parameters,
            FixedGradientSource(adamw_configuration.configuration_sha256, "batch_mixed_moments"),
            create_state(adamw_configuration, adamw_parameters, FixedDeviceOperations()),
            ALL_COHORTS_ACTIVE,
        )
        products = (
            authenticated.state.cohort_ages.first_beta_product.tensor_view,
            authenticated.state.cohort_ages.second_beta_product.tensor_view,
        )

        # When: request construction and next-moment projection observe mixed moment pairs.
        refusals = capture_mixed_moment_refusals(
            authenticated,
            authenticated.state.parameter_states[0],
            q8_moment,
            MixedMomentRefusalOperations(
                with_first_parameter=_with_first_parameter,
                build_request=lambda step: _parameter_request(step, 0, products),
                execute_request=FixedOptimizerProgramOperations().execute_optimizer_program,
                project_moments=_OPTIMIZER_STATE_TYPES.next_moments,
                error_type=OptimizerStateError,
            ),
        )

        # Then: each mismatch raises its exact literal Triton refusal message.
        assert (
            (refusals.binary32.code, str(refusals.binary32)),
            (refusals.hybrid.code, str(refusals.hybrid)),
            (refusals.next_moment.code, str(refusals.next_moment)),
        ) == (
            (
                OptimizerStateErrorCode.OPTIMIZER_STATE_MISMATCH,
                "binary32 program requires two binary32 moment states",
            ),
            (
                OptimizerStateErrorCode.OPTIMIZER_STATE_MISMATCH,
                "hybrid program requires two blockwise q8 moment states",
            ),
            (
                OptimizerStateErrorCode.OPTIMIZER_STATE_MISMATCH,
                "optimizer moment pair changed representation during apply",
            ),
        )
