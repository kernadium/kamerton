"""Request-local frozen cohort behavior through actual resident JAX programs on CPU."""

import dataclasses

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from kamerton_python_shared.optimizer.state.custody import cohort_activity

from kamerton_jax._internal import jax_backend
from kamerton_jax._internal.optimizer_device_adapter import JaxOptimizerDeviceOperations
from kamerton_jax._internal.optimizer_step_adapter import JaxOptimizerStepDeviceOperations
from kamerton_jax.configuration import OptimizerVariant
from kamerton_jax.optimizer import (
    OptimizerStateError,
    OptimizerStateErrorCode,
    OptimizerStepRequest,
    apply_step,
    create_state,
)
from kamerton_jax.optimizer.device_program import programs
from kamerton_jax.optimizer.freeze import FreezeSelection
from kamerton_jax.optimizer.state import state_tensor_views
from optimizer.state.optimizer_state_test_support import (
    FixedDeviceOperations,
    FixedGradientSource,
    FixedParameterSource,
    FixedStepDeviceOperations,
    OptimizerFixtureSettings,
    optimizer_configuration,
)
from optimizer.step.optimizer_step_jax_test_support import array, physical_sources


class WhenRequestLocalFreezeRunsOnJax:
    @pytest.mark.parametrize(
        "variant",
        (
            pytest.param("adamw32", id="binary32-moments"),
            pytest.param("hybrid_blockwise_adamw8bit", id="q8-matrices"),
        ),
    )
    @pytest.mark.parametrize(
        "resumed",
        (pytest.param(False, id="fresh-products-one"), pytest.param(True, id="resumed-nonzero")),
    )
    def should_preserve_every_numeric_byte_when_all_cohorts_are_frozen(
        self, monkeypatch: pytest.MonkeyPatch, variant: OptimizerVariant, resumed: bool
    ) -> None:
        # Given: actual native state with fresh or nonzero persisted q8-capable moments
        monkeypatch.setattr(jax_backend, "is_rocm_device", lambda _view: True)
        configuration = optimizer_configuration(
            variant,
            OptimizerFixtureSettings(input_width=64, model_width=64, intermediate_width=64),
        )
        anchor = jax_backend.admit_host_array(np.empty((1,), dtype=np.float32))
        parameters, gradients, _, _ = physical_sources(configuration, anchor, hybrid=True)
        state = create_state(configuration, parameters, JaxOptimizerDeviceOperations())
        if resumed:
            first = apply_step(
                configuration,
                OptimizerStepRequest(parameters, gradients, state),
                JaxOptimizerStepDeviceOperations(),
            )
            state = first.optimizer_state
            parameters = FixedParameterSource(
                generation_id=first.parameters.parameter_generation_id,
                views=tuple(binding.tensor_view for binding in first.parameters.bindings),
            )
            gradients = FixedGradientSource(
                configuration,
                generation_id=parameters.generation_id,
                views=gradients.views,
            )
        before_parameters = tuple(array(view).tobytes() for view in parameters.views)
        before_state = tuple(array(view).tobytes() for view in state_tensor_views(state))
        count = state.cohort_ages.first_beta_product.shape.checked_element_count
        freeze = FreezeSelection(update_cohort_ordinals=tuple(str(value) for value in range(count)))

        # When: the actual adapter uploads request metadata and executes every owned device program
        result = apply_step(
            configuration,
            OptimizerStepRequest(parameters, gradients, state, freeze),
            JaxOptimizerStepDeviceOperations(),
        )

        # Then: frozen ages, moments, scales, codes and parameters retain their exact bytes
        assert (
            tuple(array(binding.tensor_view).tobytes() for binding in result.parameters.bindings)
            == before_parameters
        )
        assert (
            tuple(array(view).tobytes() for view in state_tensor_views(result.optimizer_state))
            == before_state
        )
        assert result.optimizer_state.cohort_ages.update_count == state.cohort_ages.update_count + 1
        assert result.parameters.parameter_generation_id != parameters.generation_id

    def should_follow_a_changed_selection_and_learning_rate_like_a_fresh_engine(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Given: native state after one step with cohort 0 frozen, then a step that freezes
        # cohort 1 instead under a changed learning rate
        monkeypatch.setattr(jax_backend, "is_rocm_device", lambda _view: True)
        settings = OptimizerFixtureSettings(input_width=64, model_width=64, intermediate_width=64)
        configuration = optimizer_configuration("adamw32", settings)
        changed = optimizer_configuration(
            "adamw32", dataclasses.replace(settings, learning_rate=0.0025)
        )
        anchor = jax_backend.admit_host_array(np.empty((1,), dtype=np.float32))
        parameters, gradients, _, _ = physical_sources(configuration, anchor, hybrid=True)
        state = create_state(configuration, parameters, JaxOptimizerDeviceOperations())
        first = apply_step(
            configuration,
            OptimizerStepRequest(
                parameters, gradients, state, FreezeSelection(update_cohort_ordinals=("0",))
            ),
            JaxOptimizerStepDeviceOperations(),
        )
        next_parameters = FixedParameterSource(
            generation_id=first.parameters.parameter_generation_id,
            views=tuple(binding.tensor_view for binding in first.parameters.bindings),
        )
        next_gradients = FixedGradientSource(
            changed, generation_id=next_parameters.generation_id, views=gradients.views
        )
        request = OptimizerStepRequest(
            next_parameters,
            next_gradients,
            first.optimizer_state,
            FreezeSelection(update_cohort_ordinals=("1",)),
        )

        # When: the step runs after the first selection's activity was built, and again with
        # every built activity forgotten, as in a freshly started engine
        continued = apply_step(changed, request, JaxOptimizerStepDeviceOperations())
        cohort_activity.cache_clear()
        fresh = apply_step(changed, request, JaxOptimizerStepDeviceOperations())

        # Then: both steps publish the same parameter and state bytes
        assert tuple(
            array(binding.tensor_view).tobytes() for binding in continued.parameters.bindings
        ) == tuple(array(binding.tensor_view).tobytes() for binding in fresh.parameters.bindings)
        assert tuple(
            array(view).tobytes() for view in state_tensor_views(continued.optimizer_state)
        ) == tuple(array(view).tobytes() for view in state_tensor_views(fresh.optimizer_state))

    @pytest.mark.parametrize(
        "ordinal",
        (
            pytest.param("00", id="leading-zero"),
            pytest.param("-1", id="negative"),
            pytest.param("11", id="past-target"),
            pytest.param("\u0661", id="non-ascii"),
        ),
    )
    def should_refuse_invalid_selection_when_device_work_is_forbidden(self, ordinal: str) -> None:
        # Given: one malformed target-bound whole-cohort request and no permitted device launch
        configuration = optimizer_configuration("adamw32")
        parameters = FixedParameterSource()
        state = create_state(configuration, parameters, FixedDeviceOperations())
        device = FixedStepDeviceOperations()

        # When: host admission authenticates the request-local selection
        with pytest.raises(OptimizerStateError) as refusal:
            apply_step(
                configuration,
                OptimizerStepRequest(
                    parameters,
                    FixedGradientSource(configuration),
                    state,
                    FreezeSelection(update_cohort_ordinals=(ordinal,)),
                ),
                device,
            )

        # Then: semantic refusal occurs before any resident program
        assert refusal.value.code is OptimizerStateErrorCode.INVALID_FREEZE_SELECTION
        assert not device.requests

    def should_update_only_selected_rows_when_product_one_is_retained_for_a_frozen_cohort(
        self,
    ) -> None:
        # Given: two rows, one frozen fresh cohort and one active cohort
        parameters = jnp.asarray([[0.25, -0.25], [0.5, -0.5]], dtype=jnp.float32)
        gradients = jnp.full((2, 2), 0.5, dtype=jnp.float32)
        moments = jnp.zeros((2, 2), dtype=jnp.float32)
        products = (
            jnp.asarray([1.0, 0.5]),
            jnp.asarray([1.0, 0.25]),
            jnp.asarray([0, 1], dtype=jnp.uint8),
        )
        scalars = tuple(jnp.float32(value) for value in (0.125, 0.5, 0.25, 0.125, 0.25))

        # When: actual compiled AdamW selects complete row cohorts
        execute = jax.jit(
            programs.adamw32_parameter, static_argnames=("cohort_address", "apply_weight_decay")
        )
        result = execute(
            (parameters, gradients, moments, moments),
            products,
            scalars,
            cohort_address=(0, 2, 1, False),
            apply_weight_decay=True,
        )

        # Then: active math matches the exact closed form, and frozen product one remains valid
        assert not bool(result[-1])
        np.testing.assert_array_equal(
            np.asarray(result[0])[0].view(np.uint32), np.asarray(parameters)[0].view(np.uint32)
        )
        expected = np.asarray(parameters)[1] * np.float32(1.0 - 0.125 * 0.25) - np.float32(
            0.125 * 0.5 / (0.5 + 0.125)
        )
        np.testing.assert_array_equal(np.asarray(result[0])[1], expected)
        np.testing.assert_array_equal(np.asarray(result[1])[0], np.zeros(2, dtype=np.float32))

    def should_keep_fully_frozen_q8_block_bytes_when_an_adjacent_block_is_active(self) -> None:
        # Given: a nonzero retained first block and an active final partial block
        values = jnp.asarray(np.linspace(-0.5, 0.5, 258, dtype=np.float32))
        first_code, first_scale = programs._encode_q8(values, signed=True)
        second_code, second_scale = programs._encode_q8(values * values, signed=False)
        active = jnp.asarray([0] * 256 + [1, 1], dtype=jnp.uint8)
        first_product = jnp.where(active != 0, 0.5, 1.0)
        second_product = jnp.where(active != 0, 0.25, 1.0)
        scalars = tuple(jnp.float32(value) for value in (0.125, 0.5, 0.25, 0.125, 0.0))

        # When: actual compiled q8 update re-encodes active blocks only
        execute = jax.jit(
            programs.hybrid_blockwise_parameter,
            static_argnames=("cohort_address", "apply_weight_decay"),
        )
        result = execute(
            (
                jnp.full((258,), 0.25),
                jnp.full((258,), 0.5),
                first_code,
                first_scale,
                second_code,
                second_scale,
            ),
            (first_product, second_product, active),
            scalars,
            cohort_address=(0, 1, 1, False),
            apply_weight_decay=True,
        )

        # Then: the frozen block retains exact codes/scales and the active tail changes
        assert not bool(result[-1])
        for actual_code, actual_scale, original_code, original_scale in (
            (result[1], result[2], first_code, first_scale),
            (result[3], result[4], second_code, second_scale),
        ):
            np.testing.assert_array_equal(
                np.asarray(actual_code)[:256], np.asarray(original_code)[:256]
            )
            assert np.asarray(actual_scale)[0].tobytes() == np.asarray(original_scale)[0].tobytes()
        np.testing.assert_array_equal(
            np.asarray(result[0])[:256], np.full(256, 0.25, dtype=np.float32)
        )
        assert np.all(np.asarray(result[0])[256:] != 0.25)
