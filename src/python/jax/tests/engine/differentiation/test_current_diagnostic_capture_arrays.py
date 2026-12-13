"""Inactive CPU same-run capture source and settled cross-entropy arithmetic controls."""

from math import prod
from typing import Literal

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from engine.graph_test_support import LossIdentity, graph_configuration, graph_workload
from kamerton_jax.configuration import (
    ConfigurationRecord,
    plan_parameter_shapes,
)
from kamerton_jax.data_type import ElementDataType
from kamerton_jax.engine._differentiable_graph import (
    LossForwardArrays,
    ParameterArrays,
    complete_graph_forward,
    graph_loss_from_forward,
)
from kamerton_jax.engine._graph_numeric_route import GraphNumericRoute
from kamerton_jax.engine.differentiation._autodiff_capture import (
    _zero_perturbations,
    compiled_cached_captured_jax_gradient,
)
from kamerton_jax.engine.differentiation._diagnostic_capture_arrays import (
    CAPTURE_SIGNAL_GROUPS,
    DiagnosticCaptureArrays,
    DiagnosticReverseArrays,
    require_capture_signal_groups,
)
from kamerton_jax.engine.differentiation.autodiff_configuration import _compiled_cached_jax_gradient
from kamerton_jax.kernels.softmax_cross_entropy import _stable_softmax_cross_entropy_with_rows
from kamerton_jax.runner._ordinary_errors import OrdinaryRequestError
from kamerton_jax.runner.inspection._diagnostic_capture_selection import admit_capture_selection


class WhenSettledCrossEntropyKeepsCommonOffsetsOutOfTheLoss:
    @pytest.mark.parametrize(
        "offset",
        (
            pytest.param(0.0, id="zero"),
            pytest.param(1000.0, id="positive-thousand"),
            pytest.param(-1000.0, id="negative-thousand"),
            pytest.param(float(2**64), id="positive-large"),
            pytest.param(-float(2**64), id="negative-large"),
        ),
    )
    @pytest.mark.parametrize(
        "compute", (pytest.param("fp32", id="fp32"), pytest.param("bf16", id="bf16"))
    )
    def should_keep_positive_log_two_when_equal_logits_have_large_common_offset(
        self, offset: float, compute: Literal["fp32", "bf16"]
    ) -> None:
        # Given: equal finite logits, rounded through the selected execution store
        store = jnp.float32 if compute == "fp32" else jnp.bfloat16
        logits = jnp.full((2, 2), offset, dtype=store).astype(jnp.float32)
        target = jnp.asarray((0, 1), dtype=jnp.uint32)

        # When: the actual loss retains row terms before batch division
        loss, probability, finite, rows = jax.jit(_stable_softmax_cross_entropy_with_rows)(
            logits, target
        )

        # Then: the settled expression preserves log(2), not offset-cancellation zero
        assert bool(np.asarray(finite))
        assert np.asarray(loss).view(np.uint32).item() == 0x3F317218
        assert np.asarray(rows).view(np.uint32).tolist() == [0x3F317218] * 2
        assert np.asarray(probability).view(np.uint32).tolist() == [[0x3F000000] * 2] * 2


def _bits(value: jax.Array) -> bytes:
    return np.asarray(value).tobytes()


def _assert_selected_signals(
    signals: DiagnosticCaptureArrays,
    cached: DiagnosticCaptureArrays,
    configuration: ConfigurationRecord,
    inputs: jax.Array,
    groups: tuple[str, ...],
) -> None:
    model, workload = configuration.model_configuration, graph_workload(configuration)
    for name, shape, count in (
        (
            "gated_activation_gradients",
            (workload.batch_size, model.intermediate_width),
            model.block_count,
        ),
        (
            "layer_activation_gradients",
            (workload.batch_size, model.model_width),
            model.block_count + 1,
        ),
    ):
        values, direct_values = getattr(signals.reverse, name), getattr(cached.reverse, name)
        assert (values is not None) == (name in groups)
        if values is not None:
            assert len(values) == count
            for value, direct_value in zip(values, direct_values, strict=True):
                assert value.shape == shape and value.dtype == inputs.dtype
                assert _bits(value) == _bits(direct_value)
    output = signals.reverse.output_gradient
    cached_output = cached.reverse.output_gradient
    assert (output is not None) == ("output_gradient" in groups)
    if output is not None:
        assert cached_output is not None
        assert output.shape == (workload.batch_size, model.output_width)
        assert output.dtype == inputs.dtype
        assert _bits(output) == _bits(cached_output)
    rows = signals.per_sample_losses
    cached_rows = cached.per_sample_losses
    assert (rows is not None) == ("per_sample_losses" in groups)
    if rows is not None:
        assert cached_rows is not None
        assert rows.shape == (workload.batch_size,) and rows.dtype == jnp.dtype("float32")
        assert _bits(rows) == _bits(cached_rows)


class WhenInactiveCaptureRetainsTheActualJaxGradReverse:
    @pytest.mark.parametrize(
        "loss_identity",
        (
            pytest.param("mean_squared_error", id="mse"),
            pytest.param("softmax_cross_entropy", id="sce"),
        ),
    )
    @pytest.mark.parametrize(
        "compute", (pytest.param("fp32", id="fp32"), pytest.param("bf16", id="bf16"))
    )
    @pytest.mark.parametrize(
        "groups",
        (
            pytest.param(CAPTURE_SIGNAL_GROUPS, id="all-groups"),
            pytest.param(("gated_activation_gradients",), id="gated-gradients"),
            pytest.param(("layer_activation_gradients",), id="layer-gradients"),
            pytest.param(("output_gradient",), id="output-gradient"),
            pytest.param(("per_sample_losses",), id="per-sample-losses"),
        ),
    )
    def should_match_uncaptured_and_cached_reverse_when_only_selected_groups_are_retained(
        self,
        loss_identity: LossIdentity,
        compute: Literal["fp32", "bf16"],
        groups: tuple[str, ...],
    ) -> None:
        # Given: one non-square retained graph, not a synthetic signal pack
        configuration = graph_configuration(loss_identity=loss_identity, compute_dtype=compute)
        model, workload = configuration.model_configuration, graph_workload(configuration)
        dtype = ElementDataType.FP32 if compute == "fp32" else ElementDataType.BF16
        route = GraphNumericRoute(dtype)
        parameters = tuple(
            jnp.asarray(
                np.linspace(0.1, 0.7, prod(descriptor.shape.dimensions), dtype=np.float32).reshape(
                    descriptor.shape.dimensions
                )
            )
            for descriptor in plan_parameter_shapes(model)
        )
        inputs = jnp.asarray(((0.5, -0.25, 1.0), (1.5, 0.25, -0.5)), dtype=jnp.float32)
        inputs = route.store_activation_array(inputs)
        target = (
            jnp.asarray(((0.25, -0.5), (1.5, 0.75)), dtype=jnp.float32)
            if loss_identity == "mean_squared_error"
            else jnp.asarray((1, 0), dtype=jnp.uint32)
        )
        graph = complete_graph_forward(model, route, parameters, inputs)
        (base_params, base_input), (base_loss, base_finite) = _compiled_cached_jax_gradient(
            model, workload, dtype
        )(parameters, graph, target)

        # When: cached jax.grad capture and an independent direct jax.grad probe evaluate groups
        ad_route = GraphNumericRoute(dtype, framework_gradient_derivation=True)

        def direct_objective(
            param_values: ParameterArrays,
            inp: jax.Array,
            perturbations: DiagnosticReverseArrays,
            tgt: jax.Array,
        ) -> tuple[jax.Array, LossForwardArrays]:
            fwd = complete_graph_forward(
                model, ad_route, param_values, inp, diagnostic_perturbations=perturbations
            )
            retained = graph_loss_from_forward(
                workload,
                ad_route,
                fwd,
                tgt,
                retain_per_sample_losses="per_sample_losses" in groups,
            )
            return retained.loss, retained

        (direct_params, direct_input, direct_reverse), direct_retained = jax.jit(
            jax.grad(direct_objective, argnums=(0, 1, 2), has_aux=True)
        )(parameters, inputs, _zero_perturbations(model, workload, dtype, groups), target)
        direct_capture = DiagnosticCaptureArrays(direct_reverse, direct_retained.per_sample_losses)
        cached = compiled_cached_captured_jax_gradient(model, workload, dtype, groups)(
            parameters, graph, target
        )

        # Then: selected values are complete, unselected absent, and graph results bit-identical
        assert bool(np.asarray(base_finite))
        assert bool(np.asarray(direct_retained.finite)) and bool(np.asarray(cached.finite))
        assert _bits(direct_retained.loss) == _bits(base_loss) == _bits(cached.loss)
        assert _bits(direct_input) == _bits(base_input) == _bits(cached.input_gradient)
        for before, after, cached_grad in zip(
            base_params,
            direct_params,
            cached.parameter_gradients,
            strict=True,
        ):
            assert _bits(before) == _bits(after) == _bits(cached_grad)
        _assert_selected_signals(
            direct_capture, cached.diagnostic_capture, configuration, inputs, groups
        )

    @pytest.mark.parametrize(
        "groups",
        (
            pytest.param((), id="empty"),
            pytest.param(("unknown",), id="unknown"),
            pytest.param(("output_gradient", "output_gradient"), id="duplicate"),
            pytest.param(("per_sample_losses", "output_gradient"), id="unsorted"),
        ),
    )
    def should_refuse_when_selection_is_empty_unknown_duplicate_or_unsorted(
        self, groups: tuple[str, ...]
    ) -> None:
        # Given: an explicitly malformed signal selection, never a capture authority.
        # When: the closed existing inventory validates it before computation.
        with pytest.raises(
            ValueError,
            match="diagnostic capture requires complete sorted unique known signal groups",
        ) as caught:
            require_capture_signal_groups(groups)
        # Then: each listed invalid selection is refused, without a success projection.
        assert type(caught.value) is ValueError


class WhenInactiveSelectionAdmitsExactOriginalBytes:
    def should_preserve_selected_names_when_closed_canonical_payload_is_admitted(self) -> None:
        # Given: canonical selection bytes for two already specified private groups.
        # When: the current inactive-selection parser checks the original payload.
        # Then: the exact sorted names remain unchanged; no public activation follows.
        assert admit_capture_selection(
            b'{"signal_groups":["output_gradient","per_sample_losses"]}'
        ) == (
            "output_gradient",
            "per_sample_losses",
        )

    @pytest.mark.parametrize(
        ("payload", "exit_code"),
        (
            pytest.param(b'{"signal_groups":[],"signal_groups":[]}', 4, id="duplicate-json-key"),
            pytest.param(b'{"signal_groups":[NaN]}', 4, id="nonfinite-json"),
            pytest.param(
                b'{ "signal_groups":["output_gradient"]}', 4, id="noncanonical-whitespace"
            ),
            pytest.param(b'\xef\xbb\xbf{"signal_groups":["output_gradient"]}', 4, id="bom"),
            pytest.param(b'{"signal_groups":["output_gradient"]}\n', 4, id="trailing-lf"),
            pytest.param(b'{"signal_groups":["\xff"]}', 4, id="invalid-utf8"),
            pytest.param(b'{"signal_groups":[]}', 2, id="empty-selection"),
            pytest.param(b'{"signal_groups":["unknown"]}', 2, id="unknown-selection"),
            pytest.param(
                b'{"signal_groups":["output_gradient","output_gradient"]}',
                2,
                id="duplicate-selection",
            ),
            pytest.param(
                b'{"signal_groups":["per_sample_losses","output_gradient"]}',
                2,
                id="unsorted-selection",
            ),
            pytest.param(b'{"signal_groups":[1]}', 2, id="nonstring-selection"),
            pytest.param(
                b'{"signal_groups":["output_gradient"],"unknown":null}', 2, id="extra-field"
            ),
            pytest.param(b"[]", 2, id="nonobject"),
        ),
    )
    def should_refuse_before_execution_when_bytes_or_semantic_selection_are_invalid(
        self, payload: bytes, exit_code: int
    ) -> None:
        # Given: malformed containing bytes or an out-of-roster semantic selection.
        # When: the existing parser attempts exact admission before any execution.
        with pytest.raises(OrdinaryRequestError) as refused:
            admit_capture_selection(payload)
        # Then: syntax and semantic failures retain their exact existing exit code.
        assert refused.value.exit_code == exit_code
