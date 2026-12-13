"""GRAPH-001 registry and forward tests."""

import struct
from collections.abc import Callable
from typing import Literal

import numpy as np
import pytest

from kamerton_canonical.configuration import (
    ModelConfiguration,
    decode_initialization_input,
    initialization_input_bytes,
    initialization_input_sha256,
)
from kamerton_canonical.data_type import store_float_tensor
from kamerton_canonical.engine import (
    CachedForwardRequest,
    ForwardNumericRequest,
    forward,
    parameter_specs,
    validate_parameters,
)
from kamerton_canonical.errors import CanonicalReferenceError
from kamerton_canonical.kernels import dense_forward, swiglu_forward
from kamerton_canonical.kernels.operators import LinearTraceRoute, NumericContext
from kamerton_canonical.kernels.swiglu import SwiGLUTraceRoute
from tests.engine.graph_test_support import configuration, parameters, workload

type ConfigurationAttempt = Callable[[], object]
type DtypeRefusalCase = Literal["tensor_shape", "nonfinite_tensor"]

_COMPOUND_GATED_CODE = 0xBE5D
_STAGED_GATED_CODE = 0xBE5C
_COMPOUND_AFFINE_CODE = 0x3E9D
_STAGED_AFFINE_CODE = 0x3E9C
_CONFIGURATION_SHA256 = "c" * 64


def initialization_input(parameter_seed: int = 0x0123_4567_89AB_CDEF) -> object:
    payload = initialization_input_bytes(parameter_seed)
    return decode_initialization_input(
        payload,
        expected_byte_count=len(payload),
        expected_sha256=initialization_input_sha256(payload),
    )


class WhenModelConfigurationReceivesAnInvalidValue:
    @pytest.mark.parametrize(
        ("configuration_attempt", "message"),
        (
            pytest.param(
                lambda: workload(batch_size=True),
                "batch_size must be an integer",
                id="boolean-dimension",
            ),
            pytest.param(
                # Deliberately pass a float where an integer dimension is required.
                lambda: workload(batch_size=1.5),  # type: ignore[arg-type]  # negative control: runtime refusal probe
                "batch_size must be an integer",
                id="noninteger-dimension",
            ),
            pytest.param(
                lambda: workload(batch_size=0),
                "batch_size must be an integer",
                id="zero-dimension",
            ),
            pytest.param(
                lambda: workload(batch_size=2_147_483_648),
                "batch_size must be an integer",
                id="dimension-above-general-maximum",
            ),
            pytest.param(
                lambda: configuration(block_count=100_000_001),
                "block_count must be an integer",
                id="block-count-above-special-maximum",
            ),
            pytest.param(
                lambda: configuration(rms_epsilon=0.0),
                "finite and greater than zero",
                id="nonpositive-rms-epsilon",
            ),
            pytest.param(
                lambda: configuration(rms_epsilon=float("inf")),
                "finite and greater than zero",
                id="nonfinite-rms-epsilon",
            ),
            pytest.param(
                # Deliberately pass a value outside the closed loss-identity type.
                lambda: workload(loss_identity="absolute_error"),  # type: ignore[arg-type]  # negative control: runtime refusal probe
                "inside the closed GRAPH-001 registry",
                id="unknown-loss-identity",
            ),
            pytest.param(
                # Deliberately pass an integer where a boolean toggle is required.
                lambda: configuration(output_bias=1),  # type: ignore[arg-type]  # negative control: runtime refusal probe
                "output_bias must be an exact boolean",
                id="nonboolean-output-bias",
            ),
            pytest.param(
                lambda: initialization_input(True),
                "parameter_seed must be an unsigned 64-bit integer",
                id="boolean-parameter-seed",
            ),
            pytest.param(
                lambda: initialization_input(-1),
                "parameter_seed must be an unsigned 64-bit integer",
                id="negative-parameter-seed",
            ),
            pytest.param(
                lambda: initialization_input(1 << 64),
                "parameter_seed must be an unsigned 64-bit integer",
                id="parameter-seed-above-uint64",
            ),
        ),
    )
    def should_refuse_with_the_configuration_taxonomy(
        self,
        configuration_attempt: ConfigurationAttempt,
        message: str,
    ) -> None:
        # Given: the table supplies one representative invalid configuration value

        # When: graph configuration validates the supplied value
        # Then: validation refuses it with the corresponding contract taxonomy
        with pytest.raises(CanonicalReferenceError, match=message):
            configuration_attempt()


class WhenModelConfigurationReceivesItsExactDimensionLimits:
    def should_accept_both_inclusive_maxima(self) -> None:
        # Given: the frozen inclusive maxima for general dimensions and residual blocks
        maximum_dimension = 2_147_483_647
        maximum_block_count = 100_000_000

        # When: one configuration uses both boundary values without allocating tensors
        observed_model = configuration(block_count=maximum_block_count)
        observed_workload = workload(batch_size=maximum_dimension)

        # Then: validation retains both exact boundary values
        assert (observed_workload.batch_size, observed_model.block_count) == (
            maximum_dimension,
            maximum_block_count,
        )


class WhenCanonicalDtypesReceiveInvalidInput:
    @pytest.mark.parametrize(
        ("refusal_case", "message"),
        (
            pytest.param("tensor_shape", "has shape", id="wrong-tensor-shape"),
            pytest.param("nonfinite_tensor", "finite values", id="nonfinite-float-tensor"),
        ),
    )
    def should_refuse_at_the_checked_numeric_boundary(
        self,
        refusal_case: DtypeRefusalCase,
        message: str,
    ) -> None:
        # Given: a valid graph with one invalid tensor property
        config = configuration()
        supplied = parameters(config)
        input_tensor = np.zeros((2, 2), dtype=np.float32)
        if refusal_case == "tensor_shape":
            input_tensor = np.zeros((2, 3), dtype=np.float32)
        else:
            input_tensor[0, 0] = np.float32(np.nan)

        # When: forward checks its input tensor boundary
        # Then: the first violated boundary is refused with its contract taxonomy
        with pytest.raises(CanonicalReferenceError, match=message):
            forward(
                config,
                workload(),
                supplied,
                input_tensor,
                CachedForwardRequest("test-batch", _CONFIGURATION_SHA256),
            )


class WhenTheParameterRegistryIsGenerated:
    def should_emit_the_exact_conditional_inventory(self) -> None:
        # Given: otherwise identical configurations with and without the output-head bias
        biasless = configuration(output_bias=False)
        biased = configuration(output_bias=True)

        # When: the canonical parameter inventories are generated
        biasless_specs = parameter_specs(biasless)
        biased_specs = parameter_specs(biased)

        # Then: order, counts, and the conditional final entry match GRAPH-001 exactly
        assert tuple(spec.name for spec in biasless_specs) == (
            "input_projection.weight",
            "blocks.00000000.normalization_scale",
            "blocks.00000000.up_projection.weight",
            "blocks.00000000.gate_projection.weight",
            "blocks.00000000.down_projection.weight",
            "final_normalization.normalization_scale",
            "output_projection.weight",
        )
        assert len(biasless_specs) == 4 * biasless.block_count + 3
        assert len(biased_specs) == 4 * biased.block_count + 4
        assert biased_specs[-1].name == "output_projection.bias"


class WhenParameterOrderChanges:
    def should_refuse_the_reordered_registry(self) -> None:
        # Given: a complete parameter mapping whose first entry was moved to the end
        config = configuration()
        supplied = parameters(config)
        first_name = next(iter(supplied))
        first_value = supplied.pop(first_name)
        supplied[first_name] = first_value

        # When: the reordered mapping is validated against the canonical registry
        # Then: validation refuses it as a names-or-order contract violation
        with pytest.raises(CanonicalReferenceError, match="names or order"):
            validate_parameters(config, supplied)


class WhenZeroInputTraversesTheGraph:
    @pytest.mark.parametrize(
        "output_bias", [False, True], ids=("without-output-bias", "with-output-bias")
    )
    def should_preserve_the_conditional_origin(self, output_bias: bool) -> None:
        # Given: a configured graph, its parameters, and an all-zero input batch
        config = configuration(output_bias=output_bias)
        supplied = parameters(config)
        input_tensor = np.zeros((2, 2), dtype=np.float32)
        expected = (
            np.broadcast_to(supplied["output_projection.bias"], (2, 2))
            if output_bias
            else np.zeros((2, 2), dtype=np.float32)
        )

        # When: the diagnostic forward graph evaluates the origin
        observed = forward(
            config,
            workload(),
            supplied,
            input_tensor,
            CachedForwardRequest("test-batch", _CONFIGURATION_SHA256),
        )

        # Then: only the configured head bias can produce a nonzero output
        np.testing.assert_array_equal(observed.output, expected)


class WhenBfloat16ActivationStorageReceivesADoubleRoundingWitness:
    def should_round_directly_from_binary64(self) -> None:
        # Given: a binary64 value whose bf16 result changes after an intermediate fp32 rounding
        value = struct.unpack("<d", struct.pack("<Q", 0x3FF0100008000000))[0]
        source = np.asarray([value], dtype=np.float64)
        expected_binary32_bits = 0x3F810000

        # When: the activation-store boundary selects bf16
        observed = store_float_tensor(source, "bf16")

        # Then: its fp32 container carries the direct binary64-to-bf16 RNE result
        assert int(observed.view(np.uint32)[0]) == expected_binary32_bits


class WhenBfloat16CompoundForwardOperatorsStoreTheirFinalResult:
    def should_avoid_intermediate_silu_and_pre_bias_stores(self) -> None:
        # Given: two exact discriminators for the approved compound graph boundaries
        context = NumericContext("bf16", None)
        up_projection = np.asarray([[3.0]], dtype=np.float32)
        gate_projection = np.asarray([[-4.0]], dtype=np.float32)
        input_tensor = (np.asarray([[0x3E07]], dtype=np.uint32) << 16).view(np.float32)
        weight = (np.asarray([[0x3E4D]], dtype=np.uint32) << 16).view(np.float32)
        bias = (np.asarray([0x3E8F], dtype=np.uint32) << 16).view(np.float32)
        # When: raw-gate SwiGLU and the biased head each publish their sole graph output
        gated = swiglu_forward(
            up_projection, gate_projection, context, SwiGLUTraceRoute("edge.swiglu")
        )
        affine = dense_forward(
            input_tensor,
            weight,
            bias,
            context,
            LinearTraceRoute("edge.affine"),
        )
        # Then: their exact codes exclude the staged intermediate-store results
        assert int(gated.view(np.uint32)[0, 0]) >> 16 == _COMPOUND_GATED_CODE
        assert int(gated.view(np.uint32)[0, 0]) >> 16 != _STAGED_GATED_CODE
        assert int(affine.view(np.uint32)[0, 0]) >> 16 == _COMPOUND_AFFINE_CODE
        assert int(affine.view(np.uint32)[0, 0]) >> 16 != _STAGED_AFFINE_CODE
        assert not np.shares_memory(gated, up_projection)
        assert not np.shares_memory(affine, input_tensor)

        with pytest.raises(CanonicalReferenceError, match="nonempty rank-two"):
            swiglu_forward(
                np.empty((1, 0), dtype=np.float32),
                np.empty((1, 0), dtype=np.float32),
                context,
                SwiGLUTraceRoute("edge.empty"),
            )


class WhenNumericModeIsOmitted:
    def should_select_the_fp32_compatibility_default(self) -> None:
        # Given: one graph evaluated with the implicit and explicit fp32 modes
        config = configuration()
        supplied = parameters(config)
        input_tensor = np.array([[0.2, -0.4], [0.6, 0.1]], dtype=np.float32)

        # When: both forward evaluations complete
        implicit = forward(
            config,
            workload(),
            supplied,
            input_tensor,
            CachedForwardRequest("implicit-batch", _CONFIGURATION_SHA256),
        )
        explicit = forward(
            config,
            workload(),
            supplied,
            input_tensor,
            CachedForwardRequest(
                "explicit-batch",
                _CONFIGURATION_SHA256,
                ForwardNumericRequest(numeric_mode="fp32"),
            ),
        )

        # Then: the default is bound as fp32 and preserves identical output bytes
        assert implicit.numeric_mode == explicit.numeric_mode == "fp32"
        assert implicit.capture_numeric_trace is explicit.capture_numeric_trace is False
        assert implicit.numeric_trace is explicit.numeric_trace is None
        assert implicit.output.tobytes(order="C") == explicit.output.tobytes(order="C")


class WhenNumericTraceCapturesACancellingProjection:
    def should_retain_raw_same_pass_reduction_data_as_immutable_arrays(self) -> None:
        # Given: an input projection whose signed sum cancels but absolute terms sum to two
        config = ModelConfiguration(
            input_width=2,
            model_width=1,
            intermediate_width=1,
            block_count=1,
            output_width=1,
            rms_epsilon=1.0e-6,
            output_bias=False,
        )
        supplied = {
            spec.name: (
                np.ones(spec.shape, dtype=np.float32)
                if spec.kind == "normalization_scale"
                else np.zeros(spec.shape, dtype=np.float32)
            )
            for spec in parameter_specs(config)
        }
        supplied["input_projection.weight"][:] = np.float32(1.0)

        # When: forward captures derivational numeric observations in the graph call
        result = forward(
            config,
            workload(batch_size=1),
            supplied,
            np.array([[1.0, -1.0]], dtype=np.float32),
            CachedForwardRequest(
                "test-batch",
                _CONFIGURATION_SHA256,
                ForwardNumericRequest(capture_numeric_trace=True),
            ),
        )
        assert result.numeric_trace is not None
        reduction = next(
            item for item in result.numeric_trace.reductions if item.site == "input_projection"
        )

        # Then: signed, absolute, and extent data are exact snapshots and cannot be mutated
        expected_extent = 2
        assert (
            result.capture_numeric_trace is result.activation_record.capture_numeric_trace is True
        )
        assert reduction.operation_family == "forward_gemm"
        assert reduction.reduction_extent == expected_extent
        np.testing.assert_array_equal(reduction.signed_result, np.array([[0.0]]))
        np.testing.assert_array_equal(reduction.absolute_term_sum, np.array([[2.0]]))
        with pytest.raises(ValueError, match="read-only"):
            reduction.absolute_term_sum[0, 0] = 0.0
        with pytest.raises(ValueError, match="WRITEABLE"):
            reduction.absolute_term_sum.flags.writeable = True
        store = result.numeric_trace.stores[0]
        with pytest.raises(ValueError, match="WRITEABLE"):
            store.pre_round.flags.writeable = True


class WhenForwardReceivesAnUnknownNumericMode:
    def should_refuse_silent_mode_substitution(self) -> None:
        # Given: a valid graph and a mode outside the closed NUMERICS-001 pair
        config = configuration()
        supplied = parameters(config)

        # When: forward validates the requested numeric mode
        # Then: it refuses rather than substituting an implemented mode
        with pytest.raises(CanonicalReferenceError, match="exactly fp32 or bf16"):
            forward(
                config,
                workload(),
                supplied,
                np.zeros((2, 2), dtype=np.float32),
                CachedForwardRequest(
                    "test-batch",
                    _CONFIGURATION_SHA256,
                    ForwardNumericRequest(
                        numeric_mode="fp16",  # type: ignore[arg-type]  # negative control: runtime refusal probe
                    ),
                ),
            )


class WhenForwardReceivesANonbooleanTraceRequest:
    def should_refuse_the_ambiguous_capture_control(self) -> None:
        # Given: a valid graph and an integer in place of the trace boolean
        config = configuration()
        supplied = parameters(config)

        # When: forward validates the capture request
        # Then: it refuses the ambiguous truthy value
        with pytest.raises(CanonicalReferenceError, match="must be a boolean"):
            forward(
                config,
                workload(),
                supplied,
                np.zeros((2, 2), dtype=np.float32),
                CachedForwardRequest(
                    "test-batch",
                    _CONFIGURATION_SHA256,
                    ForwardNumericRequest(
                        capture_numeric_trace=1,  # type: ignore[arg-type]  # negative control: runtime refusal probe
                    ),
                ),
            )
