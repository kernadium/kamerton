"""SCEN-001 graph phase to TensorPack mapping tests."""

from dataclasses import replace
from typing import Literal

import numpy as np
import pytest
from numpy.typing import NDArray

from kamerton_canonical.configuration import (
    LossIdentity,
    ModelConfiguration,
    WorkloadConfiguration,
)
from kamerton_canonical.data_type import Target
from kamerton_canonical.diagnostics.tolerance_comparison_identity import phase_comparison_id
from kamerton_canonical.engine import parameter_specs
from kamerton_canonical.engine.inference import (
    CachedForwardRequest,
    ForwardNumericRequest,
    ForwardResult,
    forward,
)
from kamerton_canonical.engine.training import BackwardRequest, backward
from kamerton_canonical.errors import CanonicalReferenceError
from kamerton_canonical.runner.artifacts.phase_artifacts import (
    ScenVariantId,
    backward_phase_records,
    forward_phase_records,
    scen_backward_comparison_sites,
    scen_forward_comparison_sites,
)
from kamerton_canonical.tensorpack import TensorDType

type ManifestMutation = Literal["missing", "unknown", "reordered"]
_CONFIGURATION_SHA256 = "c" * 64


def _configuration(
    *,
    output_bias: bool,
    block_count: int = 2,
) -> ModelConfiguration:
    return ModelConfiguration(
        input_width=2,
        model_width=2,
        intermediate_width=3,
        block_count=block_count,
        output_width=2,
        rms_epsilon=2.0**-20,
        output_bias=output_bias,
    )


def _workload(loss_identity: LossIdentity) -> WorkloadConfiguration:
    return WorkloadConfiguration(batch_size=2, loss_identity=loss_identity)


def _parameters(configuration: ModelConfiguration) -> dict[str, NDArray[np.float32]]:
    values: dict[str, NDArray[np.float32]] = {}
    matrix_offset = np.float32(0.01)
    for spec in parameter_specs(configuration):
        if spec.kind == "normalization_scale":
            tensor = np.ones(spec.shape, dtype=np.float32)
        elif spec.kind == "bias":
            tensor = np.linspace(-0.05, 0.05, num=spec.shape[0], dtype=np.float32)
        else:
            tensor = np.arange(1, np.prod(spec.shape) + 1, dtype=np.float32).reshape(spec.shape)
            tensor *= matrix_offset
            matrix_offset += np.float32(0.005)
        values[spec.name] = tensor
    return values


def _forward_result(
    configuration: ModelConfiguration,
    workload_configuration: WorkloadConfiguration,
    numeric_mode: Literal["bf16", "fp32"],
) -> ForwardResult:
    return forward(
        configuration,
        workload_configuration,
        _parameters(configuration),
        np.array([[0.25, -0.5], [0.75, 0.125]], dtype=np.float32),
        CachedForwardRequest(
            "phase-artifact-test",
            _CONFIGURATION_SHA256,
            ForwardNumericRequest(numeric_mode=numeric_mode, capture_numeric_trace=True),
        ),
    )


def _target(workload_configuration: WorkloadConfiguration) -> Target:
    if workload_configuration.loss_identity == "mean_squared_error":
        return np.array([[0.1, -0.2], [0.3, 0.4]], dtype=np.float32)
    return np.array([0, 1], dtype=np.uint32)


class WhenASelectedForwardManifestIsMapped:
    @pytest.mark.parametrize(
        ("variant_id", "loss_identity", "output_bias", "numeric_mode"),
        (
            pytest.param(
                "benign_mse_output_bias",
                "mean_squared_error",
                True,
                "fp32",
                id="benign-prediction-fp32",
            ),
            pytest.param(
                "adversarial_cross_entropy_biasless_single_apply",
                "softmax_cross_entropy",
                False,
                "bf16",
                id="adversarial-logits-bf16",
            ),
        ),
    )
    def should_emit_every_site_with_one_same_name_pre_round_companion(
        self,
        variant_id: ScenVariantId,
        loss_identity: LossIdentity,
        output_bias: bool,
        numeric_mode: Literal["bf16", "fp32"],
    ) -> None:
        # Given: one traced canonical forward evaluation and its exact SCEN-001 site manifest
        configuration = _configuration(output_bias=output_bias)
        workload_configuration = _workload(loss_identity)
        result = _forward_result(configuration, workload_configuration, numeric_mode)
        sites = scen_forward_comparison_sites(configuration, workload_configuration, variant_id)

        # When: the phase mapper converts selected stored and pre-round values
        records = forward_phase_records(
            configuration,
            workload_configuration,
            result,
            variant_id=variant_id,
            comparison_sites=sites,
        )

        # Then: names, logical storage dtypes, and binary64 companions are complete and exact
        assert tuple(record.name for record in records.stored) == sites
        assert tuple(record.name for record in records.pre_round_companions) == sites
        expected_dtype = TensorDType.BF16 if numeric_mode == "bf16" else TensorDType.FP32
        assert all(record.dtype is expected_dtype for record in records.stored)
        assert all(record.dtype is TensorDType.FP64 for record in records.pre_round_companions)
        output_name = "prediction" if loss_identity == "mean_squared_error" else "logits"
        output_companion = next(
            record for record in records.pre_round_companions if record.name == output_name
        )
        assert result.numeric_trace is not None
        output_trace = next(
            item for item in result.numeric_trace.stores if item.site == "output_projection"
        )
        assert output_companion.payload == output_trace.pre_round.astype("<f8", copy=False).tobytes(
            order="C"
        )


class WhenABfloat16ForwardManifestIsMapped:
    def should_encode_the_physical_two_byte_payload_without_double_rounding(self) -> None:
        # Given: a traced bf16 graph and one selected next-residual-stream value
        configuration = _configuration(output_bias=False)
        workload_configuration = _workload("softmax_cross_entropy")
        variant_id: ScenVariantId = "benign_cross_entropy_biasless"
        result = _forward_result(configuration, workload_configuration, "bf16")
        sites = scen_forward_comparison_sites(configuration, workload_configuration, variant_id)

        # When: the stored values are mapped to TensorPack records
        records = forward_phase_records(
            configuration,
            workload_configuration,
            result,
            variant_id=variant_id,
            comparison_sites=sites,
        )

        # Then: each fp32 carrier contributes only its exact upper bfloat16 bits
        first_value = result.activation_record.blocks[0].next_residual_stream
        expected = (
            np.frombuffer(first_value.astype("<f4", copy=False).tobytes(), dtype="<u4")
            >> np.uint32(16)
        ).astype("<u2")
        assert records.stored[0].dtype is TensorDType.BF16
        assert records.stored[0].payload == expected.tobytes(order="C")
        assert len(records.stored[0].payload) == first_value.size * 2


class WhenACompleteBackwardManifestIsMapped:
    def should_preserve_loss_input_and_canonical_parameter_gradient_order(self) -> None:
        # Given: one traced bf16 forward/backward result with a complete parameter registry
        configuration = _configuration(output_bias=False)
        workload_configuration = _workload("softmax_cross_entropy")
        variant_id: ScenVariantId = "benign_cross_entropy_biasless"
        supplied = _parameters(configuration)
        forward_result = forward(
            configuration,
            workload_configuration,
            supplied,
            np.array([[0.25, -0.5], [0.75, 0.125]], dtype=np.float32),
            CachedForwardRequest(
                "phase-artifact-backward-test",
                _CONFIGURATION_SHA256,
                ForwardNumericRequest(numeric_mode="bf16", capture_numeric_trace=True),
            ),
        )
        result = backward(
            configuration,
            workload_configuration,
            supplied,
            forward_result,
            BackwardRequest(_target(workload_configuration), _CONFIGURATION_SHA256),
        )
        sites = scen_backward_comparison_sites(configuration, workload_configuration, variant_id)

        # When: the backward phase is mapped into exact stored and pre-round records
        records = backward_phase_records(
            configuration,
            workload_configuration,
            result,
            variant_id=variant_id,
            comparison_sites=sites,
        )

        # Then: every role is present once and parameter gradients retain registry order
        assert tuple(record.name for record in records.stored) == sites
        assert tuple(record.name for record in records.pre_round_companions) == sites
        assert records.stored[0].dtype is TensorDType.FP32
        assert records.stored[1].dtype is TensorDType.BF16
        assert all(record.dtype is TensorDType.FP32 for record in records.stored[2:])
        assert all(record.dtype is TensorDType.FP64 for record in records.pre_round_companions)
        assert records.stored[0].payload == np.asarray(result.loss, dtype="<f4").tobytes()
        assert tuple(record.name for record in records.stored[2:]) == tuple(
            spec.name for spec in parameter_specs(configuration)
        )


class WhenAForwardManifestDrifts:
    @pytest.mark.parametrize(
        "mutation",
        (
            pytest.param("missing", id="missing-site"),
            pytest.param("unknown", id="unknown-site"),
            pytest.param("reordered", id="reordered-sites"),
        ),
    )
    def should_refuse_before_emitting_partial_records(self, mutation: ManifestMutation) -> None:
        # Given: one valid forward result and one adjacent manifest mutation
        configuration = _configuration(output_bias=True)
        workload_configuration = _workload("mean_squared_error")
        variant_id: ScenVariantId = "benign_mse_output_bias"
        result = _forward_result(configuration, workload_configuration, "fp32")
        sites = scen_forward_comparison_sites(configuration, workload_configuration, variant_id)
        if mutation == "missing":
            changed = sites[:-1]
        elif mutation == "unknown":
            changed = (*sites[:-1], "unknown_site")
        else:
            changed = tuple(reversed(sites))

        # When: the mapper checks the changed comparison-site manifest
        # Then: it refuses the whole mapping rather than emitting a partial pack
        with pytest.raises(CanonicalReferenceError, match="incomplete or unknown"):
            forward_phase_records(
                configuration,
                workload_configuration,
                result,
                variant_id=variant_id,
                comparison_sites=changed,
            )


class WhenRequiredNumericTraceEvidenceIsMissing:
    def should_refuse_a_forward_companion_gap(self) -> None:
        # Given: a valid traced result whose public trace binding was removed
        configuration = _configuration(output_bias=True)
        workload_configuration = _workload("mean_squared_error")
        variant_id: ScenVariantId = "benign_mse_output_bias"
        valid = _forward_result(configuration, workload_configuration, "fp32")
        changed = replace(valid, numeric_trace=None)
        sites = scen_forward_comparison_sites(configuration, workload_configuration, variant_id)

        # When: the phase mapper requires same-event pre-round companions
        # Then: it refuses instead of silently producing a companion-free artifact
        with pytest.raises(CanonicalReferenceError, match="captured NumericTrace"):
            forward_phase_records(
                configuration,
                workload_configuration,
                changed,
                variant_id=variant_id,
                comparison_sites=sites,
            )

    def should_refuse_one_missing_selected_store(self) -> None:
        # Given: a traced result with only the selected output-projection store removed
        configuration = _configuration(output_bias=True)
        workload_configuration = _workload("mean_squared_error")
        variant_id: ScenVariantId = "benign_mse_output_bias"
        valid = _forward_result(configuration, workload_configuration, "fp32")
        assert valid.numeric_trace is not None
        incomplete_trace = replace(
            valid.numeric_trace,
            stores=tuple(
                item for item in valid.numeric_trace.stores if item.site != "output_projection"
            ),
        )
        changed = replace(valid, numeric_trace=incomplete_trace)
        sites = scen_forward_comparison_sites(configuration, workload_configuration, variant_id)

        # When: the mapper reaches the selected prediction companion
        # Then: it refuses the per-entry gap instead of returning earlier partial records
        with pytest.raises(
            CanonicalReferenceError, match="omits comparison store output_projection"
        ):
            forward_phase_records(
                configuration,
                workload_configuration,
                changed,
                variant_id=variant_id,
                comparison_sites=sites,
            )


class WhenTheBackwardGradientRegistryIsIncomplete:
    def should_refuse_before_emitting_any_gradient_records(self) -> None:
        # Given: a complete result changed to omit its first canonical parameter gradient
        configuration = _configuration(output_bias=False, block_count=3)
        workload_configuration = _workload("mean_squared_error")
        variant_id: ScenVariantId = "adamw32_mse_biasless"
        supplied = _parameters(configuration)
        forward_result = forward(
            configuration,
            workload_configuration,
            supplied,
            np.ones((2, 2), dtype=np.float32),
            CachedForwardRequest(
                "phase-artifact-incomplete-gradient",
                _CONFIGURATION_SHA256,
                ForwardNumericRequest(capture_numeric_trace=True),
            ),
        )
        valid = backward(
            configuration,
            workload_configuration,
            supplied,
            forward_result,
            BackwardRequest(_target(workload_configuration), _CONFIGURATION_SHA256),
        )
        gradients = dict(valid.gradient_registry.entries)
        gradients.pop(next(iter(gradients)))
        changed = replace(
            valid,
            gradient_registry=replace(valid.gradient_registry, entries=gradients),
        )
        sites = scen_backward_comparison_sites(configuration, workload_configuration, variant_id)

        # When: the mapper checks the complete ordered gradient registry
        # Then: it refuses rather than emitting a partial backward artifact
        with pytest.raises(CanonicalReferenceError, match="names or order"):
            backward_phase_records(
                configuration,
                workload_configuration,
                changed,
                variant_id=variant_id,
                comparison_sites=sites,
            )


class WhenAVariantIdentityDisagreesWithItsGraph:
    def should_refuse_the_manifest_without_guessing_an_alias(self) -> None:
        # Given: an MSE biased graph paired with a cross-entropy biasless SCEN identity
        configuration = _configuration(output_bias=True)
        workload_configuration = _workload("mean_squared_error")

        # When: the exact SCEN comparison-site inventory is requested
        # Then: the incompatible identity is rejected before graph values are examined
        with pytest.raises(CanonicalReferenceError, match="disagrees"):
            scen_forward_comparison_sites(
                configuration,
                workload_configuration,
                "benign_cross_entropy_biasless",
            )


class WhenAGoldenBearingManifestUsesAnotherBlockCount:
    def should_refuse_unobserved_extra_or_missing_residual_blocks(self) -> None:
        # Given: a graph with three blocks and an otherwise matching SCEN variant
        configuration = _configuration(output_bias=True, block_count=3)
        workload_configuration = _workload("mean_squared_error")

        # When: its selected forward comparison sites are requested
        # Then: the two-block SCEN manifest refuses the structural mismatch
        with pytest.raises(CanonicalReferenceError, match="require two blocks"):
            scen_forward_comparison_sites(
                configuration, workload_configuration, "benign_mse_output_bias"
            )


class WhenAnOutputBiasGradientTraceSiteIsRequested:
    def should_map_the_canonical_bias_suffix(self) -> None:
        # Given: the canonical output-bias parameter name
        # When: its graph trace site is derived
        trace_site = phase_comparison_id("output_projection.bias", phase="backward")
        # Then: the canonical bias-gradient suffix is retained
        assert trace_site == "output_projection.bias_gradient"
