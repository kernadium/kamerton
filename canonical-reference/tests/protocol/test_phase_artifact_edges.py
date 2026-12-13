"""Refusal edges for SCEN-001 phase artifact records."""

import hashlib
from dataclasses import replace
from typing import Literal, cast

import numpy as np
import pytest

from kamerton_canonical.configuration import ModelConfiguration, WorkloadConfiguration
from kamerton_canonical.diagnostics.tolerance_comparison_identity import phase_comparison_id
from kamerton_canonical.engine.inference import ForwardResult
from kamerton_canonical.engine.training import BackwardRequest, BackwardResult, backward
from kamerton_canonical.errors import CanonicalReferenceError
from kamerton_canonical.kernels.numeric_trace import NumericTrace, StoreTrace
from kamerton_canonical.runner.artifacts import phase_artifacts as phase_artifact_module
from kamerton_canonical.runner.artifacts.phase_artifacts import (
    PhaseTensorRecords,
    ScenVariantId,
    backward_phase_records,
    forward_phase_records,
    scen_backward_comparison_sites,
    scen_forward_comparison_sites,
)
from kamerton_canonical.tensorpack import (
    TensorDType,
    TensorPackResourceBudget,
    TensorRecord,
    decode_tensorpack,
    encode_tensorpack,
)
from tests.protocol.test_phase_artifacts import (
    _CONFIGURATION_SHA256,
    _forward_result,
    _parameters,
    _target,
)
from tests.protocol.test_phase_artifacts import _configuration as _phase_configuration
from tests.protocol.test_phase_artifacts import _workload as _phase_workload


def _tensor_record(name: str, dtype: TensorDType, shape: tuple[int, ...] = (1,)) -> TensorRecord:
    return TensorRecord(name=name, dtype=dtype, shape=shape, payload=bytes(dtype.byte_count))


def _configuration() -> ModelConfiguration:
    return ModelConfiguration(
        input_width=1,
        model_width=1,
        intermediate_width=1,
        block_count=2,
        output_width=1,
        rms_epsilon=2.0**-20,
        output_bias=True,
    )


def _workload() -> WorkloadConfiguration:
    return WorkloadConfiguration(batch_size=1, loss_identity="softmax_cross_entropy")


class WhenPhaseRecordPairingIsMalformed:
    @pytest.mark.parametrize(
        "mutation",
        (
            pytest.param("empty", id="empty"),
            pytest.param("name", id="name-mismatch"),
            pytest.param("stored-dtype", id="stored-fp64"),
            pytest.param("companion-dtype", id="companion-not-fp64"),
            pytest.param("shape", id="shape-mismatch"),
        ),
    )
    def should_refuse_an_unpaired_record_set(self, mutation: str) -> None:
        # Given: one adjacent mutation of an otherwise exact stored/pre-round pair
        stored: tuple[TensorRecord, ...] = (_tensor_record("site", TensorDType.FP32),)
        companion: tuple[TensorRecord, ...] = (_tensor_record("site", TensorDType.FP64),)
        if mutation == "empty":
            stored = ()
            companion = ()
        elif mutation == "name":
            companion = (_tensor_record("other", TensorDType.FP64),)
        elif mutation == "stored-dtype":
            stored = (_tensor_record("site", TensorDType.FP64),)
        elif mutation == "companion-dtype":
            companion = (_tensor_record("site", TensorDType.FP32),)
        elif mutation == "shape":
            companion = (_tensor_record("site", TensorDType.FP64, (1, 1)),)

        # When: the immutable pair is constructed
        # Then: malformed pairing is rejected before it can enter a TensorPack
        with pytest.raises(CanonicalReferenceError):
            PhaseTensorRecords(stored, companion)


class WhenAComparisonPayloadIsNotRepresentable:
    @pytest.mark.parametrize(
        "mutation",
        (
            pytest.param("stored-nonfinite", id="stored-nonfinite"),
            pytest.param("bf16-inexact", id="bf16-inexact"),
            pytest.param("companion-nonfinite", id="companion-nonfinite"),
        ),
    )
    def should_refuse_before_record_encoding(self, mutation: str) -> None:
        # Given: one invalid stored or pre-round comparison payload
        # When: the phase mapper attempts to encode the payload
        # Then: the invalid numerical representation is rejected
        with pytest.raises(CanonicalReferenceError):
            if mutation == "stored-nonfinite":
                phase_artifact_module._stored_record(
                    "site", np.array([np.inf], dtype=np.float32), "fp32"
                )
            elif mutation == "bf16-inexact":
                phase_artifact_module._stored_record(
                    "site", np.array([1.1], dtype=np.float32), "bf16"
                )
            else:
                phase_artifact_module._pre_round_record(
                    "site", np.array([np.inf], dtype=np.float64)
                )


class WhenAVariantFallsOutsideTheClosedRoster:
    @pytest.mark.parametrize(
        "mutation",
        (
            pytest.param("variant", id="unknown-variant"),
            pytest.param("configuration", id="wrong-configuration-type"),
        ),
    )
    def should_refuse_before_selecting_sites(self, mutation: str) -> None:
        # Given: either an unknown variant or a noncanonical configuration object
        configuration = _configuration()
        variant = "hybrid_cross_entropy_output_bias"
        if mutation == "variant":
            variant = "unknown"
        else:
            configuration = cast(ModelConfiguration, object())

        # When: the phase manifest is selected
        # Then: the closed roster boundary rejects the foreign identity
        with pytest.raises(CanonicalReferenceError):
            phase_artifact_module.scen_forward_comparison_sites(
                configuration,
                _workload(),
                cast(phase_artifact_module.ScenVariantId, variant),
            )


class WhenABiasedCrossEntropyVariantIsSelected:
    @pytest.mark.parametrize(
        "variant_id",
        (
            pytest.param("adamw32_cross_entropy_output_bias", id="adamw32"),
            pytest.param("hybrid_cross_entropy_output_bias", id="hybrid"),
        ),
    )
    def should_select_the_logits_manifest(self, variant_id: str) -> None:
        # Given: one closed-roster biased cross-entropy variant
        configuration = _configuration()

        # When: its forward comparison manifest is selected
        sites = phase_artifact_module.scen_forward_comparison_sites(
            configuration, _workload(), cast(phase_artifact_module.ScenVariantId, variant_id)
        )

        # Then: the output comparison role is logits
        assert sites[-1] == "logits"


class WhenNumericTraceStoresAreMalformed:
    @pytest.mark.parametrize(
        "mutation",
        (
            pytest.param("duplicate", id="duplicate-store"),
            pytest.param("mismatch", id="stored-value-mismatch"),
        ),
    )
    def should_refuse_before_pairing(self, mutation: str) -> None:
        # Given: one exact store changed by duplication or value drift
        stored = np.array([1.0], dtype=np.float32)
        trace = StoreTrace("site", "fp32", np.array([1.0], dtype=np.float64), stored)

        # When: the trace store is indexed or paired
        # Then: malformed evidence is rejected before record construction
        with pytest.raises(CanonicalReferenceError):
            if mutation == "duplicate":
                phase_artifact_module._store_index(NumericTrace((trace, trace), (), (), ()))
            else:
                phase_artifact_module._require_trace_store(
                    {"site": trace}, "site", np.array([2.0], dtype=np.float32), "fp32"
                )


class WhenAParameterNameHasNoGradientStore:
    def should_refuse_instead_of_inventing_a_trace_site(self) -> None:
        # Given: a parameter name outside every GRAPH-001 gradient suffix
        # When: its trace site is requested
        # Then: no synthetic mapping is invented
        with pytest.raises(CanonicalReferenceError, match="has no GRAPH-001 gradient store"):
            phase_comparison_id("unknown_parameter", phase="backward")


class WhenAnIdentityOnlyComparisonSiteIsTransported:
    @pytest.mark.parametrize(
        ("phase", "site", "expected"),
        (
            pytest.param("forward", "prediction", "output_projection", id="prediction"),
            pytest.param("forward", "logits", "output_projection", id="logits"),
            pytest.param(
                "forward",
                "blocks.00000000.next_residual_stream",
                "blocks.00000000.next_residual_stream",
                id="residual",
            ),
            pytest.param("backward", "loss", "loss", id="loss"),
            pytest.param(
                "backward", "input_gradient", "input_projection.input_gradient", id="input-gradient"
            ),
            pytest.param(
                "backward",
                "final_normalization.normalization_scale",
                "final_normalization.scale_gradient",
                id="final-scale",
            ),
            pytest.param(
                "backward",
                "blocks.00000000.normalization_scale",
                "blocks.00000000.normalization.scale_gradient",
                id="block-scale",
            ),
            pytest.param(
                "backward",
                "output_projection.weight",
                "output_projection.weight_gradient",
                id="weight",
            ),
            pytest.param(
                "backward", "output_projection.bias", "output_projection.bias_gradient", id="bias"
            ),
        ),
    )
    def should_round_trip_the_authored_identity_when_a_phase_role_is_serialized(
        self, phase: Literal["forward", "backward"], site: str, expected: str
    ) -> None:
        # Given: independently authored GRAPH-001 role-to-trace spellings and one FP32 zero.
        record = _tensor_record(phase_comparison_id(site, phase=phase), TensorDType.FP32)
        # When: the identity-only leaf's result crosses the existing authenticated wire codec.
        payload = encode_tensorpack((record,))
        restored = decode_tensorpack(
            payload,
            expected_sha256=hashlib.sha256(payload).hexdigest(),
            resource_budget=TensorPackResourceBudget(
                maximum_file_byte_count=len(payload),
                maximum_tensor_count=1,
                maximum_total_payload_byte_count=4,
            ),
        )
        # Then: the actual decoded identity equals its authored spelling, not a guessed alias.
        assert restored == (record,)
        assert restored[0].name == expected
        assert restored[0].payload == bytes(4)

    @pytest.mark.parametrize(
        "site",
        ("unknown_parameter", "output_projection", "blocks.00000000"),
        ids=("unknown", "head-without-parameter", "block-without-parameter"),
    )
    def should_refuse_an_unmapped_parameter_when_a_backward_identity_is_requested(
        self, site: str
    ) -> None:
        # Given: adjacent names without any registered backward parameter suffix.
        # When: the designated identity leaf is called, without an engine or producer.
        # Then: no trace identity is invented for the foreign parameter.
        with pytest.raises(CanonicalReferenceError, match="has no GRAPH-001 gradient store"):
            phase_comparison_id(site, phase="backward")


class WhenAForwardResultEnvelopeDrifts:
    @pytest.mark.parametrize(
        "mutation",
        (
            pytest.param("wrong-type", id="wrong-result-type"),
            pytest.param("mode", id="mode-mismatch"),
            pytest.param("capture", id="capture-disabled"),
            pytest.param("output", id="output-mismatch"),
            pytest.param("trace", id="trace-store-mismatch"),
        ),
    )
    def should_refuse_before_emitting_records(self, mutation: str) -> None:
        # Given: one valid result with exactly one envelope invariant changed
        configuration = _phase_configuration(output_bias=True)
        workload_configuration = _phase_workload("mean_squared_error")
        variant_id: ScenVariantId = "benign_mse_output_bias"
        result = _forward_result(configuration, workload_configuration, "fp32")
        if mutation == "wrong-type":
            result = cast(ForwardResult, object())
        elif mutation == "mode":
            result = replace(result, numeric_mode="bf16")
        elif mutation == "capture":
            result = replace(result, capture_numeric_trace=False)
        elif mutation == "output":
            result = replace(result, output=np.zeros_like(result.output))
        else:
            assert result.numeric_trace is not None
            first = replace(result.numeric_trace.stores[0], numeric_mode="bf16")
            result = replace(result, numeric_trace=replace(result.numeric_trace, stores=(first,)))

        # When: forward records are requested from the changed envelope
        # Then: the phase boundary refuses it without emitting a partial set
        with pytest.raises(CanonicalReferenceError):
            forward_phase_records(
                configuration,
                workload_configuration,
                result,
                variant_id=variant_id,
                comparison_sites=scen_forward_comparison_sites(
                    configuration, workload_configuration, variant_id
                ),
            )


class WhenABackwardResultEnvelopeDrifts:
    @pytest.mark.parametrize(
        "mutation",
        (
            pytest.param("wrong-type", id="wrong-result-type"),
            pytest.param("capture", id="capture-disabled"),
            pytest.param("input", id="input-shape"),
        ),
    )
    def should_refuse_before_emitting_records(self, mutation: str) -> None:
        # Given: a complete backward result with one envelope invariant changed
        configuration = _phase_configuration(output_bias=False, block_count=3)
        workload_configuration = _phase_workload("mean_squared_error")
        variant_id: ScenVariantId = "adamw32_mse_biasless"
        supplied = _parameters(configuration)
        result = backward(
            configuration,
            workload_configuration,
            supplied,
            _forward_result(configuration, workload_configuration, "fp32"),
            BackwardRequest(_target(workload_configuration), _CONFIGURATION_SHA256),
        )
        if mutation == "wrong-type":
            result = cast(BackwardResult, object())
        elif mutation == "capture":
            result = replace(result, capture_numeric_trace=False)
        else:
            result = replace(result, input_gradient=result.input_gradient[:, :1])

        # When: backward records are requested from the changed envelope
        # Then: the phase boundary rejects it before any gradient record is emitted
        with pytest.raises(CanonicalReferenceError):
            backward_phase_records(
                configuration,
                workload_configuration,
                result,
                variant_id=variant_id,
                comparison_sites=scen_backward_comparison_sites(
                    configuration, workload_configuration, variant_id
                ),
            )


class WhenTheSelectedForwardSiteIsAbsentFromTheMapper:
    def should_refuse_the_unknown_internal_catalog_entry(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Given: a valid result and an internally selected site without a value mapping
        configuration = _phase_configuration(output_bias=True)
        workload_configuration = _phase_workload("mean_squared_error")
        variant_id: ScenVariantId = "benign_mse_output_bias"
        result = _forward_result(configuration, workload_configuration, "fp32")
        monkeypatch.setattr(
            phase_artifact_module,
            "scen_forward_comparison_sites",
            lambda _configuration, _workload, _variant_id: ("unknown_site",),
        )

        # When: the internally inconsistent site catalog is mapped
        # Then: the phase boundary rejects the unknown entry explicitly
        with pytest.raises(CanonicalReferenceError, match="unknown forward comparison site"):
            forward_phase_records(
                configuration,
                workload_configuration,
                result,
                variant_id=variant_id,
                comparison_sites=("unknown_site",),
            )
