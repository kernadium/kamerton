"""Focused mode-rounding checks for SCEN input and target artifacts."""

from typing import cast

import numpy as np
import pytest

from kamerton_canonical.configuration import (
    LossIdentity,
    ModelConfiguration,
    WorkloadConfiguration,
)
from kamerton_canonical.data_type import NumericMode
from kamerton_canonical.errors import CanonicalReferenceError
from kamerton_canonical.runner.artifacts import fixture_artifacts as fixture_artifact_module
from kamerton_canonical.runner.artifacts.fixture_artifacts import materialize_mode_fixture
from kamerton_canonical.tensorpack import TensorDType


def _configuration() -> ModelConfiguration:
    return ModelConfiguration(
        input_width=2,
        model_width=2,
        intermediate_width=2,
        block_count=1,
        output_width=3,
        rms_epsilon=1.0e-6,
        output_bias=True,
    )


def _workload(loss_identity: LossIdentity) -> WorkloadConfiguration:
    return WorkloadConfiguration(batch_size=2, loss_identity=loss_identity)


class WhenModeFixturesMaterialize:
    def should_round_float_operands_independently_when_bf16_is_requested(self) -> None:
        # Given: finite fp32 logical values that are not all exactly representable in bf16
        configuration = _configuration()
        workload_configuration = _workload("mean_squared_error")
        input_tensor = np.asarray([[1.003, -2.007], [3.011, -4.015]], dtype=np.float32)
        target = np.asarray([[0.1, 0.2, 0.3], [-0.4, -0.5, -0.6]], dtype=np.float32)

        # When: the bf16 operand artifacts are materialized
        result = materialize_mode_fixture(
            configuration, workload_configuration, input_tensor, target, "bf16"
        )

        # Then: decoded values have zero low fp32 bits and physical records carry bf16 codes
        assert result.input_record.dtype is TensorDType.BF16
        assert result.target_record.dtype is TensorDType.BF16
        assert not bool((result.input_tensor.view(np.uint32) & np.uint32(0xFFFF)).any())
        assert not bool((result.target.view(np.uint32) & np.uint32(0xFFFF)).any())
        assert result.input_record.payload == (
            result.input_tensor.view(np.uint32) >> np.uint32(16)
        ).astype("<u2").tobytes(order="C")

    def should_preserve_exact_fp32_and_uint32_payloads_when_fp32_is_requested(self) -> None:
        # Given: one fp32 input and exact class target
        configuration = _configuration()
        workload_configuration = _workload("softmax_cross_entropy")
        input_tensor = np.asarray([[0.25, -0.5], [0.75, -1.0]], dtype=np.float32)
        target = np.asarray([2, 0], dtype=np.uint32)

        # When: fp32 diagnostic-reference operands are materialized
        result = materialize_mode_fixture(
            configuration, workload_configuration, input_tensor, target, "fp32"
        )

        # Then: the float bytes and integer classes remain exact with their physical dtypes
        assert result.input_record.dtype is TensorDType.FP32
        assert result.target_record.dtype is TensorDType.UINT32
        assert result.input_record.payload == input_tensor.astype("<f4").tobytes(order="C")
        assert result.target_record.payload == target.astype("<u4").tobytes(order="C")
        assert result.target.tobytes(order="C") == target.tobytes(order="C")


class WhenModeFixtureInputsAreInvalid:
    def should_refuse_nonfinite_or_out_of_range_values_when_materialized(self) -> None:
        # Given: either a non-finite float operand or out-of-range class target
        configuration = _configuration()
        mse = _workload("mean_squared_error")
        cross_entropy = _workload("softmax_cross_entropy")
        finite_input = np.zeros((2, 2), dtype=np.float32)
        nonfinite_input = finite_input.copy()
        nonfinite_input[0, 0] = np.float32(np.inf)

        # When: either malformed fixture is materialized
        # Then: strict generation refuses before producing records
        with pytest.raises(CanonicalReferenceError, match="finite"):
            materialize_mode_fixture(
                configuration,
                mse,
                nonfinite_input,
                np.zeros((2, 3), dtype=np.float32),
                "bf16",
            )
        with pytest.raises(CanonicalReferenceError, match="out of range"):
            materialize_mode_fixture(
                configuration,
                cross_entropy,
                finite_input,
                np.asarray([0, 3], dtype=np.uint32),
                "fp32",
            )

    def should_refuse_shape_or_mode_substitution_when_materialized(self) -> None:
        # Given: one wrong-shaped input and an unsupported numeric mode
        configuration = _configuration()
        workload_configuration = _workload("softmax_cross_entropy")
        target = np.asarray([0, 1], dtype=np.uint32)

        # When: each substitution reaches the materializer
        # Then: no reshape or dtype fallback occurs
        with pytest.raises(CanonicalReferenceError, match="shape"):
            materialize_mode_fixture(
                configuration,
                workload_configuration,
                np.zeros((1, 2), dtype=np.float32),
                target,
                "fp32",
            )
        with pytest.raises(CanonicalReferenceError, match="exactly fp32 or bf16"):
            materialize_mode_fixture(
                configuration,
                workload_configuration,
                np.zeros((2, 2), dtype=np.float32),
                target,
                cast(NumericMode, "fp16"),
            )

    @pytest.mark.parametrize(
        "mutation",
        (
            pytest.param("configuration", id="configuration-type"),
            pytest.param("bf16-carrier", id="inexact-bfloat16-carrier"),
        ),
    )
    def should_refuse_foreign_boundary_values_when_materialized(self, mutation: str) -> None:
        # Given: a foreign graph value or an inexact bf16 physical carrier
        # When: the corresponding fixture boundary validates the value
        # Then: no artifact is emitted from the foreign representation
        with pytest.raises(CanonicalReferenceError):
            if mutation == "configuration":
                materialize_mode_fixture(
                    cast(ModelConfiguration, object()),
                    _workload("softmax_cross_entropy"),
                    np.zeros((2, 2), dtype=np.float32),
                    np.asarray([0, 1], dtype=np.uint32),
                    "fp32",
                )
            else:
                fixture_artifact_module._float_record(
                    "input", np.array([1.1], dtype=np.float32), "bf16"
                )
