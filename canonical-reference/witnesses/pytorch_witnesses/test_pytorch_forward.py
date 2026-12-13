"""Compact evidence for the pinned CPU PyTorch forward witness."""

import sys
from collections.abc import Iterator

import numpy
import pytest
import torch
from numpy.typing import NDArray

from kamerton_canonical.configuration import (
    ModelConfiguration,
    WorkloadConfiguration,
)
from kamerton_canonical.engine import (
    CachedForwardRequest,
    ParameterSpec,
    forward,
    parameter_specs,
)
from witnesses.pytorch_witnesses.pytorch_environment import require_pinned_runtime
from witnesses.pytorch_witnesses.pytorch_forward import (
    DiagnosticDeltaRecord,
    WitnessDtype,
    WitnessEnvironmentError,
    diagnostic_delta_record,
    load_parameters,
    pytorch_forward,
)


def _configuration(*, output_bias: bool) -> ModelConfiguration:
    return ModelConfiguration(
        input_width=2,
        model_width=3,
        intermediate_width=2,
        block_count=1,
        output_width=2,
        rms_epsilon=1.0e-6,
        output_bias=output_bias,
    )


def _workload() -> WorkloadConfiguration:
    return WorkloadConfiguration(batch_size=2, loss_identity=None)


def _parameter_value(spec: ParameterSpec, ordinal: int) -> NDArray[numpy.float32]:
    if spec.kind == "normalization_scale":
        return numpy.ones(spec.shape, dtype=numpy.float32)
    if spec.kind == "bias":
        return numpy.array([0.25, -0.5], dtype=numpy.float32)
    values = numpy.arange(numpy.prod(spec.shape), dtype=numpy.float32).reshape(spec.shape)
    return (values + numpy.float32(1.0)) * numpy.float32(0.05 + 0.01 * ordinal)


def _parameters(configuration: ModelConfiguration) -> dict[str, NDArray[numpy.float32]]:
    return {
        spec.name: _parameter_value(spec, ordinal)
        for ordinal, spec in enumerate(parameter_specs(configuration))
    }


def _forward_cases() -> Iterator[tuple[bool, WitnessDtype]]:
    for output_bias in (False, True):
        for dtype_identity in ("float32", "float64"):
            yield output_bias, dtype_identity


class WhenParametersAreLoaded:
    @pytest.mark.parametrize("dtype_identity", ["float32", "float64"], ids=["fp32", "f64"])
    def should_preserve_exact_values_when_loading_or_widening(
        self, dtype_identity: WitnessDtype
    ) -> None:
        # Given: validated binary32 parameters including a sign-bearing zero
        configuration = _configuration(output_bias=True)
        supplied = _parameters(configuration)
        supplied["input_projection.weight"][0, 0] = numpy.float32(-0.0)
        expected = {
            name: value.astype(
                numpy.float32 if dtype_identity == "float32" else numpy.float64,
                copy=True,
            )
            for name, value in supplied.items()
        }

        # When: the witness copies the registry into the requested Torch precision
        loaded = load_parameters(configuration, supplied, dtype_identity)

        # Then: exact binary32 bits survive either direct loading or widening and round-trip
        for name, expected_value in expected.items():
            numpy.testing.assert_array_equal(loaded[name].numpy(), expected_value)
            round_trip = loaded[name].numpy().astype(numpy.float32).view(numpy.uint32)
            numpy.testing.assert_array_equal(round_trip, supplied[name].view(numpy.uint32))

    def should_isolate_loaded_values_when_the_caller_mutates_parameters(self) -> None:
        # Given: loaded parameters and independent snapshots of their Torch values
        configuration = _configuration(output_bias=True)
        supplied = _parameters(configuration)
        loaded = load_parameters(configuration, supplied, "float32")
        snapshots = {name: value.clone() for name, value in loaded.items()}

        # When: the caller overwrites every source array after loading
        for value in supplied.values():
            value.fill(numpy.float32(99.0))

        # Then: the witness-owned Torch values retain their original bytes
        for name, expected in snapshots.items():
            assert torch.equal(loaded[name], expected)


class WhenTheForwardWitnessRuns:
    @pytest.mark.parametrize(
        ("output_bias", "dtype_identity"),
        tuple(_forward_cases()),
        ids=["biasless-fp32", "biasless-f64", "biased-fp32", "biased-f64"],
    )
    def should_return_finite_contract_shaped_values_when_inputs_are_nonzero(
        self, output_bias: bool, dtype_identity: WitnessDtype
    ) -> None:
        # Given: a complete graph variant and a nonzero binary32 input batch
        configuration = _configuration(output_bias=output_bias)
        supplied = _parameters(configuration)
        input_tensor = numpy.array([[0.2, -0.4], [0.6, 0.1]], dtype=numpy.float32)

        # When: the CPU witness evaluates the selected precision leg
        observed = pytorch_forward(
            configuration, _workload(), supplied, input_tensor, dtype_identity
        )

        # Then: the result has the GRAPH-001 output shape, selected dtype, and finite values
        assert tuple(observed.shape) == (2, 2)
        assert observed.dtype == (torch.float32 if dtype_identity == "float32" else torch.float64)
        assert bool(torch.isfinite(observed).all())

    @pytest.mark.parametrize(
        ("output_bias", "dtype_identity"),
        tuple(_forward_cases()),
        ids=["biasless-fp32", "biasless-f64", "biased-fp32", "biased-f64"],
    )
    def should_preserve_the_exact_origin_or_head_bias_when_the_input_is_zero(
        self, output_bias: bool, dtype_identity: WitnessDtype
    ) -> None:
        # Given: a zero input and either conditional output-head configuration
        configuration = _configuration(output_bias=output_bias)
        supplied = _parameters(configuration)
        input_tensor = numpy.zeros((2, 2), dtype=numpy.float32)
        expected_dtype = numpy.float32 if dtype_identity == "float32" else numpy.float64
        expected = (
            numpy.broadcast_to(
                supplied["output_projection.bias"].astype(expected_dtype),
                (2, 2),
            )
            if output_bias
            else numpy.zeros((2, 2), dtype=expected_dtype)
        )

        # When: the CPU witness evaluates the origin in the selected precision leg
        observed = pytorch_forward(
            configuration, _workload(), supplied, input_tensor, dtype_identity
        )

        # Then: the only possible nonzero output is the exact widened or loaded head bias
        numpy.testing.assert_array_equal(observed.numpy(), expected)


class WhenThePinnedRuntimeDrifts:
    @pytest.mark.parametrize(
        "version",
        [(3, 13, 8), (3, 15, 8), (4, 14, 8)],
        ids=["python-3.13", "python-3.15", "python-4.14"],
    )
    def should_refuse_before_forward_when_the_python_minor_version_changes(
        self, monkeypatch: pytest.MonkeyPatch, version: tuple[int, int, int]
    ) -> None:
        # Given: a valid graph in a process outside the selected CPython minor version.
        configuration = _configuration(output_bias=False)
        supplied = _parameters(configuration)
        original = {name: value.copy() for name, value in supplied.items()}
        input_tensor = numpy.zeros((2, 2), dtype=numpy.float32)
        monkeypatch.setattr(sys, "version_info", version)

        # When: the witness verifies the environment before loading parameters
        with pytest.raises(
            WitnessEnvironmentError,
            match=r"requires Python 3\.14, got ",
        ):
            pytorch_forward(configuration, _workload(), supplied, input_tensor, "float32")

        # Then: every caller-owned parameter remains unchanged by the refusal
        assert supplied.keys() == original.keys()
        assert all(numpy.array_equal(supplied[name], value) for name, value in original.items())

    @pytest.mark.parametrize("patch", [0, 7, 99], ids=["patch-0", "patch-7", "patch-99"])
    def should_admit_patch_changes_within_the_selected_python_minor(
        self, monkeypatch: pytest.MonkeyPatch, patch: int
    ) -> None:
        # Given: the exact pinned library versions and another patch of CPython 3.14.
        monkeypatch.setattr(sys, "version_info", (3, 14, patch))
        # When: runtime admission checks versions and the existing thread profile.
        require_pinned_runtime()
        # Then: patch changes are admitted without altering the single-thread witness profile.
        assert torch.get_num_threads() == 1
        assert torch.get_num_interop_threads() == 1

    def should_refuse_before_forward_when_the_torch_version_changes(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Given: a valid graph in a process reporting an unpinned Torch version
        configuration = _configuration(output_bias=False)
        supplied = _parameters(configuration)
        input_tensor = numpy.zeros((2, 2), dtype=numpy.float32)
        monkeypatch.setattr(torch, "__version__", "2.12.0+cpu")

        # When: the witness verifies the environment before loading parameters
        with pytest.raises(WitnessEnvironmentError, match=r"requires Torch 2\.15\.0\+cpu"):
            pytorch_forward(configuration, _workload(), supplied, input_tensor, "float32")

        # Then: every caller-owned parameter remains unchanged by the refusal
        assert all(bool(numpy.isfinite(value).all()) for value in supplied.values())


class WhenThreeForwardLegsAreCompared:
    def should_report_pairwise_deltas_without_a_tolerance_verdict(self) -> None:
        # Given: canonical, Torch-fp32, and Torch-f64 outputs for the same graph and input
        configuration = _configuration(output_bias=True)
        supplied = _parameters(configuration)
        input_tensor = numpy.array([[0.2, -0.4], [0.6, 0.1]], dtype=numpy.float32)
        canonical_output = forward(
            configuration,
            _workload(),
            supplied,
            input_tensor,
            CachedForwardRequest("witness-batch", "c" * 64),
        ).output
        pytorch_float32 = pytorch_forward(
            configuration, _workload(), supplied, input_tensor, "float32"
        )
        pytorch_float64 = pytorch_forward(
            configuration, _workload(), supplied, input_tensor, "float64"
        )

        # When: the diagnostic reporter measures all three pairwise maximum absolute deltas
        record = diagnostic_delta_record(canonical_output, pytorch_float32, pytorch_float64)

        # Then: it emits finite distances and no pass/fail field before TOL-001 exists
        assert isinstance(record, DiagnosticDeltaRecord)
        assert record.canonical_numerics_id == "canonical_r32_pinned_numpy_2_5_5_v1"
        assert record.pytorch_witness_id == "pytorch_2_15_0_cpu_forward_diagnostic_v1"
        assert record.pytorch_wheel_sha256 == (
            "f089c94912c955269a20e5fee6b6a371209b610849c9ece26e908a748d87a723"
        )
        assert all(
            numpy.isfinite(delta) and delta >= 0.0
            for delta in (
                record.canonical_to_pytorch_float32_maximum_absolute_delta,
                record.canonical_to_pytorch_float64_maximum_absolute_delta,
                record.pytorch_float32_to_float64_maximum_absolute_delta,
            )
        )
        assert not hasattr(record, "passed")
