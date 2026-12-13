"""Activation-cache store boundaries and immutable snapshot validation."""

from dataclasses import replace

import numpy as np
import pytest
from numpy.typing import NDArray

from kamerton_canonical.data_type import store_float_tensor
from kamerton_canonical.engine import (
    BackwardRequest,
    ForwardNumericRequest,
    backward,
    forward,
)
from kamerton_canonical.engine.activation_cache import validate_activation_record
from kamerton_canonical.errors import CanonicalReferenceError
from tests.engine.graph_test_support import (
    _CONFIGURATION_SHA256,
    _forward_request,
    configuration,
    parameters,
    workload,
)


def _assert_bfloat16_container(tensor: NDArray[np.float32]) -> None:
    assert tensor.dtype == np.dtype(np.float32)
    assert bool(np.all((tensor.view(np.uint32) & np.uint32(0xFFFF)) == 0))


class WhenBfloat16ModeTraversesTheForwardCache:
    def should_round_every_retained_activation_store(self) -> None:
        # Given: one nonzero graph evaluated under the bf16 activation-store mode
        config = configuration()
        supplied = parameters(config)
        input_tensor = np.array([[0.2, -0.4], [0.6, 0.1]], dtype=np.float32)

        # When: forward records the selected mode and activation cache
        result = forward(
            config,
            workload(),
            supplied,
            input_tensor,
            _forward_request(
                "test-batch",
                ForwardNumericRequest(numeric_mode="bf16"),
            ),
        )
        record = result.activation_record
        block = record.blocks[0]

        # Then: all retained activation boundaries use exact bf16 values in fp32 containers
        assert result.numeric_mode == record.numeric_mode == "bf16"
        retained = (
            result.output,
            record.input_tensor,
            record.final_normalized,
            block.normalized,
            block.up_projection,
            block.gate_projection,
            block.gated_activation,
            block.next_residual_stream,
        )
        for tensor in retained:
            _assert_bfloat16_container(tensor)
        gate_f64 = block.gate_projection.astype(np.float64)
        sigmoid_gate = np.empty_like(gate_f64)
        nonnegative = gate_f64 >= 0.0
        sigmoid_gate[nonnegative] = 1.0 / (1.0 + np.exp(-gate_f64[nonnegative]))
        exponential = np.exp(gate_f64[~nonnegative])
        sigmoid_gate[~nonnegative] = exponential / (1.0 + exponential)
        expected_gated = store_float_tensor(
            block.up_projection.astype(np.float64) * gate_f64 * sigmoid_gate,
            "bf16",
        )
        np.testing.assert_array_equal(block.gated_activation, expected_gated)
        assert not hasattr(block, "sigmoid_gate")
        assert not hasattr(block, "silu_gate")
        np.testing.assert_array_equal(
            block.next_residual_stream, record.final_normalization.residual_stream
        )


class WhenCallerMutatesInputsAfterForward:
    def should_use_the_forward_snapshots(self) -> None:
        # Given: baseline gradients and caller-mutated input and output arrays
        config = configuration()
        supplied = parameters(config)
        target = np.array([[0.1, -0.2], [0.3, 0.4]], dtype=np.float32)
        input_tensor = np.array([[0.2, -0.4], [0.6, 0.1]], dtype=np.float32)
        expected_forward = forward(
            config,
            workload(),
            supplied,
            input_tensor,
            _forward_request("expected-batch"),
        )
        expected = backward(
            config,
            workload(),
            supplied,
            expected_forward,
            BackwardRequest(target, _CONFIGURATION_SHA256),
        )
        result = forward(
            config,
            workload(),
            supplied,
            input_tensor,
            _forward_request("observed-batch"),
        )
        input_tensor.fill(np.float32(99.0))
        result.output.fill(np.float32(-99.0))

        # When: backward runs from the forward record after caller mutation
        observed = backward(
            config,
            workload(),
            supplied,
            result,
            BackwardRequest(target, _CONFIGURATION_SHA256),
        )

        # Then: loss and gradients equal those computed before caller mutation
        assert observed.loss == expected.loss
        np.testing.assert_array_equal(observed.input_gradient, expected.input_gradient)
        for name in expected.gradient_registry.entries:
            np.testing.assert_array_equal(
                observed.gradient_registry.entries[name],
                expected.gradient_registry.entries[name],
            )


class WhenForwardCacheSnapshotsAreInspected:
    def should_refuse_writeability_and_replaced_bytes(self) -> None:
        # Given: every ndarray retained by a forward activation record
        config = configuration()
        supplied = parameters(config)
        valid = forward(
            config,
            workload(),
            supplied,
            np.ones((2, 2), dtype=np.float32),
            _forward_request("test-batch"),
        )
        record = valid.activation_record
        block = record.blocks[0]
        retained = (
            record.input_tensor,
            record.output,
            record.final_normalized,
            record.final_normalization.residual_stream,
            record.final_normalization.scale,
            record.final_normalization.inverse_root_mean_square,
            block.normalized,
            block.up_projection,
            block.gate_projection,
            block.gated_activation,
            block.next_residual_stream,
            block.normalization.residual_stream,
            block.normalization.scale,
            block.normalization.inverse_root_mean_square,
        )

        # When: callers try to re-enable writes or substitute altered immutable bytes
        for tensor in retained:
            with pytest.raises(ValueError, match="WRITEABLE"):
                tensor.flags.writeable = True
        modified = record.input_tensor.copy()
        modified[0, 0] += np.float32(1.0)
        immutable_replacement = np.frombuffer(
            modified.tobytes(order="C"), dtype=np.float32
        ).reshape(modified.shape)
        changed_record = replace(record, input_tensor=immutable_replacement)
        drifted = replace(valid, activation_record=changed_record)

        # Then: bytes backing stays immutable and backward refuses substituted cache content
        with pytest.raises(CanonicalReferenceError, match="integrity digest"):
            backward(
                config,
                workload(),
                supplied,
                drifted,
                BackwardRequest(np.zeros((2, 2), dtype=np.float32), _CONFIGURATION_SHA256),
            )

    def should_refuse_a_different_full_graph_configuration(self) -> None:
        # Given: a valid cache and a shape-compatible configuration with a different epsilon
        config = configuration()
        supplied = parameters(config)
        valid = forward(
            config,
            workload(),
            supplied,
            np.ones((2, 2), dtype=np.float32),
            _forward_request("test-batch"),
        )
        changed_config = replace(config, rms_epsilon=2.0e-6)

        # When: backward validates the configuration sealed into the cache
        # Then: it refuses even though parameter names and tensor shapes remain compatible
        with pytest.raises(CanonicalReferenceError, match="integrity digest"):
            backward(
                changed_config,
                workload(),
                supplied,
                valid,
                BackwardRequest(np.zeros((2, 2), dtype=np.float32), _CONFIGURATION_SHA256),
            )


class WhenAnActivationRecordSnapshotIsStructurallyInvalid:
    def should_refuse_invalid_snapshot_storage(self) -> None:
        # Given: valid cache bytes copied into caller-owned NumPy allocations
        config = configuration()
        supplied = parameters(config)
        valid = forward(
            config,
            workload(),
            supplied,
            np.ones((2, 2), dtype=np.float32),
            _forward_request("bad-backing"),
        )
        record = valid.activation_record
        writable = record.input_tensor.copy()
        readonly = writable.copy()
        readonly.flags.writeable = False
        wrong_dtype = record.input_tensor.astype(np.float64)
        wrong_shape = record.input_tensor.reshape((1, 4))

        # When: validation inspects replacements that violate each snapshot storage invariant
        # Then: none can masquerade as an exact immutable retained tensor
        with pytest.raises(CanonicalReferenceError, match="exact NumPy float32 tensor"):
            validate_activation_record(
                config,
                workload(),
                replace(record, input_tensor=wrong_dtype),  # type: ignore[arg-type]  # negative control: runtime refusal probe
            )
        with pytest.raises(CanonicalReferenceError, match="shape \\(2, 2\\)"):
            validate_activation_record(
                config, workload(), replace(record, input_tensor=wrong_shape)
            )
        with pytest.raises(CanonicalReferenceError, match="immutable contiguous"):
            validate_activation_record(config, workload(), replace(record, input_tensor=writable))
        with pytest.raises(CanonicalReferenceError, match="immutable bytes backing"):
            validate_activation_record(config, workload(), replace(record, input_tensor=readonly))

    def should_refuse_foreign_structure_and_identity_fields(self) -> None:
        # Given: a valid record and values that imitate public cache containers
        config = configuration()
        supplied = parameters(config)
        record = forward(
            config,
            workload(),
            supplied,
            np.ones((2, 2), dtype=np.float32),
            _forward_request("bad-structure"),
        ).activation_record

        # When: validation receives foreign top-level or block container types
        # Then: each exact-type boundary refuses before cache bytes can be used
        with pytest.raises(CanonicalReferenceError, match="exact types"):
            validate_activation_record(config, workload(), object())  # type: ignore[arg-type]  # negative control: runtime refusal probe
        with pytest.raises(CanonicalReferenceError, match="exact types"):
            validate_activation_record(object(), workload(), record)  # type: ignore[arg-type]  # negative control: runtime refusal probe
        with pytest.raises(CanonicalReferenceError, match="block count"):
            validate_activation_record(
                config,
                workload(),
                replace(record, blocks=list(record.blocks)),  # type: ignore[arg-type]  # negative control: runtime refusal probe
            )
        with pytest.raises(CanonicalReferenceError, match="block structure"):
            validate_activation_record(config, workload(), replace(record, blocks=(object(),)))  # type: ignore[arg-type]  # negative control: runtime refusal probe
        with pytest.raises(CanonicalReferenceError, match="exact RmsCache"):
            validate_activation_record(
                config,
                workload(),
                replace(record, final_normalization=object()),  # type: ignore[arg-type]  # negative control: runtime refusal probe
            )
        with pytest.raises(CanonicalReferenceError, match="identity fields are invalid"):
            validate_activation_record(
                config,
                workload(),
                replace(record, cache_integrity_digest=b""),  # type: ignore[arg-type]  # negative control: runtime refusal probe
            )
