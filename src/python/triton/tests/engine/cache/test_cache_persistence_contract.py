"""CPU-boundary native cache restoration: storage identity, no forward, and one-use authority."""

from dataclasses import replace

import pytest

from kamerton_triton._internal import torch_backend
from kamerton_triton.configuration import NumericDataType
from kamerton_triton.data_type import TensorView
from kamerton_triton.engine import backward, forward
from kamerton_triton.engine.cache.cache_persistence import (
    capture_cache_records,
    restore_cache_records,
)
from kamerton_triton.kernels import KernelError
from kamerton_triton.runner._ordinary_execution import backward_payloads
from kamerton_triton.tensorpack import TensorRecord
from tests.engine.graph.engine_graph_test_support import (
    BATCH,
    graph_input,
    graph_parameters,
    graph_target,
    install_graph_boundary,
)
from tests.engine.graph.graph_forward_test_support import admitted_graph_configuration


class _Storage:
    def __init__(self) -> None:
        self.uploads = 0

    def bind_cache_record(self, anchor: TensorView, record: TensorRecord) -> TensorView:
        self.uploads += 1
        return torch_backend.admit_contiguous_tensor(
            torch_backend.bind_payload_bytes(
                anchor, record.shape, record.element_data_type, record.payload
            )
        )


@pytest.mark.parametrize(
    "dtype", (NumericDataType.FP32, NumericDataType.BF16), ids=("fp32", "bf16")
)
def should_restore_exact_storage_without_forward(
    monkeypatch: pytest.MonkeyPatch, dtype: NumericDataType
) -> None:
    # Given: two independent caches for the same retained graph storage and generation.
    boundary = install_graph_boundary(monkeypatch)
    configuration = admitted_graph_configuration(compute_dtype=dtype)
    parameters = graph_parameters(configuration)
    original = forward(configuration, parameters, graph_input(configuration), batch_identity=BATCH)
    records = capture_cache_records(configuration, parameters, original.activation_cache)
    launches = tuple(boundary.structural.launches)
    storage = _Storage()

    # When: storage-only restoration creates a fresh native invocation.
    restored = restore_cache_records(
        configuration, parameters, records, batch_identity=BATCH, storage=storage
    )

    # Then: no forward executes and both backward publications are byte-identical.
    assert tuple(boundary.structural.launches) == launches
    assert storage.uploads == len(records)
    assert capture_cache_records(configuration, parameters, restored.activation_cache) == records
    assert restored.activation_cache is not original.activation_cache
    assert (
        restored.output.descriptor.storage_identity != original.output.descriptor.storage_identity
    )
    assert restored.activation_cache.blocks[1].residual_stream is (
        restored.activation_cache.blocks[0].next_residual_stream
    )
    restored_backward = backward(configuration, parameters, restored, graph_target(configuration))
    with pytest.raises(KernelError, match="unconsumed matching graph activation cache"):
        capture_cache_records(configuration, parameters, restored.activation_cache)
    # Consuming restored authority does not consume the independent original invocation.
    assert capture_cache_records(configuration, parameters, original.activation_cache) == records
    original_backward = backward(configuration, parameters, original, graph_target(configuration))
    assert backward_payloads(
        configuration, restored_backward, parameters.parameter_generation_id, BATCH
    ) == backward_payloads(
        configuration, original_backward, parameters.parameter_generation_id, BATCH
    )


@pytest.mark.parametrize(
    "mutation",
    ("missing", "duplicate", "name", "nonfinite"),
    ids=("missing", "duplicate", "name", "nonfinite"),
)
@pytest.mark.parametrize(
    "dtype", (NumericDataType.FP32, NumericDataType.BF16), ids=("fp32", "bf16")
)
def should_refuse_bad_complete_payload_before_any_upload(
    monkeypatch: pytest.MonkeyPatch, mutation: str, dtype: NumericDataType
) -> None:
    # Given: a complete native cache with one invalid inventory or finite-value field.
    install_graph_boundary(monkeypatch)
    configuration = admitted_graph_configuration(compute_dtype=dtype)
    parameters = graph_parameters(configuration)
    original = forward(configuration, parameters, graph_input(configuration), batch_identity=BATCH)
    records = capture_cache_records(configuration, parameters, original.activation_cache)
    if mutation == "missing":
        records = records[:-1]
    elif mutation == "duplicate":
        records = (records[1], *records[1:])
    elif mutation == "name":
        records = (replace(records[0], name="unknown"), *records[1:])
    else:
        nonfinite = b"\x00\x00\x80\x7f" if dtype is NumericDataType.FP32 else b"\x80\x7f"
        records = (
            replace(records[0], payload=nonfinite + records[0].payload[len(nonfinite) :]),
            *records[1:],
        )
    storage = _Storage()
    # When: restoration validates the entire payload before upload.
    error_type = KernelError if mutation == "nonfinite" else ValueError
    match = "NaN or infinity" if mutation == "nonfinite" else "inventory"
    with pytest.raises(error_type, match=match):
        restore_cache_records(
            configuration, parameters, records, batch_identity=BATCH, storage=storage
        )
    # Then: malformed bytes cannot allocate even the first cache tensor.
    assert storage.uploads == 0
