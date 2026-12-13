"""Verify model-owned master tensors even when a changed pack has a valid content digest."""

import os
from math import prod
from pathlib import Path

import pytest
from inference.test_benchmark_inference_initialization import _request
from kamerton_benchmark.comparison.weight_layout import verify_trained_weight_layout
from kamerton_benchmark.jsonio import BenchmarkError, JsonObject, require_object, sha256_bytes
from kamerton_benchmark.storage.completion_bytes import (
    admitted_shape_configuration,
    fp32_parameter_extent,
    read_captured_file,
    read_streamed_file,
)
from kamerton_canonical.configuration import plan_parameter_shapes
from kamerton_canonical.tensorpack import (
    TensorDType,
    TensorPackResourceBudget,
    TensorRecord,
    encode_tensor_records,
)


def _encoded_masters(request: JsonObject, fault: str) -> bytes:
    model = admitted_shape_configuration(
        require_object(request["configuration"], "configuration")
    ).model_configuration
    extent, count, total = fp32_parameter_extent(model)
    rows = []
    for index, tensor in enumerate(plan_parameter_shapes(model)):
        name, shape = tensor.name.canonical_name, tensor.shape.dimensions
        dtype = TensorDType.UINT32 if fault == "wrong_dtype" and index == 0 else TensorDType.FP32
        if fault == "wrong_name" and index == 0:
            name = "z" + name[1:]
        rows.append(
            TensorRecord(
                name=name, dtype=dtype, shape=shape, payload=bytes(prod(shape) * dtype.byte_count)
            )
        )
    return encode_tensor_records(
        sorted(rows, key=lambda row: row.name),
        TensorPackResourceBudget(
            maximum_file_byte_count=extent,
            maximum_tensor_count=count,
            maximum_total_payload_byte_count=total,
        ),
    )


@pytest.mark.parametrize("streamed", [False, True], ids=["retained_bytes", "streamed_descriptor"])
@pytest.mark.parametrize(
    "fault",
    ["none", "wrong_dtype", "wrong_name", "short", "bad_digest"],
    ids=("valid", "dtype", "tensor-name", "truncation", "digest"),
)
def test_should_authenticate_master_layout_when_replaying_completed_training(
    tmp_path: Path, *, streamed: bool, fault: str
) -> None:
    # Given: a captured weight pack and its claimed request and digest.
    request = _request()
    payload = _encoded_masters(request, fault)
    if fault == "short":
        payload = payload[:-1]
    reference: JsonObject = {
        "byte_count": str(len(payload)),
        "sha256": "c" * 64 if fault == "bad_digest" else sha256_bytes(payload),
    }
    (tmp_path / "weights").write_bytes(payload)
    parent = os.open(tmp_path, os.O_DIRECTORY | os.O_RDONLY)
    try:
        # When: read the same file through the selected capture path.
        capture = (read_streamed_file if streamed else read_captured_file)(
            "weights", parent, "weights"
        )
        try:
            # Then: both capture paths accept the authentic pack and reject each fault.
            if fault == "none":
                verify_trained_weight_layout(request, reference, capture)
            else:
                with pytest.raises(BenchmarkError, match=r"trained (master|weight pack)"):
                    verify_trained_weight_layout(request, reference, capture)
        finally:
            if capture.streamed_descriptor is not None:
                os.close(capture.streamed_descriptor)
    finally:
        os.close(parent)
