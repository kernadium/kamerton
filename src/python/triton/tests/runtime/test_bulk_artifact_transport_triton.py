"""Physical raw-word transport and old/new complete parameter-artifact equivalence."""

import hashlib
from collections.abc import Iterator
from itertools import product

import pytest
import torch

from kamerton_triton._internal import torch_backend
from kamerton_triton.configuration import plan_parameter_shapes
from kamerton_triton.data_type import ElementDataType, NormalizedLayoutTransform, TensorView
from kamerton_triton.engine import initialize
from kamerton_triton.engine.parameters.state_dump import capture_state
from kamerton_triton.runner._ordinary_errors import ForwardRequestError
from kamerton_triton.runner._ordinary_execution import output_record
from tests.engine.graph.graph_forward_test_support import admitted_graph_configuration
from tests.random_number_generation.initialization_authority_test_support import (
    initialization_configuration,
    initialization_input,
)
from tests.random_number_generation.parameter_initialization_test_support import (
    require_gpu_anchor,
    torch_engine_device,
)

pytestmark = pytest.mark.rocm


def _old_scalar_bits(view: TensorView) -> Iterator[int]:
    """Test-only byte transport oracle; it does not generate numerical results."""
    tensor = torch_backend.logical_tensor(view)
    unsigned = {
        torch.float64: torch.uint64,
        torch.float32: torch.uint32,
        torch.float16: torch.uint16,
        torch.bfloat16: torch.uint16,
    }.get(tensor.dtype)
    for index in product(*(range(size) for size in tensor.shape)):
        scalar = tensor[index]
        yield int((scalar if unsigned is None else scalar.view(unsigned)).item())


@pytest.mark.parametrize(
    ("dtype", "words"),
    [
        pytest.param(
            torch.float32,
            (0x7FC00001, 0x80000000, 1, 0x7F7FFFFF, 0xFF800000, 0x3F800000),
            id="fp32",
        ),
        pytest.param(torch.bfloat16, (0x7FC1, 0x8000, 1, 0x7F7F, 0xFF80, 0x3F80), id="bf16"),
        pytest.param(
            torch.float64,
            (
                0x7FF8000000000001,
                0x8000000000000000,
                1,
                0x7FEFFFFFFFFFFFFF,
                0xFFF0000000000000,
                0x3FF0000000000000,
            ),
            id="fp64",
        ),
        pytest.param(
            torch.float16, (0x7E01, 0x8000, 1, 0x7BFF, 0xFC00, 0x3C00), id="fp16-storage-only"
        ),
        pytest.param(torch.uint8, (250, 251, 252, 253, 254, 255), id="uint8"),
        pytest.param(torch.int8, (-128, -1, 0, 1, 126, 127), id="int8-signed-port"),
        pytest.param(torch.uint32, (0, 1, 2, 3, 2**32 - 1, 7), id="uint32"),
        pytest.param(torch.uint64, (0, 1, 2, 3, 2**64 - 1, 7), id="uint64"),
    ],
)
@pytest.mark.parametrize(
    "layout",
    [
        pytest.param("contiguous", id="contiguous"),
        pytest.param("transpose", id="transpose"),
        pytest.param("offset", id="offset"),
        pytest.param("strided", id="strided"),
    ],
)
def should_preserve_every_logical_word_when_one_bulk_copy_replaces_scalar_device_reads(
    monkeypatch: pytest.MonkeyPatch,
    dtype: torch.dtype,
    words: tuple[int, ...],
    layout: str,
) -> None:
    # Given: physical GPU storage with edge raw words and each supported addressing pattern.
    anchor = require_gpu_anchor()
    device = torch_backend.logical_tensor(anchor).device
    unsigned = {
        torch.float64: torch.uint64,
        torch.float32: torch.uint32,
        torch.float16: torch.uint16,
        torch.bfloat16: torch.uint16,
    }.get(dtype, dtype)
    if layout == "offset":
        storage = torch.tensor((0, 0, 0, *words), dtype=unsigned, device=device).view(dtype)
        tensor = storage[3:].reshape(2, 3)
    elif layout == "strided":
        storage = torch.zeros((2, 6), dtype=unsigned, device=device)
        storage[:, ::2] = torch.tensor(words, dtype=unsigned, device=device).reshape(2, 3)
        tensor = storage.view(dtype)[:, ::2]
    else:
        tensor = torch.tensor(words, dtype=unsigned, device=device).view(dtype).reshape(2, 3)
        if layout == "transpose":
            tensor = tensor.transpose(0, 1)
    view = torch_backend.admit_tensor(tensor, NormalizedLayoutTransform.identity(2))
    expected = tuple(_old_scalar_bits(view))
    copies: list[str] = []
    original_cpu = torch.Tensor.cpu

    def bulk_cpu(source: torch.Tensor) -> torch.Tensor:
        copies.append(source.device.type)
        return original_cpu(source)

    def forbidden_item(_source: torch.Tensor) -> int:
        pytest.fail("artifact transport performed a scalar device-to-host read")

    monkeypatch.setattr(torch.Tensor, "cpu", bulk_cpu)
    monkeypatch.setattr(torch.Tensor, "item", forbidden_item)
    # When: the production iterator captures logical words.
    actual = tuple(torch_backend.iter_tensor_payload_bits(view))
    # Then: NaN payloads, signed zero, subnormals, integers and logical strides stay exact.
    assert actual == expected
    assert copies == ["cuda"]


def should_emit_identical_model_artifact_bytes_when_bulk_capture_replaces_scalar_capture(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: a real two-block 128-wide model (99,328 FP32 parameters), not a tiny scalar fixture.
    configuration = admitted_graph_configuration(width=128)
    parameters = initialize(
        initialization_configuration(configuration),
        torch_engine_device(require_gpu_anchor()),
        initialization_input=initialization_input(0x123),
    )
    assert (
        sum(
            item.shape.checked_element_count
            for item in plan_parameter_shapes(configuration.model_configuration)
        )
        == 99_328
    )
    with monkeypatch.context() as old:
        old.setattr(torch_backend, "iter_tensor_payload_bits", _old_scalar_bits)
        before, before_artifact = capture_state(configuration, parameters)
    # When: the same stable registry is captured by the production bulk reader.
    after, after_artifact = capture_state(configuration, parameters)
    # Then: complete wire bytes, count, fingerprint, generation and digest are unchanged.
    assert before == after and before_artifact == after_artifact
    assert len(after) > 390_000
    assert hashlib.sha256(before).hexdigest() == hashlib.sha256(after).hexdigest()


@pytest.mark.parametrize(
    ("dtype", "unsigned", "words", "element"),
    [
        pytest.param(
            torch.float32, torch.uint32, (0x80000000, 0x7FC00001), ElementDataType.FP32, id="fp32"
        ),
        pytest.param(
            torch.bfloat16, torch.uint16, (0x8000, 0x7FC1), ElementDataType.BF16, id="bf16"
        ),
    ],
)
def should_preserve_nonfinite_output_refusal_when_bulk_capture_completes(
    dtype: torch.dtype,
    unsigned: torch.dtype,
    words: tuple[int, int],
    element: ElementDataType,
) -> None:
    # Given: negative zero followed by a raw NaN payload on the physical GPU.
    device = torch_backend.logical_tensor(require_gpu_anchor()).device
    tensor = torch.tensor(words, dtype=unsigned, device=device).view(dtype).reshape(1, 2)
    view = torch_backend.admit_contiguous_tensor(tensor)
    # When: the unchanged ordinary output encoder checks captured words.
    with pytest.raises(ForwardRequestError) as caught:
        output_record("output", view, ((1, 2), element))
    # Then: nonfinite output remains a strict typed failure, not a serialized success.
    assert caught.value.exit_code == 3 and caught.value.status == "non_finite"
